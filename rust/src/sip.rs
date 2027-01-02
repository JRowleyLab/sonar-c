//! A faithful port of SIP (Rowley et al.), from the v1.6.1 Java source.
//!
//! Reference: the SIP_HiC v1.6.1 Java source. Quirks of
//! the original are reproduced deliberately and marked `QUIRK:`; knowing
//! divergences are marked `DIVERGENCE:`.
//!
//! Two images are built per tile, from `DumpData.observedMExpected`:
//!   * `ome`  = observed - expected, negatives clipped to 0, stored 16-bit.
//!             Maxima are detected on this after filtering.
//!   * `norm` = (observed + 1) / (expected + 1), float. ALL thresholds and
//!             scores read this image, never `ome`.
//!
//! Per tile (size `mat`, step `mat/2`, so 50% overlap):
//!   1. `correctImage` clamps near-diagonal outliers on the ome copy
//!   2. stretchHistogram(sat) -> Gaussian -> whiteTopHat(SQUARE r=40)
//!      -> Gaussian -> MIN -> MAX -> MAX -> MIN
//!   3. ImageJ MaximumFinder with noise tolerance `thresh`
//!      (halved to `thresh/5` on dense tiles, see `adaptive_threshold`)
//!   4. move to lower triangle, drop near-duplicates, re-centre on the `norm`
//!      maximum within +-2, drop maxima sitting near zeros in the raw image
//!   5. value filters on `norm`, then the decay test
//!   6. corner APScore, then removedBadLoops and the empirical FDR

use rayon::prelude::*;
use crate::image::{gaussian, max_filter, min_filter, stretch_histogram_imagej, white_top_hat_square, Img};

#[derive(Clone, Debug)]
pub struct Params {
    /// tile size in bins (SIP `-mat`)
    pub mat: usize,
    pub res: i32,
    /// bins next to the diagonal to ignore (SIP `-d`)
    pub diag: usize,
    pub gauss: f64,
    pub min_r: f64,
    pub max_r: f64,
    /// saturated fraction for the contrast stretch (SIP `-sat`)
    pub sat: f64,
    /// maxima noise tolerance in 16-bit units (SIP `-t`)
    pub thresh: f64,
    /// zeros allowed in the 5x5 around a maximum (SIP `-nbZero`)
    pub nb_zero: usize,
    pub fdr: f64,
    pub min_apscore: f64,
    /// pixels at or below this count as zero (SIP's `_backgroudValue`)
    pub background: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            mat: 2000,
            res: 10_000,
            diag: 6,
            gauss: 1.5,
            min_r: 2.0,
            max_r: 2.0,
            sat: 0.01,
            thresh: 2800.0,
            nb_zero: 6,
            fdr: 0.01,
            min_apscore: 1.2,
            background: 0.25,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SipLoop {
    pub x: usize,
    pub y: usize,
    pub apscore: f64,
    pub regional: f64,
    pub prob: f64,
    pub n1: f64,
    pub n2: f64,
    pub avg: f64,
    pub std: f64,
    pub value: f64,
    /// control scores at the +-10/25/40 offsets, feeding the empirical FDR
    pub ctrl_ap: [f64; 3],
    pub ctrl_reg: [f64; 3],
}

/// 16-bit quantisation. ImageJ carries these images as a ShortProcessor, so
/// every filter result is rounded and clipped to [0, 65535]. The default noise
/// tolerance of 2800 is meaningful only on this scale.
fn quantize(img: &mut Img) {
    for v in img.v.iter_mut() {
        *v = v.round().clamp(0.0, 65535.0);
    }
}

/// `TupleFileToImage.correctImage`: near-diagonal pixels (|j-i| <= 2) that
/// exceed mean + 2 SD are pulled back to the mean. Statistics are over the
/// strictly positive pixels only.
fn correct_image(img: &mut Img) {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for &v in &img.v {
        if v > 0.0 {
            sum += v as f64;
            n += 1;
        }
    }
    if n == 0 {
        return;
    }
    let avg = sum / n as f64;
    // `TupleFileToImage.std` accumulates and divides over pixels > 0 ONLY,
    // matching how the mean is taken. Including zeros shrinks sigma and clamps
    // far more of the near-diagonal band than Java does.
    let mut acc = 0.0f64;
    for &v in &img.v {
        if v > 0.0 {
            acc += (v as f64 - avg) * (v as f64 - avg);
        }
    }
    let std = (acc / n as f64).sqrt();
    let w = img.w;
    for i in 0..w {
        for j in 0..img.h {
            if (j as isize - i as isize).abs() <= 2 && img.v[j * w + i] as f64 >= avg + 2.0 * std {
                img.v[j * w + i] = avg as f32;
            }
        }
    }
}

/// `CallLoops.detectLoops`: SPARSE tiles get a five-fold lower noise tolerance.
///
/// QUIRK: the field is `_noZeroPixel`, the getter `getNbZero()`, and the comment
/// says "number of pixe == 0" — but it is incremented for pixels `> 0`, so it
/// counts NON-zero pixels. `pixelPercent < 7` therefore means "fewer than 7% of
/// the tile carries signal", i.e. sparse, not dense.
pub fn adaptive_threshold(thresh: f64, nonzero_pixels: usize, mat: usize) -> f64 {
    let pct = 100.0 * nonzero_pixels as f64 / (mat * mat) as f64;
    if pct < 7.0 {
        thresh / 5.0
    } else {
        thresh
    }
}

/// SIP's EFFECTIVE filter chain.
///
/// The documented chain is
///   contrast -> Gaussian -> whiteTopHat -> Gaussian -> MIN -> MAX -> MAX -> MIN
/// but the trailing four operations never reach the detection image. In
/// `CallLoops.imageProcessing`, `Morphology.whiteTopHat` installs a NEW
/// ImageProcessor on `imgFilter`, then `ImageProcessingMethod.setImg()` updates
/// only `_img` and leaves `_ip` bound to the PRE-top-hat processor
/// (`_ip` is assigned once, in the constructor). Every later `runGaussian`,
/// `runMin` and `runMax` therefore writes into a buffer that `saveFile` throws
/// away. Independently observed by a second port: Java's max value freezes at
/// 58,480 through all post-top-hat stages.
///
/// So the effective chain is: contrast -> Gaussian -> whiteTopHat. Implementing
/// the DOCUMENTED chain instead cost ~4x in local contrast and starved the
/// maxima finder (66.7% vs 85.7% concordance on H1 chr20).
///
/// `tophat_tail` restores the documented-but-dead tail, for A/B only.
pub fn filter_tile(img: &mut Img, p: &Params) {
    filter_tile_full(img, p, false);
}

pub fn filter_tile_full(img: &mut Img, p: &Params, dead_tail: bool) {
    // ImageJ scans histogram bins and normalizes onto the full 16-bit range
    stretch_histogram_imagej(img, p.sat);
    quantize(img);
    gaussian(img, p.gauss);
    quantize(img);
    white_top_hat_square(img, 40);
    quantize(img);
    if dead_tail {
        gaussian(img, p.gauss);
        quantize(img);
        min_filter(img, p.min_r);
        max_filter(img, p.max_r);
        max_filter(img, p.max_r);
        min_filter(img, p.min_r);
        quantize(img);
    }
}

/// 5x5 mean centred on (x, y). Named `process3By3SquareAvg` upstream, but the
/// window really is 5x5. QUIRK: the bounds test is `> 0`, so row/column 0 is
/// excluded, and it tests `i < width` for BOTH axes.
fn square_avg(img: &Img, x: isize, y: isize) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for i in x - 2..=x + 2 {
        for j in y - 2..=y + 2 {
            if i < img.w as isize && i > 0 && j < img.w as isize && j > 0 {
                sum += img.at(i as usize, j as usize) as f64;
                n += 1;
            }
        }
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

/// Mean of the four 5x5 blocks at (+-10, +-10). Zero is floored to 0.1 so the
/// ratio stays finite.
fn corner_avg(img: &Img, x: isize, y: isize) -> f64 {
    let mut c = square_avg(img, x - 10, y - 10)
        + square_avg(img, x - 10, y + 10)
        + square_avg(img, x + 10, y - 10)
        + square_avg(img, x + 10, y + 10);
    if c == 0.0 {
        c = 0.1;
    }
    c / 4.0
}

/// 3x3 mean and SD on the norm image, used for the `avg > 1.45` gate.
/// QUIRK: same `> 0` bound as `square_avg`.
fn ring_avg_std(img: &Img, x: usize, y: usize) -> (f64, f64) {
    let (mut sum, mut n) = (0.0f64, 0usize);
    let (xi, yi) = (x as isize, y as isize);
    for i in xi - 1..=xi + 1 {
        for j in yi - 1..=yi + 1 {
            if i < img.w as isize && i > 0 && j < img.w as isize && j > 0 {
                sum += img.at(i as usize, j as usize) as f64;
                n += 1;
            }
        }
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let avg = sum / n as f64;
    let mut acc = 0.0f64;
    for i in xi - 1..=xi + 1 {
        for j in yi - 1..=yi + 1 {
            if i < img.w as isize && i > 0 && j < img.w as isize && j > 0 {
                let d = img.at(i as usize, j as usize) as f64 - avg;
                acc += d * d;
            }
        }
    }
    (avg, (acc / n as f64).sqrt())
}

/// `DecayAnalysis.computeDiff`: mean of (centre - neighbour) over the Chebyshev
/// ring at radius `c`. A real loop decays outward, so n1 < n2 is required.
fn decay(img: &Img, x: usize, y: usize, c: isize) -> f64 {
    let (xi, yi) = (x as isize, y as isize);
    let centre = img.at(x, y) as f64;
    let (mut sum, mut n) = (0.0f64, 0usize);
    for i in xi - c..=xi + c {
        for j in yi - c..=yi + c {
            let on_ring = i - xi == -c || j - yi == -c || i - xi == c || j - yi == c;
            if (i != xi || j != yi)
                && on_ring
                && i >= 0
                && j >= 0
                && i < img.w as isize
                && j < img.h as isize
            {
                sum += centre - img.at(i as usize, j as usize) as f64;
                n += 1;
            }
        }
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

/// Poisson tail used for `ProbabilityofEnrichment`. QUIRK: the original uses
/// the literal 2.718 for e and sums terms i < (int)corner.
fn prob_enrichment(centre: f64, corner: f64) -> f64 {
    let count = corner as i64;
    let mut p = 0.0f64;
    let mut fact = 1.0f64;
    for i in 0..count.max(0) {
        if i == 0 {
            fact = 1.0;
        } else {
            fact *= i as f64;
        }
        p += (2.718f64).powf(-centre) * centre.powi(i as i32) / fact;
    }
    1.0 - p
}

/// Post-processing of the raw maxima mask, in the original's order.
#[allow(clippy::too_many_arguments)]
fn refine_maxima(
    mask: &mut [bool],
    norm: &Img,
    ome_raw: &Img,
    p: &Params,
    w: usize,
    h: usize,
) {
    // putLoopLowerTriangle: keep one copy of each maximum, in the lower triangle
    let mut moved = vec![false; w * h];
    for i in 1..w - 1 {
        for j in 1..h - 1 {
            if mask[j * w + i] && j > i {
                moved[i * w + j] = true;
                mask[j * w + i] = false;
            }
        }
    }
    for k in 0..w * h {
        if moved[k] {
            mask[k] = true;
        }
    }
    // removedCloseMaxima: within +-2, keep the one with the larger norm value
    for i in 1..w - 1 {
        for j in 1..h - 1 {
            if !mask[j * w + i] {
                continue;
            }
            for ii in i.saturating_sub(2)..=(i + 2).min(w - 1) {
                for jj in j.saturating_sub(2)..=(j + 2).min(h - 1) {
                    if (ii != i || jj != j) && mask[jj * w + ii] {
                        if norm.at(ii, jj) > norm.at(i, j) {
                            mask[j * w + i] = false;
                        } else {
                            mask[jj * w + ii] = false;
                        }
                    }
                }
            }
        }
    }
    // correctMaxima: re-centre on the largest norm value within +-2
    for i in 2..w - 2 {
        for j in 2..h - 2 {
            if !mask[j * w + i] {
                continue;
            }
            let (mut best, mut bi, mut bj) = (norm.at(i, j), i, j);
            for ii in i - 2..=i + 2 {
                for jj in j - 2..=j + 2 {
                    if norm.at(ii, jj) > best {
                        best = norm.at(ii, jj);
                        bi = ii;
                        bj = jj;
                    }
                }
            }
            if best > norm.at(i, j) {
                mask[j * w + i] = false;
                mask[bj * w + bi] = true;
            }
        }
    }
    // removeMaximaCloseToZero, on the UNFILTERED ome image
    for i in 2..w - 2 {
        for j in 2..h - 2 {
            if !mask[j * w + i] {
                continue;
            }
            let mut thresh = p.nb_zero;
            if j as isize - i as isize <= p.diag as isize + 2 {
                thresh += 1;
            }
            let mut nb = 0usize;
            'outer: for ii in i - 2..=i + 2 {
                for jj in j - 2..=j + 2 {
                    if ome_raw.at(ii, jj) <= p.background {
                        nb += 1;
                    }
                }
                // QUIRK: the count is tested after each ROW of the 5x5, not at
                // the end, so this can trip early. Reproduced.
                if nb >= thresh {
                    mask[j * w + i] = false;
                    break 'outer;
                }
            }
        }
    }
}

/// Score and filter the maxima of one tile.
pub fn score_tile(mask: &[bool], norm: &Img, p: &Params, offset: usize) -> Vec<SipLoop> {
    let (w, h) = (norm.w, norm.h);
    let mut out = Vec::new();
    for i in 0..w {
        for j in 0..h {
            if !mask[j * w + i] {
                continue;
            }
            let (avg, std) = ring_avg_std(norm, i, j);
            let value = norm.at(i, j) as f64;
            if !(avg > 1.45 && value >= 1.85) {
                continue;
            }
            let n1 = decay(norm, i, j, 1);
            let n2 = decay(norm, i, j, 2);
            if !(n1 < n2 && n1 >= 0.15 && n2 >= 0.25) {
                continue;
            }
            let (x, y) = (i as isize, j as isize);
            if !(x >= 12 && y >= 12 && x < w as isize - 12 && y < h as isize - 12) {
                continue;
            }
            let corner = corner_avg(norm, x, y);
            let apscore = value / corner;
            let regional = square_avg(norm, x, y) / corner;
            let mut ctrl_ap = [0.0; 3];
            let mut ctrl_reg = [0.0; 3];
            for (k, off) in [10isize, 25, 40].iter().enumerate() {
                let (mut cx, mut cy) = (x + off, y + off);
                if cx > w as isize - 12 || cy > h as isize - 12 {
                    cx = x - off;
                    cy = y - off;
                    if *off > 10 {
                        // QUIRK: only the 25/40 offsets get this floor
                        if cx <= 0 {
                            cx = 13;
                        }
                        if cy <= 0 {
                            cy = 13;
                        }
                    }
                }
                let cc = corner_avg(norm, cx, cy);
                // centre value at the control offset over its own corner mean
                let cv = if cx >= 0 && cy >= 0 && (cx as usize) < w && (cy as usize) < h {
                    norm.at(cx as usize, cy as usize) as f64
                } else {
                    0.0
                };
                ctrl_ap[k] = cv / cc;
                ctrl_reg[k] = square_avg(norm, cx, cy) / cc;
            }
            out.push(SipLoop {
                x: i + offset,
                y: j + offset,
                apscore,
                regional,
                prob: prob_enrichment(value, corner),
                n1,
                n2,
                avg,
                std,
                value,
                ctrl_ap,
                ctrl_reg,
            });
        }
    }
    out
}

/// `FDR.run`: pool the control scores, take the (1 - fdr) quantile as the
/// cutoff. QUIRK: when `size*fdr` truncates to 0 the cutoff stays at 10000, so
/// nothing passes and the chromosome yields no loops.
pub fn fdr_cutoffs(loops: &[SipLoop], fdr: f64) -> (f64, f64) {
    let mut ap: Vec<f64> = Vec::new();
    let mut reg: Vec<f64> = Vec::new();
    for l in loops {
        for k in 0..3 {
            if l.ctrl_ap[k] > 0.0 {
                ap.push(l.ctrl_ap[k]);
            }
            if l.ctrl_reg[k] > 0.0 {
                reg.push(l.ctrl_reg[k]);
            }
        }
    }
    let pick = |v: &mut Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let top = (v.len() as f64 * fdr) as usize;
        if top == 0 || v.is_empty() {
            10000.0
        } else {
            v[v.len() - top]
        }
    };
    (pick(&mut ap), pick(&mut reg))
}

/// `FilterLoops.removedLoopCloseToWhiteStrip`, single-resolution path.
///
/// A bin is a "white strip" when its **VC** normalisation value is NaN or
/// < 0.30 (`SIPObject.getNormValueFilter`); a loop with either anchor on one is
/// dropped. Surviving loops are then de-duplicated within +-5 bins, preferring
/// the larger `avg`, then the larger APScore.
///
/// Note `removeOverlappingLoops` is deliberately NOT ported: it only fires when
/// two loops have different resolutions, so at `-factor 1` it is a no-op.
pub fn remove_white_strip(loops: Vec<SipLoop>, bad_bin: &[bool]) -> Vec<SipLoop> {
    let ok: Vec<SipLoop> = loops
        .into_iter()
        .filter(|l| {
            let bad = |b: usize| bad_bin.get(b).copied().unwrap_or(true);
            !(bad(l.x) || bad(l.y))
        })
        .collect();
    let mut keep = vec![true; ok.len()];
    for i in 0..ok.len() {
        if !keep[i] {
            continue;
        }
        for j in 0..ok.len() {
            if i == j || !keep[j] {
                continue;
            }
            let dx = (ok[i].x as isize - ok[j].x as isize).abs();
            let dy = (ok[i].y as isize - ok[j].y as isize).abs();
            if dx > 5 || dy > 5 {
                continue;
            }
            // QUIRK: the original's proximity test is an OR on the two axes
            if !(dx < 3 || dy < 3) {
                continue;
            }
            let better = ok[j].avg > ok[i].avg
                || (ok[j].avg == ok[i].avg && ok[j].apscore > ok[i].apscore);
            if better {
                keep[i] = false;
                break;
            } else {
                keep[j] = false;
            }
        }
    }
    ok.into_iter()
        .zip(keep)
        .filter_map(|(l, k)| if k { Some(l) } else { None })
        .collect()
}

/// `FilterLoops.removedBadLoops` plus the FDR gate.
pub fn filter_loops(loops: Vec<SipLoop>, p: &Params) -> Vec<SipLoop> {
    let (ap_cut, reg_cut) = fdr_cutoffs(&loops, p.fdr);
    loops
        .into_iter()
        .filter(|l| l.apscore >= p.min_apscore && l.regional >= 1.0)
        .filter(|l| l.apscore >= ap_cut && l.regional >= reg_cut)
        .collect()
}

/// Build the two tile images from normalized observed values and the
/// chromosome-wide expected vector.
pub fn build_tile(
    norm_obs: &[(u32, u32, f32)],
    expected: &[f64],
    start: usize,
    mat: usize,
) -> (Img, Img) {
    let mut ome = Img::new(mat, mat);
    // Java's pNorm is a FloatProcessor left at 0 for unobserved pairs -- it only
    // ever writes pixels present in the dump. Do NOT pre-fill with 1.0 on the
    // reasoning that (0+1)/(e+1) ~ 1: that lifts the background of the image every
    // threshold reads (avg > 1.45, value >= 1.85, the decay rings) and inflates
    // the call count.
    let mut nrm = Img::new(mat, mat);
    for &(b1, b2, v) in norm_obs {
        let (a, b) = (b1 as usize, b2 as usize);
        if a < start || b < start || a >= start + mat || b >= start + mat {
            continue;
        }
        let d = b - a;
        let e = expected.get(d).copied().unwrap_or(0.0);
        let o = v as f64;
        let ome_v = (o - e).max(0.0) as f32;
        let nrm_v = ((o + 1.0) / (e + 1.0)) as f32;
        let (i, j) = (a - start, b - start);
        ome.set(i, j, ome_v.trunc()); // ShortProcessor: integer cast
        ome.set(j, i, ome_v.trunc());
        nrm.set(i, j, nrm_v);
        nrm.set(j, i, nrm_v);
    }
    (ome, nrm)
}

/// Run one tile end to end, returning scored (unfiltered) loops.
fn dbg_dump(img: &Img, path: &str) {
    use std::io::Write as _;
    let mut fh = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    for j in 0..img.h {
        let row: Vec<String> = (0..img.w).map(|i| format!("{:.6}", img.at(i, j))).collect();
        writeln!(fh, "{}", row.join("\t")).unwrap();
    }
}

pub fn call_tile(ome: &Img, nrm: &Img, start: usize, p: &Params) -> Vec<SipLoop> {
    let dbg: Option<String> = std::env::var("JBSIP_DEBUG_TILE").ok().and_then(|v| {
        let mut it = v.splitn(2, ':');
        let want: usize = it.next()?.parse().ok()?;
        let dir = it.next()?.to_string();
        if want == start { std::fs::create_dir_all(&dir).ok()?; Some(dir) } else { None }
    });
    let mut filt = ome.clone();
    if let Some(d) = &dbg {
        dbg_dump(ome, &format!("{d}/00a_raw_parsed.tsv"));
        dbg_dump(nrm, &format!("{d}/00b_norm_parsed.tsv"));
    }
    correct_image(&mut filt);
    quantize(&mut filt); // ShortProcessor: the mean substitution truncates
    if let Some(d) = &dbg { dbg_dump(&filt, &format!("{d}/00c_post_diag_correct.tsv")); }
    // counted on the corrected filter image, as `TupleFileToImage` does
    let nonzero = filt.v.iter().filter(|&&v| v > 0.0).count();
    let thresh = adaptive_threshold(p.thresh, nonzero, p.mat);
    if let Some(d) = &dbg {
        let mut t = filt.clone();
        stretch_histogram_imagej(&mut t, p.sat);
        quantize(&mut t);
        dbg_dump(&t, &format!("{d}/02_post_contrast.tsv"));
        gaussian(&mut t, p.gauss);
        quantize(&mut t);
        dbg_dump(&t, &format!("{d}/03_post_gauss.tsv"));
        white_top_hat_square(&mut t, 40);
        quantize(&mut t);
        dbg_dump(&t, &format!("{d}/04_post_tophat.tsv"));
    }
    filter_tile(&mut filt, p);
    // SIP calls findMaxima(ip, tolerance, SINGLE_POINTS, excludeOnEdges=true)
    let pts = crate::image::find_maxima_imagej(&filt, thresh as f32, true);
    let (w, h) = (filt.w, filt.h);
    let mut mask = vec![false; w * h];
    for (x, y) in pts {
        mask[y * w + x] = true;
    }
    let raw_n = mask.iter().filter(|&&b| b).count();
    refine_maxima(&mut mask, nrm, ome, p, w, h);
    let ref_n = mask.iter().filter(|&&b| b).count();
    if let Ok(path) = std::env::var("JBSIP_DUMP_MAXIMA") {
        use std::io::Write as _;
        use std::sync::Mutex;
        static LOCK: Mutex<()> = Mutex::new(());
        let _g = LOCK.lock().unwrap();
        let mut fh = std::fs::OpenOptions::new().create(true).append(true)
            .open(&path).unwrap();
        for j in 0..h { for i in 0..w {
            if mask[j * w + i] {
                let (avg, _) = ring_avg_std(nrm, i, j);
                let v = nrm.at(i, j) as f64;
                let n1 = decay(nrm, i, j, 1);
                let n2 = decay(nrm, i, j, 2);
                writeln!(fh, "{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                         i + start, j + start, avg, v, n1, n2).unwrap();
            }
        }}
    }
    let out = score_tile(&mask, nrm, p, start);
    if std::env::var("JBSIP_DEBUG").is_ok() {
        let nz = ome.v.iter().filter(|&&v| v > 0.0).count();
        let fmax = filt.v.iter().cloned().fold(0.0f32, f32::max);
        eprintln!(
            "  tile@{start}: ome_nonzero={nz} filt_max={fmax:.0} thresh={thresh:.0} \
maxima_raw={raw_n} after_refine={ref_n} scored={}",
            out.len()
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_threshold_fires_only_on_sparse_tiles() {
        // 6% of pixels carry signal -> sparse -> tolerance drops five-fold
        assert_eq!(adaptive_threshold(2800.0, 600, 100), 560.0);
        // 8% carry signal -> dense enough -> unchanged
        assert_eq!(adaptive_threshold(2800.0, 800, 100), 2800.0);
    }

    #[test]
    fn decay_is_positive_for_a_real_peak() {
        let mut img = Img::new(11, 11);
        for j in 0..11 {
            for i in 0..11 {
                img.set(i, j, 1.0);
            }
        }
        img.set(5, 5, 3.0);
        let n1 = decay(&img, 5, 5, 1);
        let n2 = decay(&img, 5, 5, 2);
        assert!((n1 - 2.0).abs() < 1e-6);
        assert!((n2 - 2.0).abs() < 1e-6);
        // a peak that falls off gradually should give n1 < n2
        img.set(4, 5, 2.0);
        img.set(6, 5, 2.0);
        assert!(decay(&img, 5, 5, 1) < decay(&img, 5, 5, 2));
    }

    #[test]
    fn corner_avg_floors_at_zero_point_one() {
        let img = Img::new(41, 41); // all zeros
        assert!((corner_avg(&img, 20, 20) - 0.025).abs() < 1e-9); // 0.1/4
    }

    #[test]
    fn fdr_cutoff_is_ten_thousand_when_sample_too_small() {
        // with 3 controls and fdr 0.01, size*fdr truncates to 0 -> no loops pass
        let l = SipLoop {
            x: 0, y: 0, apscore: 5.0, regional: 5.0, prob: 0.0, n1: 0.0, n2: 0.0,
            avg: 0.0, std: 0.0, value: 0.0, ctrl_ap: [1.0, 2.0, 3.0], ctrl_reg: [1.0, 2.0, 3.0],
        };
        let (a, r) = fdr_cutoffs(&[l], 0.01);
        assert_eq!((a, r), (10000.0, 10000.0));
    }

    #[test]
    fn correct_image_clamps_near_diagonal_spikes() {
        let mut img = Img::new(9, 9);
        for j in 0..9 {
            for i in 0..9 {
                img.set(i, j, 2.0);
            }
        }
        img.set(4, 4, 500.0); // on the diagonal, far above mean+2sd
        img.set(0, 8, 500.0); // off-diagonal: must be left alone
        correct_image(&mut img);
        assert!(img.at(4, 4) < 100.0, "near-diagonal spike must be clamped");
        assert_eq!(img.at(0, 8), 500.0, "off-diagonal spike must survive");
    }
}

/// Per-chromosome driver: read, normalise, tile, detect, filter.
///
/// Shared by the standalone `jbsip` binary and the unified caller so the two
/// cannot drift apart.
pub fn run_chrom(
    f: &crate::hic::HicFile,
    chrom: &str,
    res: i32,
    norm: &str,
    p: &Params,
    step: usize,
) -> anyhow::Result<Vec<SipLoop>> {
    let nv = f.norm_vector(chrom, res, norm)?;
    let contacts = f.band_contacts(chrom, res, p.mat as u32)?;
    if contacts.is_empty() {
        return Ok(Vec::new());
    }
    let mut norm_obs: Vec<(u32, u32, f32)> = Vec::with_capacity(contacts.len());
    for c in &contacts {
        let (i, j) = (c.bin1 as usize, c.bin2 as usize);
        if i >= nv.len() || j >= nv.len() {
            continue;
        }
        let d = nv[i] * nv[j];
        if !d.is_finite() || d == 0.0 {
            continue;
        }
        let v = c.count as f64 / d;
        if v.is_finite() {
            norm_obs.push((c.bin1, c.bin2, v as f32));
        }
    }
    if norm_obs.is_empty() {
        return Ok(Vec::new());
    }
    let nbins = nv.len();
    // expected[d] over ALL bin pairs at that distance (juicer `dump expected`)
    let maxd = p.mat.min(nbins);
    let mut sum = vec![0.0f64; maxd + 1];
    for &(b1, b2, v) in &norm_obs {
        let d = (b2 - b1) as usize;
        if d <= maxd {
            sum[d] += v as f64;
        }
    }
    let expected: Vec<f64> = (0..=maxd)
        .map(|d| {
            let n = nbins.saturating_sub(d);
            if n > 0 { sum[d] / n as f64 } else { 0.0 }
        })
        .collect();

    let step = if step == 0 { p.mat / 2 } else { step };
    let starts: Vec<usize> = (0..nbins).step_by(step).filter(|s| *s + 1 < nbins).collect();
    let found: Vec<SipLoop> = starts
        .par_iter()
        .flat_map(|&s| {
            let (ome, nrm) = build_tile(&norm_obs, &expected, s, p.mat);
            let mut loops = call_tile(&ome, &nrm, s, p);
            // `CoordinatesCorrection.imageToGenomeCoordinate` keeps a loop only if
            // `a != b && |a - b| > diagSize`, and it runs AFTER the +-2-bin
            // re-centring, which can walk a maximum back inside the diagonal
            // exclusion. The earlier `diag` test is on the pre-recentre position.
            loops.retain(|l| l.x.abs_diff(l.y) > p.diag);
            loops
        })
        .collect();

    // overlapping tiles see the same loop twice; keep the best-scoring copy
    let mut best: std::collections::HashMap<(usize, usize), SipLoop> = std::collections::HashMap::new();
    for l in found {
        let mut dup = None;
        for dx in -2isize..=2 {
            for dy in -2isize..=2 {
                let k = ((l.x as isize + dx).max(0) as usize, (l.y as isize + dy).max(0) as usize);
                if best.contains_key(&k) {
                    dup = Some(k);
                }
            }
        }
        match dup {
            Some(k) if best[&k].apscore >= l.apscore => {}
            Some(k) => {
                best.remove(&k);
                best.insert((l.x, l.y), l);
            }
            None => {
                best.insert((l.x, l.y), l);
            }
        }
    }
    let bad_bin: Vec<bool> = match f.norm_vector(chrom, res, "VC") {
        Ok(vc) => vc.iter().map(|v| !v.is_finite() || *v < 0.30).collect(),
        Err(_) => vec![false; nbins],
    };
    let deduped = remove_white_strip(best.into_values().collect(), &bad_bin);
    Ok(filter_loops(deduped, p))
}
