//! A faithful port of HiCCUPS (Rao & Huntley et al. 2014), from the Juicebox
//! source: `tools/utils/juicer/hiccups/HiCCUPSKernel.cu` (the scan),
//! `HiCCUPSUtils.java` (thresholds, FDR, coalescing) and `HiCCUPS.java`
//! (constants). Quirks are reproduced deliberately and marked `QUIRK:`.
//!
//! This is NOT the donut scan in `donut.rs`, which is HiCCUPS-*style* and uses
//! Benjamini-Hochberg. Real HiCCUPS instead bins pixels by a logarithmic
//! expected-value stratum and derives a per-stratum empirical FDR from
//! reverse-cumulative observed and Poisson-expected histograms.
//!
//! Per pixel, four expectations are computed from the normalized matrix:
//!   bl     lower-left quadrant, minus the peak box
//!   donut  square window minus peak box, minus the horizontal/vertical arms
//!   h, v   those arms
//! each converted back to the RAW scale by `* norm[i] * norm[j]`, so the
//! Poisson comparison happens in counts.

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Params {
    /// peak width (`-p`); 2 at 10 kb
    pub peak: usize,
    /// window width (`-w`); 5 at 10 kb
    pub window: usize,
    /// per-stratum FDR (`-f`); 0.10
    pub fdr: f64,
    /// the four FDR values must sum below this; 0.02
    pub fdrsum: f64,
    /// enrichment over h and v
    pub t1: f64,
    /// enrichment over bl and donut
    pub t2: f64,
    /// enrichment over bl OR donut
    pub t3: f64,
    /// centroid merge radius in bp; 20 kb
    pub centroid_bp: i32,
    pub res: i32,
    /// max anchor separation in bins
    pub band: usize,
    /// Optional covariate-grouped thresholding (HANDOFF §4, "noise-weighted FDR").
    /// Pixels are binned by the loop-facing directional anchor noise and each
    /// group gets its own per-stratum thresholds at `fdr * weight[g]`. `None`
    /// is byte-identical to the validated port.
    pub ihw: Option<Ihw>,
}

/// Grouped IHW: `boundaries` (ascending, len G-1) split the covariate into G
/// groups; `weights` (len G, mean 1) scale the per-group FDR target.
#[derive(Clone, Debug)]
pub struct Ihw {
    pub boundaries: Vec<f64>,
    pub weights: Vec<f64>,
}

impl Ihw {
    pub fn group(&self, cov: f64) -> usize {
        if !cov.is_finite() { return 0; }
        self.boundaries.iter().filter(|b| cov > **b).count()
    }
    pub fn ngroups(&self) -> usize { self.weights.len() }
}

/// Loop-facing directional anchor noise for the pair (i, j), i < j:
/// the downstream half at the upstream anchor plus the upstream half at the
/// downstream anchor, minus the two halves facing away (HANDOFF §11).
pub fn dir_minus_off(up: &[f64], dn: &[f64], i: usize, j: usize) -> f64 {
    let (a, b, c, d) = (dn[i], up[j], up[i], dn[j]);
    if [a, b, c, d].iter().all(|v| v.is_finite() && *v > 0.0) {
        a.ln() + b.ln() - c.ln() - d.ln()
    } else {
        f64::NAN
    }
}

impl Default for Params {
    fn default() -> Self {
        Params::for_resolution(10_000)
    }
}

impl Params {
    /// HiCCUPS's published per-resolution defaults (HiCCUPS.java):
    ///   25 kb -> peak 1, window 3
    ///   10 kb -> peak 2, window 5
    ///    5 kb -> peak 4, window 7
    /// fdr, the enrichment thresholds and the 20 kb centroid distance are the
    /// same at every resolution. Carrying the 10 kb geometry to 5 kb would give
    /// HiCCUPS a window half the intended genomic size.
    pub fn for_resolution(res: i32) -> Self {
        let (peak, window) = match res {
            r if r >= 25_000 => (1, 3),
            r if r >= 10_000 => (2, 5),
            _ => (4, 7),
        };
        Params {
            peak, window, fdr: 0.10, fdrsum: 0.02,
            t1: 1.5, t2: 1.75, t3: 2.0, centroid_bp: 20_000,
            res, band: 500, ihw: None,
        }
    }
}

/// Largest expected-value stratum index. `GPUController` substitutes
/// `HiCCUPS_W1_MAX_INDX = HiCCUPS.w1 - 1`, and `w1 = 40`, so strata are 0..=39.
pub const W1_MAX: usize = 39;
/// Width of the observed-count histograms (`HiCCUPS.w2`). This is 10000, NOT a
/// few hundred — the histogram spans every observed count.
pub const W2: usize = 10_000;

#[derive(Clone, Copy, Debug)]
pub struct Pixel {
    pub i: usize,
    pub j: usize,
    pub observed: u32,
    pub e_bl: f64,
    pub e_donut: f64,
    pub e_h: f64,
    pub e_v: f64,
    pub b_bl: usize,
    pub b_donut: usize,
    pub b_h: usize,
    pub b_v: usize,
}

#[derive(Clone, Debug)]
pub struct Loop {
    pub i: usize,
    pub j: usize,
    pub observed: u32,
    pub e_bl: f64,
    pub e_donut: f64,
    pub e_h: f64,
    pub e_v: f64,
    pub fdr_sum: f64,
    pub num_collapsed: usize,
}

/// `ensure_appropriate_values`: stratum index for an expected value.
/// Bins are logarithmic with base 2^(1/3), so stratum `k` has representative
/// mean `2^((k+1)/3)` — see `ArrayTools.generatePoissonPMF`.
#[inline]
pub fn bvalue(e: f64) -> usize {
    if !e.is_finite() {
        return 0;
    }
    let b = if e <= 1.0 { 0.0 } else { (e.ln() / (2f64).powf(1.0 / 3.0).ln()).floor() };
    (b as usize).min(W1_MAX)
}

/// Representative Poisson mean for a stratum.
#[inline]
pub fn stratum_mu(index: usize) -> f64 {
    (2f64).powf((index as f64 + 1.0) / 3.0)
}

/// `HiCCUPS.krNeighborhood`: how far either side of an anchor the normalization
/// vector must be free of NaN.
pub const KR_NEIGHBORHOOD: usize = 5;

/// `HiCCUPSUtils.nearbyValuesClear`: an anchor is usable only when NO
/// normalization value within +-KR_NEIGHBORHOOD of it is NaN.
pub fn nearby_values_clear(norm: &[f64], index: usize) -> bool {
    // DIVERGENCE: java indexes `normalizationVector[index - krNeighborhood]`
    // unguarded, so an anchor within 5 bins of either end throws
    // ArrayIndexOutOfBounds; `removeLowMapQFeatures` catches it and returns an
    // EMPTY list, discarding every feature on that chromosome. We reject just
    // the offending feature instead. Anchors that close to a telomere are
    // unmappable in practice, so this should never bite.
    if index < KR_NEIGHBORHOOD || index + KR_NEIGHBORHOOD >= norm.len() {
        return false;
    }
    for i in (index - KR_NEIGHBORHOOD)..=(index + KR_NEIGHBORHOOD) {
        if norm[i].is_nan() {
            return false;
        }
    }
    true
}

/// Dense band matrix of NORMALIZED values, addressed by (row, col).
pub struct Band {
    pub n: usize,
    pub band: usize,
    v: Vec<f32>,
}

impl Band {
    pub fn new(n: usize, band: usize) -> Self {
        Band { n, band, v: vec![f32::NAN; n * (band + 1)] }
    }
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        if j < i || j - i > self.band || i >= self.n {
            return f32::NAN;
        }
        self.v[i * (self.band + 1) + (j - i)]
    }
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, x: f32) {
        if j >= i && j - i <= self.band && i < self.n {
            self.v[i * (self.band + 1) + (j - i)] = x;
        }
    }
}

/// Scan one chromosome, returning a pixel record for every tested position.
///
/// `d[k]` is the expected NORMALIZED value at separation k; `norm[i]` the
/// normalization vector, used to return expectations to the raw count scale.
pub fn scan(c: &Band, d: &[f64], norm: &[f64], p: &Params) -> Vec<Pixel> {
    let n = c.n;
    let margin = p.window.max(p.peak) + 1;
    (0..n)
        .into_par_iter()
        .flat_map(|row| {
            let mut out = Vec::new();
            if row < margin || row + margin >= n {
                return out;
            }
            let hi = (row + p.band).min(n.saturating_sub(margin));
            for col in (row + 2).max(margin)..hi {
                let diag = col - row;
                // wsize adapts so the window cannot cross the diagonal
                let mut w = p.window.min((diag.saturating_sub(1)) / 2);
                if w <= p.peak {
                    w = p.peak + 1;
                }
                w = w.min(margin);

                let sum_rect = |i0: isize, i1: isize, j0: isize, j1: isize| -> (f64, f64) {
                    let (mut s, mut sd) = (0.0f64, 0.0f64);
                    for i in i0..=i1 {
                        for j in j0..=j1 {
                            if i < 0 || j < 0 || i as usize >= n || j as usize >= n {
                                continue;
                            }
                            let (iu, ju) = (i as usize, j as usize);
                            if ju <= iu {
                                continue; // QUIRK: kernel keeps only i+diff-j < 0
                            }
                            let v = c.get(iu, ju);
                            if v.is_nan() {
                                continue;
                            }
                            s += v as f64;
                            sd += d[(ju - iu).min(d.len() - 1)];
                        }
                    }
                    (s, sd)
                };

                let (ri, rj) = (row as isize, col as isize);
                // lower-left quadrant, minus the peak box
                let mut bl = sum_rect(ri + 1, ri + w as isize, rj - w as isize, rj - 1);
                let blp = sum_rect(ri + 1, ri + p.peak as isize, rj - p.peak as isize, rj - 1);
                bl.0 -= blp.0;
                bl.1 -= blp.1;
                // QUIRK: grow the window until the lower-left sum reaches 16
                let mut wb = w;
                while bl.0 < 16.0 {
                    wb += 1;
                    let a = sum_rect(ri + 1, ri + wb as isize, rj - wb as isize, rj - 1);
                    let b = sum_rect(ri + 1, ri + p.peak as isize, rj - p.peak as isize, rj - 1);
                    bl = (a.0 - b.0, a.1 - b.1);
                    if wb >= margin || 2 * wb >= diag {
                        break;
                    }
                }

                // donut = square minus peak box, then arms removed into h and v
                let sq = sum_rect(ri - wb as isize, ri + wb as isize, rj - wb as isize, rj + wb as isize);
                let pk = sum_rect(ri - p.peak as isize, ri + p.peak as isize,
                                  rj - p.peak as isize, rj + p.peak as isize);
                let mut don = (sq.0 - pk.0, sq.1 - pk.1);
                let mut h = (0.0f64, 0.0f64);
                let mut v = (0.0f64, 0.0f64);
                // vertical arms: columns col-1..col+1 over the two row runs
                for (a, b) in [(ri - wb as isize, ri - p.peak as isize - 1),
                               (ri + p.peak as isize + 1, ri + wb as isize)] {
                    let strip = sum_rect(a, b, rj, rj);
                    don.0 -= strip.0;
                    don.1 -= strip.1;
                    let wide = sum_rect(a, b, rj - 1, rj + 1);
                    v.0 += wide.0;
                    v.1 += wide.1;
                }
                for (a, b) in [(rj - wb as isize, rj - p.peak as isize - 1),
                               (rj + p.peak as isize + 1, rj + wb as isize)] {
                    let strip = sum_rect(ri, ri, a, b);
                    don.0 -= strip.0;
                    don.1 -= strip.1;
                    let wide = sum_rect(ri - 1, ri + 1, a, b);
                    h.0 += wide.0;
                    h.1 += wide.1;
                }

                let cv = c.get(row, col);
                if cv.is_nan() {
                    continue;
                }
                let (k1, k2) = (norm.get(row).copied().unwrap_or(1.0),
                                norm.get(col).copied().unwrap_or(1.0));
                if !(k1.is_finite() && k2.is_finite()) {
                    continue;
                }
                let dd = d[diag.min(d.len() - 1)];
                let conv = |x: (f64, f64)| -> f64 {
                    if x.1 > 0.0 { (x.0 * dd / x.1) * k1 * k2 } else { f64::NAN }
                };
                let (e_bl, e_donut, e_h, e_v) = (conv(bl), conv(don), conv(h), conv(v));
                let o = (cv as f64 * k1 * k2).round();
                if !(o.is_finite() && o >= 0.0) {
                    continue;
                }
                out.push(Pixel {
                    i: row, j: col, observed: o as u32,
                    e_bl, e_donut, e_h, e_v,
                    b_bl: bvalue(e_bl), b_donut: bvalue(e_donut),
                    b_h: bvalue(e_h), b_v: bvalue(e_v),
                });
            }
            out
        })
        .collect()
}

/// Reverse-cumulative array: `out[j] = sum_{k>=j} a[k]`.
fn reverse_cumulative(a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    let mut acc = 0.0;
    for j in (0..a.len()).rev() {
        acc += a[j];
        out[j] = acc;
    }
    out
}

fn poisson_pmf(mu: f64, width: usize) -> Vec<f64> {
    let mut pmf = vec![0.0; width];
    if mu < 700.0 {
        let mut term = (-mu).exp();
        for (k, slot) in pmf.iter_mut().enumerate() {
            *slot = term;
            term = term * mu / (k as f64 + 1.0);
        }
    } else {
        // exp(-mu) underflows to zero past mu ~ 745, which would zero the whole
        // PMF and leave the stratum's threshold at its "admit nothing" sentinel.
        // Carry the term in log space instead (Java's PoissonDistributionImpl
        // does not underflow here either).
        let ln_mu = mu.ln();
        let mut lt = -mu;
        for (k, slot) in pmf.iter_mut().enumerate() {
            *slot = lt.exp();
            lt += ln_mu - (k as f64 + 1.0).ln();
        }
    }
    pmf
}

/// `calculateThresholdAndFDR`: per stratum, the observed count at which the
/// Poisson tail stops dominating, plus the empirical FDR at each count.
pub fn thresholds_and_fdr(hist: &[Vec<u64>], fdr: f64) -> (Vec<usize>, Vec<Vec<f64>>) {
    // `thresholdBL` etc. are initialised to w2, so a stratum with no data
    // admits nothing.
    let mut threshold = vec![W2; W1_MAX + 1];
    let mut fdrlog = vec![vec![0.0f64; W2]; W1_MAX + 1];
    for index in 0..=W1_MAX {
        let total = hist[index][0] as f64;
        if total <= 0.0 {
            continue;
        }
        let pmf = poisson_pmf(stratum_mu(index), W2);
        let expected: Vec<f64> = pmf.iter().map(|x| x * total).collect();
        let rcs_expected = reverse_cumulative(&expected);
        let rcs_hist: Vec<f64> = {
            // QUIRK: rcsHist is ALREADY reverse-cumulative when passed in, so
            // hist[index][j] means "observed >= j" — we build it that way below.
            hist[index].iter().map(|x| *x as f64).collect()
        };
        // Juicebox writes this test as `fdr * rcsExpected[j] <= rcsHist[j]`, but
        // the `fdr` it passes is the RECIPROCAL of the user's value
        // (`HiCCUPSUtils.extractFDRValues` returns `inverseArrayValues`, so the
        // default 0.1 arrives as 10). With `fdr` here being the plain 0.1 the
        // same test reads `rcsExpected[j] <= fdr * rcsHist[j]`, i.e. the
        // empirical FDR at cutoff j, rcsExpected[j] / rcsHist[j], is <= fdr.
        for j in 0..W2 {
            if rcs_expected[j] <= fdr * rcs_hist[j] {
                threshold[index] = if j == 0 { W2 - 2 } else { j - 1 };
                break;
            }
        }
        for j in 0..W2 {
            if rcs_hist[j] > 0.0 {
                fdrlog[index][j] = rcs_expected[j] / rcs_hist[j];
            } else {
                break;
            }
        }
    }
    (threshold, fdrlog)
}

/// Build the reverse-cumulative observed histograms, one per expected stratum.
pub fn build_histograms(pixels: &[Pixel], which: u8) -> Vec<Vec<u64>> {
    let mut hist = vec![vec![0u64; W2]; W1_MAX + 1];
    for px in pixels {
        let (b, e) = match which {
            0 => (px.b_bl, px.e_bl),
            1 => (px.b_donut, px.e_donut),
            2 => (px.b_h, px.e_h),
            _ => (px.b_v, px.e_v),
        };
        if !e.is_finite() {
            continue;
        }
        let o = (px.observed as usize).min(W2 - 1);
        hist[b][o] += 1;
    }
    // make each stratum reverse-cumulative: entry j counts observed >= j
    for row in hist.iter_mut() {
        let mut acc = 0u64;
        for j in (0..W2).rev() {
            acc += row[j];
            row[j] = acc;
        }
    }
    hist
}

/// Full calling pass: thresholds, then `fdrThresholdsSatisfied`, then coalescing.
pub fn call(pixels: &[Pixel], p: &Params, norm: &[f64]) -> Vec<Loop> {
    call_grouped(pixels, None, p, norm)
}

/// `call` with an optional per-pixel group index. With `groups == None` (or
/// `p.ihw == None`) this is exactly the stock procedure: one set of histograms
/// and thresholds over all pixels. With groups, each group g gets its own
/// histograms and thresholds at `p.fdr * p.ihw.weights[g]`; everything after
/// the threshold stage (mapq filter, coalescing, enrichment, fdr-sum) is
/// unchanged, so the only thing that moves is WHICH pixels reach it.
pub fn call_grouped(pixels: &[Pixel], groups: Option<&[u8]>, p: &Params, norm: &[f64]) -> Vec<Loop> {
    let (ng, weights): (usize, Vec<f64>) = match (&p.ihw, groups) {
        (Some(ihw), Some(_)) => (ihw.ngroups(), ihw.weights.clone()),
        _ => (1, vec![1.0]),
    };
    let grp = |k: usize| -> usize { groups.map_or(0, |g| g[k] as usize) };
    // thr[g][which][stratum], fdl[g][which][stratum][observed]
    let mut thr: Vec<Vec<Vec<usize>>> = Vec::with_capacity(ng);
    let mut fdl: Vec<Vec<Vec<Vec<f64>>>> = Vec::with_capacity(ng);
    for g in 0..ng {
        let sub: Vec<Pixel> = if ng == 1 {
            Vec::new()
        } else {
            pixels.iter().enumerate().filter(|(k, _)| grp(*k) == g).map(|(_, px)| *px).collect()
        };
        let src: &[Pixel] = if ng == 1 { pixels } else { &sub };
        let mut t4 = Vec::new();
        let mut f4 = Vec::new();
        for which in 0..4u8 {
            let h = build_histograms(src, which);
            let (t, f) = thresholds_and_fdr(&h, p.fdr * weights[g]);
            t4.push(t);
            f4.push(f);
        }
        thr.push(t4);
        fdl.push(f4);
    }
    // A pixel is a candidate only if its observed count clears the per-stratum
    // threshold of all four neighbourhoods (see `thresholds_and_fdr`).
    let cand: Vec<(usize, &Pixel)> = pixels
        .iter()
        .enumerate()
        .filter(|(k, px)| {
            let t = &thr[grp(*k)];
            let o = px.observed as usize;
            o > t[0][px.b_bl] && o > t[1][px.b_donut]
                && o > t[2][px.b_h] && o > t[3][px.b_v]
        })
        .collect();

    let idx = |o: u32| (o as usize).min(W2 - 1);

    // ORDER MATTERS. `HiCCUPSUtils.postProcess` runs
    //   removeLowMapQFeatures -> coalesceFeaturesToCentroid -> filterOutFeaturesByFDR
    // and the enrichment criteria live INSIDE `fdrThresholdsSatisfied`, i.e.
    // they are applied AFTER coalescing. Filtering first (as an earlier version
    // of this port did) shrinks the clusters, which changes `numCollapsed` --
    // and `numCollapsed > 1` is what waives the fdr-sum test.
    let staged: Vec<Loop> = cand
        .iter()
        // removeLowMapQFeatures runs FIRST in postProcess, before coalescing
        .filter(|(_, px)| nearby_values_clear(norm, px.i) && nearby_values_clear(norm, px.j))
        .map(|(k, px)| {
            let f = &fdl[grp(*k)];
            Loop {
                i: px.i, j: px.j, observed: px.observed,
                e_bl: px.e_bl, e_donut: px.e_donut, e_h: px.e_h, e_v: px.e_v,
                fdr_sum: f[0][px.b_bl][idx(px.observed)]
                    + f[1][px.b_donut][idx(px.observed)]
                    + f[2][px.b_h][idx(px.observed)]
                    + f[3][px.b_v][idx(px.observed)],
                num_collapsed: 1,
            }
        })
        .collect();
    let clusters = coalesce(staged, p);
    let out: Vec<Loop> = clusters
        .into_iter()
        .filter(|l| {
            let o = l.observed as f64;
            o > p.t2 * l.e_bl
                && o > p.t2 * l.e_donut
                && o > p.t1 * l.e_h
                && o > p.t1 * l.e_v
                && (o > p.t3 * l.e_bl || o > p.t3 * l.e_donut)
                && (l.num_collapsed > 1 || l.fdr_sum <= p.fdrsum)
        })
        .collect();
    if std::env::var("JBHC_DEBUG").is_ok() {
        eprintln!("  [hiccups] coalesced -> {} clusters -> {} after enrichment+fdr",
                  cand.len(), out.len());
    }
    out
}

/// `HiCCUPSUtils` centroid merge: absorb neighbours within the cluster radius,
/// recomputing the centroid and GROWING the radius by the furthest member.
/// A cluster of more than one pixel bypasses the fdr-sum test (`numCollapsed > 1`).
pub fn coalesce(mut loops: Vec<Loop>, p: &Params) -> Vec<Loop> {
    let radius0 = (p.centroid_bp / p.res) as f64;
    loops.sort_by(|a, b| b.observed.cmp(&a.observed));
    let mut used = vec![false; loops.len()];
    let mut out = Vec::new();
    for a in 0..loops.len() {
        if used[a] {
            continue;
        }
        used[a] = true;
        let mut members = vec![a];
        let (mut cx, mut cy) = (loops[a].i as f64, loops[a].j as f64);
        let mut radius = radius0;
        let mut grew = true;
        while grew {
            grew = false;
            for b in 0..loops.len() {
                if used[b] {
                    continue;
                }
                let dx = cx - loops[b].i as f64;
                let dy = cy - loops[b].j as f64;
                if dx.hypot(dy) <= radius {
                    used[b] = true;
                    members.push(b);
                    cx = members.iter().map(|&m| loops[m].i as f64).sum::<f64>() / members.len() as f64;
                    cy = members.iter().map(|&m| loops[m].j as f64).sum::<f64>() / members.len() as f64;
                    let r = members
                        .iter()
                        .map(|&m| (cx - loops[m].i as f64).hypot(cy - loops[m].j as f64))
                        .fold(0.0f64, f64::max)
                        .round();
                    radius = radius0 + r;
                    grew = true;
                }
            }
        }
        let mut rep = loops[a].clone();
        rep.num_collapsed = members.len();
        // the fdr-sum / numCollapsed gate is applied by the caller, AFTER this,
        // matching postProcess's coalesce-then-filter order
        out.push(rep);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvalue_bins_are_log_base_two_thirds() {
        assert_eq!(bvalue(0.5), 0, "values <= 1 fall in stratum 0");
        assert_eq!(bvalue(1.0), 0);
        // stratum k holds e in [2^(k/3), 2^((k+1)/3))
        for k in 1..12usize {
            let mid = (2f64).powf((k as f64 + 0.5) / 3.0);
            assert_eq!(bvalue(mid), k, "e={mid} should land in stratum {k}");
        }
        assert_eq!(bvalue(1e30), W1_MAX, "capped at W1_MAX");
    }

    #[test]
    fn stratum_mu_matches_the_binning() {
        // generatePoissonPMF uses mu = 2^((index+1)/3)
        assert!((stratum_mu(0) - (2f64).powf(1.0 / 3.0)).abs() < 1e-12);
        assert!((stratum_mu(2) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn poisson_pmf_survives_large_means() {
        // stratum 28 and up have mu > 745, where exp(-mu) is zero in f64
        for idx in [27usize, 28, 33, W1_MAX] {
            let mu = stratum_mu(idx);
            let pmf = poisson_pmf(mu, W2);
            let s: f64 = pmf.iter().sum();
            if mu + 10.0 * mu.sqrt() < W2 as f64 {
                assert!((s - 1.0).abs() < 1e-6, "mu {mu}: sum {s}");
            } else {
                assert!(s > 0.0 && s <= 1.0 + 1e-6, "mu {mu}: sum {s}");
            }
        }
        // the two branches agree where both are valid
        let a = poisson_pmf(699.0, 2000);
        let b = poisson_pmf(700.0, 2000);
        assert!((a[699] - b[700]).abs() / a[699] < 0.01);
    }

    #[test]
    fn poisson_pmf_sums_to_one() {
        let pmf = poisson_pmf(4.0, 200);
        assert!((pmf.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // and matches the closed form at a couple of points
        assert!((pmf[0] - (-4.0f64).exp()).abs() < 1e-12);
        assert!((pmf[1] - 4.0 * (-4.0f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn reverse_cumulative_counts_at_least_j() {
        let r = reverse_cumulative(&[1.0, 2.0, 3.0]);
        assert_eq!(r, vec![6.0, 5.0, 3.0]);
    }

    #[test]
    fn coalesce_merges_neighbours_and_counts_them() {
        let p = Params::default();
        let mk = |i, j, o| Loop { i, j, observed: o, e_bl: 0.0, e_donut: 0.0, e_h: 0.0,
                                  e_v: 0.0, fdr_sum: 1.0, num_collapsed: 1 };
        // two adjacent pixels merge into one cluster; a distant one stays alone.
        // coalesce no longer applies the fdr gate -- that is the caller's job.
        let out = coalesce(vec![mk(10, 20, 50), mk(11, 21, 40), mk(200, 400, 30)], &p);
        assert_eq!(out.len(), 2);
        let merged = out.iter().find(|l| l.num_collapsed == 2).expect("neighbours merge");
        assert_eq!((merged.i, merged.j), (10, 20), "highest-observed pixel represents");
        assert!(out.iter().any(|l| l.num_collapsed == 1), "the distant pixel stays alone");
    }
}

/// Per-chromosome driver: build the normalized band, its distance expectation,
/// then scan and call.
pub fn run_chrom(
    f: &crate::hic::HicFile,
    chrom: &str,
    res: i32,
    norm_name: &str,
    p: &Params,
) -> anyhow::Result<Vec<Loop>> {
    run_chrom_ihw(f, chrom, res, norm_name, p, None, None)
}

/// `run_chrom` with the two optional Arm D inputs: the chromosome's directional
/// noise halves (`up`, `dn`, one value per bin) and a sink for a binary per-pixel
/// dump (`chrom_id u8, i u32, j u32, observed u16, b_bl..b_v u8 x4, cov f32`)
/// from which `analysis/fit_ihw.py` learns the group weights offline.
pub fn run_chrom_ihw(
    f: &crate::hic::HicFile,
    chrom: &str,
    res: i32,
    norm_name: &str,
    p: &Params,
    dir_tracks: Option<(&[f64], &[f64])>,
    emit: Option<&mut dyn std::io::Write>,
) -> anyhow::Result<Vec<Loop>> {
    let nv = f.norm_vector(chrom, res, norm_name)?;
    let contacts = f.band_contacts(chrom, res, p.band as u32)?;
    if contacts.is_empty() {
        return Ok(Vec::new());
    }
    let n = nv.len();
    let mut c = Band::new(n, p.band);
    let mut sum = vec![0.0f64; p.band + 1];
    let mut cnt = vec![0.0f64; p.band + 1];
    for ct in &contacts {
        let (i, j) = (ct.bin1 as usize, ct.bin2 as usize);
        if i >= n || j >= n || j < i || j - i > p.band {
            continue;
        }
        let dn = nv[i] * nv[j];
        if !dn.is_finite() || dn == 0.0 {
            continue;
        }
        let v = ct.count as f64 / dn;
        if !v.is_finite() {
            continue;
        }
        c.set(i, j, v as f32);
        sum[j - i] += v;
    }
    // expected by separation over mappable bin pairs
    let mappable: Vec<bool> = nv.iter().map(|z| z.is_finite() && *z != 0.0).collect();
    for k in 0..=p.band {
        let mut m = 0.0f64;
        for i in 0..n.saturating_sub(k) {
            if mappable[i] && mappable[i + k] {
                m += 1.0;
            }
        }
        cnt[k] = m;
    }
    let d: Vec<f64> = (0..=p.band)
        .map(|k| if cnt[k] > 0.0 { sum[k] / cnt[k] } else { 0.0 })
        .collect();
    let pixels = scan(&c, &d, &nv, p);
    let cov: Option<Vec<f64>> = dir_tracks.map(|(up, dn)| {
        pixels.iter().map(|px| {
            if px.i < up.len() && px.j < up.len() { dir_minus_off(up, dn, px.i, px.j) } else { f64::NAN }
        }).collect()
    });
    if let (Some(w), Some(cv)) = (emit, &cov) {
        let cid: u8 = chrom.trim_start_matches("chr").parse::<u8>().unwrap_or(if chrom.ends_with('X') { 23 } else { 0 });
        for (px, c) in pixels.iter().zip(cv.iter()) {
            w.write_all(&[cid])?;
            w.write_all(&(px.i as u32).to_le_bytes())?;
            w.write_all(&(px.j as u32).to_le_bytes())?;
            w.write_all(&(px.observed.min(u16::MAX as u32) as u16).to_le_bytes())?;
            w.write_all(&[px.b_bl as u8, px.b_donut as u8, px.b_h as u8, px.b_v as u8])?;
            w.write_all(&(*c as f32).to_le_bytes())?;
        }
    }
    let groups: Option<Vec<u8>> = match (&p.ihw, &cov) {
        (Some(ihw), Some(cv)) => Some(cv.iter().map(|c| ihw.group(*c) as u8).collect()),
        _ => None,
    };
    Ok(call_grouped(&pixels, groups.as_deref(), p, &nv))
}

#[cfg(test)]
mod mapq_tests {
    use super::*;

    #[test]
    fn nearby_values_clear_rejects_a_nan_within_the_neighbourhood() {
        let mut v = vec![1.0f64; 40];
        assert!(nearby_values_clear(&v, 20));
        v[25] = f64::NAN; // exactly KR_NEIGHBORHOOD away
        assert!(!nearby_values_clear(&v, 20));
        assert!(nearby_values_clear(&v, 10), "far enough away is still fine");
    }

    #[test]
    fn anchors_near_the_array_edge_are_rejected() {
        let v = vec![1.0f64; 40];
        assert!(!nearby_values_clear(&v, 2), "window runs off the start");
        assert!(!nearby_values_clear(&v, 38), "window runs off the end");
        assert!(nearby_values_clear(&v, 5), "exactly in range at the boundary");
        assert!(nearby_values_clear(&v, 34), "and at the other boundary");
    }
}

#[cfg(test)]
mod res_defaults {
    use super::*;
    #[test]
    fn peak_and_window_follow_resolution() {
        assert_eq!((Params::for_resolution(25_000).peak, Params::for_resolution(25_000).window), (1, 3));
        assert_eq!((Params::for_resolution(10_000).peak, Params::for_resolution(10_000).window), (2, 5));
        assert_eq!((Params::for_resolution(5_000).peak, Params::for_resolution(5_000).window), (4, 7));
        // the window must cover a comparable genomic span across resolutions
        let a = Params::for_resolution(10_000);
        let b = Params::for_resolution(5_000);
        assert!(b.window * 5_000 >= a.window * 10_000 / 2,
                "5 kb window must not collapse to half the genomic span");
    }
}
