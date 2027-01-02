//! Image operations matching SIP's pipeline (ImageJ semantics).
//!
//! SIP enhances contrast, applies a Gaussian, then an opening followed by a
//! closing (its `topHat()` does NOT subtract, despite the name), and finds
//! maxima with ImageJ's MaximumFinder. Each step is reproduced here so the
//! candidate list is comparable; the scoring that follows is the part we intend
//! to change.

/// Row-major single-channel image.
#[derive(Clone)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Img {
    pub fn new(w: usize, h: usize) -> Self {
        Img { w, h, v: vec![0.0; w * h] }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 { self.v[y * self.w + x] }
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: f32) { self.v[y * self.w + x] = z; }
}

/// ImageJ `ContrastEnhancer.stretchHistogram` with normalize: saturate
/// `saturated` percent of pixels at each end, then rescale linearly to [0,1].
pub fn stretch_histogram(img: &mut Img, saturated: f64) {
    let mut s: Vec<f32> = img.v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() { return; }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // ImageJ saturates `saturated`% of pixels TOTAL, split between both ends
    let frac = (saturated / 200.0).clamp(0.0, 0.49);
    let lo = s[((s.len() - 1) as f64 * frac) as usize];
    let hi = s[((s.len() - 1) as f64 * (1.0 - frac)) as usize];
    let d = (hi - lo) as f64;
    if d <= 0.0 { return; }
    for p in img.v.iter_mut() {
        if !p.is_finite() { *p = 0.0; continue; }
        *p = (((*p - lo) as f64 / d).clamp(0.0, 1.0)) as f32;
    }
}

/// Separable Gaussian blur, sigma in pixels.
pub fn gaussian(img: &mut Img, sigma: f64) {
    if sigma <= 0.0 { return; }
    let r = (sigma * 3.5).ceil() as isize;
    let mut k = Vec::with_capacity((2 * r + 1) as usize);
    let mut sum = 0.0f64;
    for i in -r..=r {
        let e = (-(i as f64 * i as f64) / (2.0 * sigma * sigma)).exp();
        k.push(e); sum += e;
    }
    for x in k.iter_mut() { *x /= sum; }
    let (w, h) = (img.w, img.h);
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {                       // horizontal
        for x in 0..w {
            let mut a = 0.0f64;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as isize + j as isize - r).clamp(0, w as isize - 1) as usize;
                a += *kv * img.v[y * w + xx] as f64;
            }
            tmp[y * w + x] = a as f32;
        }
    }
    for y in 0..h {                       // vertical
        for x in 0..w {
            let mut a = 0.0f64;
            for (j, kv) in k.iter().enumerate() {
                let yy = (y as isize + j as isize - r).clamp(0, h as isize - 1) as usize;
                a += *kv * tmp[yy * w + x] as f64;
            }
            img.v[y * w + x] = a as f32;
        }
    }
}

/// Offsets of a circular kernel, matching ImageJ `RankFilters.makeLineRadii`.
///
/// Two details are load-bearing and easy to get wrong: ImageJ snaps two radius
/// ranges to legacy values, and it truncates `radius^2` to an integer before
/// adding one. A plain `dx^2+dy^2 <= radius^2+1` disagrees for non-integer
/// radii — including 1.5, which is SIP's default Gaussian radius.
fn disk(radius: f64) -> Vec<(isize, isize)> {
    let mut radius = radius;
    if radius >= 1.5 && radius < 1.75 {
        radius = 1.75;
    } else if radius >= 2.5 && radius < 2.85 {
        radius = 2.85;
    }
    let r2 = (radius * radius) as i64 + 1;
    let k = ((r2 as f64) + 1e-10).sqrt() as isize;
    let mut o = Vec::new();
    for dy in -k..=k {
        for dx in -k..=k {
            if (dx * dx + dy * dy) as i64 <= r2 { o.push((dx, dy)); }
        }
    }
    o
}

fn rank(img: &Img, radius: f64, want_max: bool) -> Img {
    let off = disk(radius);
    let mut out = Img::new(img.w, img.h);
    for y in 0..img.h {
        for x in 0..img.w {
            let mut best = if want_max { f32::NEG_INFINITY } else { f32::INFINITY };
            for (dx, dy) in &off {
                let xx = (x as isize + dx).clamp(0, img.w as isize - 1) as usize;
                let yy = (y as isize + dy).clamp(0, img.h as isize - 1) as usize;
                let v = img.at(xx, yy);
                if want_max { if v > best { best = v; } } else if v < best { best = v; }
            }
            out.set(x, y, best);
        }
    }
    out
}

pub fn min_filter(img: &mut Img, radius: f64) { *img = rank(img, radius, false); }
pub fn max_filter(img: &mut Img, radius: f64) { *img = rank(img, radius, true); }

/// SIP's `topHat()`: gaussian, then MIN, MAX, MAX, MIN — an opening followed by
/// a closing. Named for the morphological top-hat but it never subtracts.
/// Sliding-window minimum over a flat SQUARE structuring element, separable.
/// Border pixels replicate the edge (MorphoLibJ pads so borders do not erode).
fn square_rank(img: &Img, radius: usize, want_max: bool) -> Img {
    let (w, h) = (img.w, img.h);
    let pick = |a: f32, b: f32| if want_max { a.max(b) } else { a.min(b) };
    let mut tmp = Img { w, h, v: vec![0.0; w * h] };
    for y in 0..h {
        for x in 0..w {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            let mut acc = img.v[y * w + lo];
            for xx in lo + 1..=hi {
                acc = pick(acc, img.v[y * w + xx]);
            }
            tmp.v[y * w + x] = acc;
        }
    }
    let mut out = Img { w, h, v: vec![0.0; w * h] };
    for x in 0..w {
        for y in 0..h {
            let lo = y.saturating_sub(radius);
            let hi = (y + radius).min(h - 1);
            let mut acc = tmp.v[lo * w + x];
            for yy in lo + 1..=hi {
                acc = pick(acc, tmp.v[yy * w + x]);
            }
            out.v[y * w + x] = acc;
        }
    }
    out
}

/// MorphoLibJ `Morphology.whiteTopHat` with a SQUARE structuring element:
/// `img - opening(img)`, where opening = erosion followed by dilation.
pub fn white_top_hat_square(img: &mut Img, radius: usize) {
    let eroded = square_rank(img, radius, false);
    let opened = square_rank(&eroded, radius, true);
    for i in 0..img.v.len() {
        img.v[i] -= opened.v[i];
    }
}

/// SIP's real pre-processing chain, as invoked by `CallLoops.imageProcessing`
/// in v1.6.1 — NOT the `ImageProcessingMethod.topHat()` helper, which is dead
/// code in this release and omits both the top-hat and the second blur:
///
///   enhanceContrast -> gaussian -> whiteTopHat(SQUARE r=40) -> gaussian
///     -> MIN(min_r) -> MAX(max_r) -> MAX(max_r) -> MIN(min_r)
///
/// The caller applies `stretch_histogram` beforehand.
pub fn sip_filter(img: &mut Img, gauss: f64, min_r: f64, max_r: f64) {
    sip_filter_full(img, gauss, min_r, max_r, Some(40));
}

/// As `sip_filter`, with the top-hat structuring-element radius configurable
/// (`None` reproduces the older, top-hat-free behaviour for comparison).
pub fn sip_filter_full(img: &mut Img, gauss: f64, min_r: f64, max_r: f64, tophat: Option<usize>) {
    gaussian(img, gauss);
    if let Some(r) = tophat {
        white_top_hat_square(img, r);
        gaussian(img, gauss);
    }
    min_filter(img, min_r);
    max_filter(img, max_r);
    max_filter(img, max_r);
    min_filter(img, min_r);
}

/// ImageJ `MaximumFinder` with SINGLE_POINTS: flood downhill from each candidate
/// peak; a region that reaches a pixel already owned by a higher maximum is
/// merged into it rather than reported. `tolerance` is the allowed drop.
///
/// `floor` excludes flat background. Without it a Hi-C tile is mostly an
/// enormous constant region outside the diagonal band, every pixel of which is
/// trivially a local maximum, and each one floods the whole region — quadratic.
pub fn find_maxima_above(img: &Img, tolerance: f32, floor: f32) -> Vec<(usize, usize)> {
    let (w, h) = (img.w, img.h);
    let mut cand: Vec<usize> = Vec::new();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let v = img.at(x, y);
            if !v.is_finite() || v <= floor { continue; }
            let mut is_max = true;
            'n: for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 { continue; }
                    let vv = img.at((x as isize + dx) as usize, (y as isize + dy) as usize);
                    if vv > v { is_max = false; break 'n; }
                }
            }
            if is_max { cand.push(y * w + x); }
        }
    }
    cand.sort_by(|a, b| img.v[*b].partial_cmp(&img.v[*a]).unwrap());
    let mut owner = vec![u32::MAX; w * h];
    let mut out = Vec::new();
    for (rank_i, &start) in cand.iter().enumerate() {
        if owner[start] != u32::MAX { continue; }
        let peak = img.v[start];
        let drop_to = peak - tolerance;
        let mut stack = vec![start];
        let mut region = Vec::new();
        let mut merged = false;
        while let Some(p) = stack.pop() {
            if owner[p] == rank_i as u32 { continue; }
            if owner[p] != u32::MAX { merged = true; continue; }
            if img.v[p] < drop_to || img.v[p] <= floor || !img.v[p].is_finite() { continue; }
            owner[p] = rank_i as u32;
            region.push(p);
            let (px, py) = (p % w, p / w);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let nx = px as isize + dx; let ny = py as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize { continue; }
                    stack.push(ny as usize * w + nx as usize);
                }
            }
        }
        // Pixels stay marked whether or not this candidate is reported. Clearing
        // them on merge makes every later candidate re-flood the same region,
        // which is quadratic: one 1024^2 tile took 166s to emit 68 maxima.
        let _ = region;
        if !merged {
            out.push((start % w, start / w));
        }
    }
    out
}

/// Convenience wrapper with no floor.
pub fn find_maxima(img: &Img, tolerance: f32) -> Vec<(usize, usize)> {
    find_maxima_above(img, tolerance, f32::NEG_INFINITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_top_hat_removes_broad_background() {
        // a flat pedestal is background at scale r; a narrow spike survives it
        let mut img = Img { w: 41, h: 41, v: vec![5.0; 41 * 41] };
        img.set(20, 20, 40.0);
        white_top_hat_square(&mut img, 4);
        assert!(img.at(20, 20) > 30.0, "spike must survive the top-hat");
        assert!(img.at(2, 2).abs() < 1e-5, "flat pedestal must be removed");
    }

    #[test]
    fn square_rank_is_separable_min_and_max() {
        let mut img = Img { w: 5, h: 5, v: vec![1.0; 25] };
        img.set(2, 2, 9.0);
        let d = square_rank(&img, 1, true);
        assert_eq!(d.at(1, 1), 9.0, "dilation spreads the peak by the radius");
        assert_eq!(d.at(0, 0), 1.0, "and no further");
        let e = square_rank(&img, 1, false);
        assert_eq!(e.at(2, 2), 1.0, "erosion removes an isolated peak");
    }

    #[test]
    fn disk_matches_imagej_radius_convention() {
        // r2 = (int)(radius^2) + 1, then dx^2 + dy^2 <= r2
        assert_eq!(disk(1.0).len(), 9);    // r2 = 2
        assert_eq!(disk(2.0).len(), 21);   // r2 = 5
        assert_eq!(disk(3.0).len(), 37);   // r2 = 10
        // the legacy snap: 1.5 is treated as 1.75, giving r2 = 4 not 3
        assert_eq!(disk(1.5).len(), disk(1.75).len());
        assert_eq!(disk(1.5).len(), 13);
        // and 2.5 is treated as 2.85 -> r2 = 9
        assert_eq!(disk(2.5).len(), disk(2.85).len());
    }

    #[test]
    fn opening_then_closing_removes_specks_but_keeps_blobs() {
        let mut im = Img::new(41, 41);
        im.set(5, 5, 1.0);                                   // isolated speck
        for y in 18..24 { for x in 18..24 { im.set(x, y, 1.0); } }  // 6x6 blob
        // pin the morphology path: this test is about open-then-close, not the
        // top-hat, whose 81x81 element is larger than this whole test image
        sip_filter_full(&mut im, 1.5, 2.0, 2.0, None);
        assert!(im.at(5, 5) < 0.2, "speck should be suppressed");
        assert!(im.at(21, 21) > 0.5, "blob should survive");
    }

    #[test]
    fn maxima_merge_within_tolerance() {
        let mut im = Img::new(31, 31);
        // one tall peak and a shoulder 0.05 below it, 2 px away
        im.set(10, 10, 1.0);
        im.set(12, 10, 0.95);
        gaussian(&mut im, 0.8);
        let strict = find_maxima(&im, 0.01);
        let loose = find_maxima(&im, 0.5);
        assert!(loose.len() <= strict.len(),
                "a larger tolerance must not report more maxima");
    }

    #[test]
    fn floor_excludes_flat_background() {
        // A Hi-C tile is mostly empty outside the diagonal band. Every pixel of
        // that flat region is trivially a local maximum, so the unfloored finder
        // has to flood the whole region before merging it away — correct, but
        // quadratic. The floor makes those pixels ineligible up front.
        let mut im = Img::new(200, 200);
        for y in 90..110 { for x in 90..110 { im.set(x, y, 0.5); } }
        im.set(100, 100, 1.0);
        gaussian(&mut im, 1.0);
        let floored = find_maxima_above(&im, 0.02, 1e-6);
        assert!(floored.iter().any(|(x, y)| x.abs_diff(100) <= 2 && y.abs_diff(100) <= 2),
                "the real peak must survive the floor");
        // nothing may be reported out in the untouched background
        assert!(floored.iter().all(|(x, y)| im.at(*x, *y) > 1e-6),
                "every reported maximum must be above the floor");
        assert!(floored.iter().all(|(x, y)| x.abs_diff(100) < 40 && y.abs_diff(100) < 40),
                "no maxima should be reported far from the only signal");
    }

    #[test]
    fn flood_marks_pixels_once_even_when_merged() {
        // A broad dome with many small bumps: all the bumps merge into the dome.
        // If merged regions were unmarked, each bump would re-flood the whole
        // dome and this would not finish quickly.
        let mut im = Img::new(300, 300);
        for y in 0..300 {
            for x in 0..300 {
                let (dx, dy) = (x as f64 - 150.0, y as f64 - 150.0);
                im.set(x, y, (1.0 - (dx * dx + dy * dy).sqrt() / 200.0).max(0.0) as f32);
            }
        }
        for i in 0..40 {
            let (x, y) = (60 + (i % 8) * 6, 60 + (i / 8) * 6);
            im.set(x, y, im.at(x, y) + 0.01);
        }
        let t = std::time::Instant::now();
        let m = find_maxima_above(&im, 0.2, 1e-6);
        assert!(t.elapsed().as_secs_f64() < 5.0, "flood must not be quadratic");
        assert!(m.len() <= 3, "bumps within tolerance must merge into the dome, got {}", m.len());
        assert!(!m.is_empty(), "the dome itself must be reported");
    }

    #[test]
    fn stretch_maps_into_unit_range() {
        let mut im = Img::new(10, 10);
        for (i, p) in im.v.iter_mut().enumerate() { *p = i as f32; }
        stretch_histogram(&mut im, 0.01);
        assert!(im.v.iter().all(|x| *x >= 0.0 && *x <= 1.0));
        assert!(im.v.iter().cloned().fold(f32::MIN, f32::max) > 0.9);
    }
}

/// Faithful port of ImageJ's `MaximumFinder.findMaxima` in `SINGLE_POINTS`
/// mode, which is what SIP calls (with `excludeOnEdges = true`).
///
/// Differences from the simpler `find_maxima` above, all of which change which
/// pixel is reported:
///   * the reported point is the CENTROID of the plateau (the connected pixels
///     equal to the peak value), not the seed pixel;
///   * a candidate is rejected when the flood can reach a strictly HIGHER
///     pixel, i.e. it belongs to another maximum;
///   * with `exclude_on_edges`, any maximum whose flood region touches the
///     image border is dropped.
///
/// Candidates are local maxima (>= all 8 neighbours), processed in descending
/// value order; the flood accepts pixels with `v > peak - tolerance`.
pub fn find_maxima_imagej(
    img: &Img,
    tolerance: f32,
    exclude_on_edges: bool,
) -> Vec<(usize, usize)> {
    let (w, h) = (img.w, img.h);
    if w < 3 || h < 3 {
        return Vec::new();
    }
    let mut cand: Vec<usize> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = img.at(x, y);
            if !v.is_finite() {
                continue;
            }
            let mut is_local = true;
            'n: for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    if img.at(nx as usize, ny as usize) > v {
                        is_local = false;
                        break 'n;
                    }
                }
            }
            if is_local {
                cand.push(y * w + x);
            }
        }
    }
    cand.sort_by(|a, b| {
        img.v[*b]
            .partial_cmp(&img.v[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut processed = vec![false; w * h];
    let mut visited_gen = vec![u32::MAX; w * h];
    let mut out = Vec::new();

    for (gen, &seed) in cand.iter().enumerate() {
        if processed[seed] {
            continue;
        }
        let v0 = img.v[seed];
        let floor = v0 - tolerance;
        let gen = gen as u32;
        let mut stack = vec![seed];
        let mut region = vec![seed];
        visited_gen[seed] = gen;
        let mut is_max = true;
        let mut touches_edge = seed % w == 0 || seed % w == w - 1 || seed / w == 0 || seed / w == h - 1;

        while let Some(p) = stack.pop() {
            let (px, py) = (p % w, p / w);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (px as isize + dx, py as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let n = ny as usize * w + nx as usize;
                    if visited_gen[n] == gen {
                        continue;
                    }
                    let vn = img.v[n];
                    if !vn.is_finite() {
                        continue;
                    }
                    if vn > v0 {
                        // a higher pixel is reachable within tolerance: this
                        // candidate belongs to that maximum, not its own
                        is_max = false;
                        continue;
                    }
                    if processed[n] {
                        // already claimed by an earlier, higher maximum
                        is_max = false;
                        continue;
                    }
                    if vn > floor {
                        visited_gen[n] = gen;
                        region.push(n);
                        stack.push(n);
                        if nx == 0 || ny == 0 || nx == w as isize - 1 || ny == h as isize - 1 {
                            touches_edge = true;
                        }
                    }
                }
            }
        }
        for &p in &region {
            processed[p] = true;
        }
        if !is_max || (exclude_on_edges && touches_edge) {
            continue;
        }
        // SINGLE_POINTS: report the centroid of the plateau at the peak value
        let (mut sx, mut sy, mut n) = (0usize, 0usize, 0usize);
        for &p in &region {
            if img.v[p] == v0 {
                sx += p % w;
                sy += p / w;
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        out.push((sx / n, sy / n));
    }
    out
}

#[cfg(test)]
mod imagej_maxima_tests {
    use super::*;

    fn flat(w: usize, h: usize, v: f32) -> Img {
        Img { w, h, v: vec![v; w * h] }
    }

    #[test]
    fn reports_plateau_centroid_not_seed() {
        let mut im = flat(11, 11, 0.0);
        // a 2x2 plateau at the same peak value; centroid is its middle
        for (x, y) in [(4, 4), (5, 4), (4, 5), (5, 5)] {
            im.set(x, y, 10.0);
        }
        let m = find_maxima_imagej(&im, 1.0, false);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0], (4, 4), "centroid of 4,5 x 4,5 truncates to (4,4)");
    }

    #[test]
    fn exclude_on_edges_drops_border_maxima() {
        let mut im = flat(11, 11, 0.0);
        im.set(0, 5, 10.0); // on the border
        im.set(5, 5, 10.0); // interior
        assert_eq!(find_maxima_imagej(&im, 1.0, false).len(), 2);
        let kept = find_maxima_imagej(&im, 1.0, true);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0], (5, 5));
    }

    #[test]
    fn tolerance_merges_a_lesser_neighbouring_bump() {
        let mut im = flat(21, 21, 0.0);
        im.set(8, 10, 10.0);
        im.set(12, 10, 9.5); // within tolerance of the taller peak
        for x in 9..12 {
            im.set(x, 10, 9.4); // a ridge connecting them above the floor
        }
        let m = find_maxima_imagej(&im, 1.0, false);
        assert_eq!(m.len(), 1, "the lesser bump must not be its own maximum");
        assert_eq!(m[0], (8, 10));
    }

    #[test]
    fn separated_peaks_both_survive() {
        let mut im = flat(21, 21, 0.0);
        im.set(5, 5, 10.0);
        im.set(15, 15, 10.0);
        assert_eq!(find_maxima_imagej(&im, 1.0, false).len(), 2);
    }
}

/// ImageJ `ContrastEnhancer.stretchHistogram` + `normalize`, for an integer
/// (ShortProcessor) image.
///
/// ImageJ scans the histogram rather than taking quantiles: with
/// `threshold = pixelCount * saturated / 200`, `hmin` is the first bin whose
/// running count STRICTLY exceeds the threshold, scanning up; `hmax` likewise
/// scanning down. `normalize` then maps [hmin, hmax] onto the full 16-bit
/// range, clamping outside. The two differ from a quantile search whenever bins
/// are heavily tied — which is the norm here, since these tiles are mostly zeros.
pub fn stretch_histogram_imagej(img: &mut Img, saturated: f64) {
    let n = img.v.len();
    if n == 0 {
        return;
    }
    let maxv = img.v.iter().cloned().fold(0.0f32, f32::max);
    if !(maxv > 0.0) {
        return;
    }
    let nbin = (maxv as usize).min(65535) + 1;
    let mut hist = vec![0usize; nbin + 1];
    for &v in &img.v {
        let b = (v.max(0.0) as usize).min(nbin);
        hist[b] += 1;
    }
    let threshold = (n as f64 * saturated / 200.0) as usize;

    let mut hmin = 0usize;
    let mut count = 0usize;
    for i in 0..=nbin {
        count += hist[i];
        if count > threshold {
            hmin = i;
            break;
        }
    }
    let mut hmax = nbin;
    count = 0;
    for i in (0..=nbin).rev() {
        count += hist[i];
        if count > threshold {
            hmax = i;
            break;
        }
    }
    if hmax <= hmin {
        return;
    }
    let (lo, hi) = (hmin as f64, hmax as f64);
    let scale = 65535.0 / (hi - lo);
    for v in img.v.iter_mut() {
        let z = ((*v as f64 - lo) * scale).clamp(0.0, 65535.0);
        *v = z as f32;
    }
}

#[cfg(test)]
mod stretch_tests {
    use super::*;

    #[test]
    fn histogram_scan_picks_bins_not_quantiles() {
        // 96 zeros and 4 distinct high values; with saturated=1.0 the threshold
        // is 100*1/200 = 0 pixels, so hmin/hmax are the first/last occupied bins
        let mut v = vec![0.0f32; 96];
        v.extend([10.0, 20.0, 30.0, 40.0]);
        let mut img = Img { w: 10, h: 10, v };
        stretch_histogram_imagej(&mut img, 1.0);
        assert_eq!(img.v[0], 0.0, "the zero floor maps to 0");
        let mx = img.v.iter().cloned().fold(0.0f32, f32::max);
        assert!((mx - 65535.0).abs() < 1.0, "the top occupied bin maps to 65535");
    }

    #[test]
    fn saturation_clamps_both_tails() {
        // 1000 pixels with values 0..999, saturated = 1.0 -> threshold = 5.
        // Scanning up, bin 5 is the first whose running count exceeds 5; scanning
        // down, bin 994. Everything outside [5, 994] clamps.
        let v: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let mut img = Img { w: 1000, h: 1, v };
        stretch_histogram_imagej(&mut img, 1.0);
        assert_eq!(img.v[5], 0.0, "hmin maps to 0");
        assert_eq!(img.v[0], 0.0, "below hmin clamps to 0");
        assert_eq!(img.v[994], 65535.0, "hmax maps to 65535");
        assert_eq!(img.v[999], 65535.0, "above hmax clamps to 65535");
    }

    #[test]
    fn bails_out_when_all_mass_is_in_one_bin() {
        // ImageJ only rescales `if (hmax > hmin)`; heavy ties leave it untouched
        let mut v = vec![1.0f32; 999];
        v.push(1000.0);
        let mut img = Img { w: 1000, h: 1, v };
        stretch_histogram_imagej(&mut img, 1.0);
        assert_eq!(img.v[999], 1000.0, "image must be left unscaled");
    }
}
