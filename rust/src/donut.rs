//! HiCCUPS-style donut enrichment, natively.
//!
//! HiCCUPS compares a pixel against four local expectations — donut, lower-left
//! quadrant, horizontal band, vertical band — and takes the LEAST significant,
//! so a pixel must beat every one of them. The published implementation wants a
//! GPU because it brute-forces each neighbourhood per pixel.
//!
//! All four regions are rectangles or differences of rectangles, so summed-area
//! tables make every neighbourhood O(1) instead of O(r^2). That is what lets
//! this run on a CPU in the same pass as the maxima detector.
//!
//! Sums are taken over NORMALIZED OBSERVED and over EXPECTED separately rather
//! than averaging O/E: the distance decay varies steeply across a donut close to
//! the diagonal, so an unweighted mean of O/E would be biased there.

/// Summed-area table with an inclusive-rectangle query.
pub struct Integral {
    w: usize,
    s: Vec<f64>,
}

impl Integral {
    pub fn new(v: &[f32], w: usize, h: usize) -> Self {
        let mut s = vec![0.0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            let mut run = 0.0f64;
            for x in 0..w {
                let val = v[y * w + x] as f64;
                run += if val.is_finite() { val } else { 0.0 };
                s[(y + 1) * (w + 1) + (x + 1)] = s[y * (w + 1) + (x + 1)] + run;
            }
        }
        Integral { w: w + 1, s }
    }
    /// Sum over the inclusive box [x0..=x1] x [y0..=y1]; empty when inverted.
    #[inline]
    pub fn rect(&self, x0: isize, y0: isize, x1: isize, y1: isize) -> f64 {
        if x1 < x0 || y1 < y0 { return 0.0; }
        // a box lying wholly off the low edge is empty; without this the
        // negative upper bound wraps when cast and the sum is garbage
        if x1 < 0 || y1 < 0 { return 0.0; }
        let x0 = x0.max(0) as usize; let y0 = y0.max(0) as usize;
        let x1 = (x1 as usize + 1).min(self.w - 1);
        let y1 = (y1 as usize + 1).min(self.s.len() / self.w - 1);
        if x1 <= x0 || y1 <= y0 { return 0.0; }
        self.s[y1 * self.w + x1] - self.s[y0 * self.w + x1]
            - self.s[y1 * self.w + x0] + self.s[y0 * self.w + x0]
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DonutParams {
    /// peak half-width excluded around the pixel
    pub p: isize,
    /// window half-width
    pub w: isize,
}

impl Default for DonutParams {
    fn default() -> Self { DonutParams { p: 2, w: 5 } }
}

#[derive(Debug, Clone, Copy)]
pub struct DonutScore {
    pub lambda: f32,
    pub observed: f32,
    /// Poisson tail against the least significant of the four expectations
    pub p_value: f64,
    /// lambda on the RAW COUNT scale (lambda * v_i * v_j). The enrichment ratio
    /// observed/lambda is meaningless when this is tiny: a couple of reads in a
    /// sparse neighbourhood produce an enormous ratio. Measured on real data,
    /// enrichment predicts being WRONG (AUC 0.17 on HCT116) precisely because
    /// the high-ratio tail is all low-lambda noise.
    pub lambda_raw: f32,
    /// per-neighbourhood expectations: donut, lower-left, horizontal, vertical.
    /// HiCCUPS requires the pixel to clear an ENRICHMENT ratio against each of
    /// these as well as the FDR — the FDR alone is far too permissive, because a
    /// modest excess over a small expectation is still highly significant.
    pub lambdas: [f32; 4],
}

/// Sum of a neighbourhood over one integral image.
/// `kind`: 0 donut, 1 lower-left quadrant, 2 horizontal band, 3 vertical band.
#[inline]
fn nb(t: &Integral, x: isize, y: isize, pr: &DonutParams, kind: u8) -> f64 {
    let (p, w) = (pr.p, pr.w);
    match kind {
        // window minus the cross through the centre: W - H - V + P
        0 => t.rect(x - w, y - w, x + w, y + w)
            - t.rect(x - w, y - p, x + w, y + p)
            - t.rect(x - p, y - w, x + p, y + w)
            + t.rect(x - p, y - p, x + p, y + p),
        // quadrant nearest the diagonal (larger row, smaller column)
        1 => t.rect(x + p + 1, y - w, x + w, y - p - 1),
        2 => t.rect(x - w, y - p, x + w, y + p) - t.rect(x - p, y - p, x + p, y + p),
        _ => t.rect(x - p, y - w, x + p, y + w) - t.rect(x - p, y - p, x + p, y + p),
    }
}

/// Poisson upper tail P(X >= k), forward recursion so no factorial overflows.
pub fn poisson_tail(k: f64, lambda: f64) -> f64 {
    if lambda <= 0.0 { return if k > 0.0 { 0.0 } else { 1.0 }; }
    let kk = k.floor().max(0.0);
    if kk <= 0.0 { return 1.0; }
    let n = kk as u64;
    if lambda >= 700.0 {
        // exp(-lambda) underflows to zero past ~745, which made the CDF zero and
        // the tail exactly 1 for every deep pixel. Same sum, term in log space.
        let ln_l = lambda.ln();
        let mut lt = -lambda;
        let mut cdf = lt.exp();
        for i in 1..=n {
            lt += ln_l - (i as f64).ln();
            cdf += lt.exp();
        }
        return (1.0 - cdf).clamp(0.0, 1.0);
    }
    let mut term = (-lambda).exp();
    let mut cdf = term;
    for i in 1..=n {
        term *= lambda / i as f64;
        cdf += term;
        if !cdf.is_finite() { return 0.0; }
    }
    (1.0 - cdf).clamp(0.0, 1.0)
}

/// Score one pixel. `obs` is normalized observed, `exp` the distance expectation,
/// both as tiles; the integral images are built once per tile by the caller.
/// `nfac` is v_i * v_j for this pixel. The Poisson test is applied on the RAW
/// count scale — normalized values are not counts, and testing them directly
/// inflates significance wherever the norm factors are below one.
pub fn score_pixel(
    obs_i: &Integral, exp_i: &Integral,
    obs_at: f32, exp_at: f32, nfac: f64,
    x: usize, y: usize, pr: &DonutParams,
) -> DonutScore {
    let (xi, yi) = (x as isize, y as isize);
    let mut lambda: f64 = 0.0;
    let mut lambdas = [0f32; 4];
    for kind in 0..4u8 {
        let so = nb(obs_i, xi, yi, pr, kind);
        let se = nb(exp_i, xi, yi, pr, kind);
        if se <= 0.0 { continue; }
        // ratio of local observed to local expected, carried onto this pixel
        let l = (so / se) * exp_at as f64;
        lambdas[kind as usize] = l as f32;
        // HiCCUPS keeps the LEAST significant neighbourhood: the largest lambda
        if l > lambda { lambda = l; }
    }
    let nf = if nfac.is_finite() && nfac > 0.0 { nfac } else { 1.0 };
    DonutScore {
        lambda: lambda as f32,
        lambda_raw: (lambda * nf) as f32,
        observed: obs_at,
        p_value: poisson_tail(obs_at as f64 * nf, lambda * nf),
        lambdas,
    }
}

/// Per-stratum BH thresholds from the FULL set of tested p-values.
///
/// The multiple-testing burden must include every pixel that was TESTED, not
/// only those that survived an enrichment pre-filter. Running BH on the
/// survivors shrinks m by an order of magnitude and inflates significance
/// accordingly — it called ~150x too many loops before this was separated out.
pub fn bh_thresholds(
    p: &[f32], stratum: &[u8], q: f64,
) -> std::collections::HashMap<u8, f64> {
    let mut by: std::collections::HashMap<u8, Vec<f32>> = std::collections::HashMap::new();
    for (i, s) in stratum.iter().enumerate() { by.entry(*s).or_default().push(p[i]); }
    let mut out = std::collections::HashMap::new();
    for (s, mut v) in by {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = v.len() as f64;
        let mut thr = 0.0f64;
        for (rank, pv) in v.iter().enumerate() {
            let lim = q * (rank as f64 + 1.0) / m;
            if (*pv as f64) <= lim { thr = *pv as f64; } else { break; }
        }
        out.insert(s, thr);
    }
    out
}

/// Benjamini-Hochberg within strata. HiCCUPS applies FDR inside bins of the
/// expected value rather than globally, because power varies enormously with
/// lambda; pooling would let the dense short-range bins set the threshold for
/// everything. Returns the accept mask.
pub fn bh_by_stratum(p: &[f64], stratum: &[usize], q: f64) -> Vec<bool> {
    let mut keep = vec![false; p.len()];
    let mut by: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for (i, s) in stratum.iter().enumerate() { by.entry(*s).or_default().push(i); }
    for (_, mut idx) in by {
        idx.sort_by(|a, b| p[*a].partial_cmp(&p[*b]).unwrap());
        let m = idx.len() as f64;
        let mut cut = 0usize;
        for (rank, i) in idx.iter().enumerate() {
            if p[*i] <= q * (rank as f64 + 1.0) / m { cut = rank + 1; }
        }
        for i in idx.iter().take(cut) { keep[*i] = true; }
    }
    keep
}

/// Stratum index for a lambda, in powers of 2^(1/3) as HiCCUPS does.
#[inline]
pub fn lambda_stratum(lambda: f32) -> usize {
    if !(lambda > 0.0) { return 0; }
    let l = (lambda as f64).log2() * 3.0;
    (l.max(0.0).min(60.0)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ones(w: usize, h: usize) -> Vec<f32> { vec![1.0; w * h] }

    #[test]
    fn integral_rect_counts_cells() {
        let t = Integral::new(&ones(20, 20), 20, 20);
        assert!((t.rect(0, 0, 4, 4) - 25.0).abs() < 1e-9);
        assert!((t.rect(3, 3, 3, 3) - 1.0).abs() < 1e-9);
        assert_eq!(t.rect(5, 5, 4, 9), 0.0, "inverted box is empty");
    }

    #[test]
    fn donut_is_window_minus_cross() {
        // on a field of ones every neighbourhood sum equals its cell count
        let t = Integral::new(&ones(40, 40), 40, 40);
        let pr = DonutParams { p: 2, w: 5 };
        let (x, y) = (20isize, 20isize);
        let win = (2 * pr.w + 1).pow(2) as f64;
        let cross = ((2 * pr.w + 1) * (2 * pr.p + 1) * 2 - (2 * pr.p + 1).pow(2)) as f64;
        assert!((nb(&t, x, y, &pr, 0) - (win - cross)).abs() < 1e-9);
        // the two bands exclude the centre square
        let band = ((2 * pr.w + 1) * (2 * pr.p + 1) - (2 * pr.p + 1).pow(2)) as f64;
        assert!((nb(&t, x, y, &pr, 2) - band).abs() < 1e-9);
        assert!((nb(&t, x, y, &pr, 3) - band).abs() < 1e-9);
        // and the quadrant is (w-p) x (w-p)
        assert!((nb(&t, x, y, &pr, 1) - ((pr.w - pr.p).pow(2)) as f64).abs() < 1e-9);
    }

    #[test]
    fn lambda_is_the_largest_expectation_so_the_test_is_conservative() {
        // hot horizontal band, flat elsewhere: the horizontal expectation is the
        // biggest, so it must be the one that sets lambda
        let (w, h) = (40usize, 40usize);
        let mut o = ones(w, h);
        for x in 0..w { for dy in 0..5 { o[(18 + dy) * w + x] = 8.0; } }
        let e = ones(w, h);
        let oi = Integral::new(&o, w, h); let ei = Integral::new(&e, w, h);
        let pr = DonutParams { p: 2, w: 5 };
        let s = score_pixel(&oi, &ei, o[20 * w + 20], 1.0, 1.0, 20, 20, &pr);
        let donut_only = nb(&oi, 20, 20, &pr, 0) / nb(&ei, 20, 20, &pr, 0);
        assert!(s.lambda as f64 >= donut_only - 1e-9,
                "lambda {} must be at least the donut expectation {}", s.lambda, donut_only);
    }

    #[test]
    fn enrichment_is_observed_over_each_expectation() {
        let s = DonutScore { lambda: 4.0, lambda_raw: 4.0, observed: 8.0, p_value: 0.0,
                             lambdas: [4.0, 2.0, 8.0, 16.0] };
        let e = enrichment(&s);
        assert!((e[0] - 2.0).abs() < 1e-6);
        assert!((e[1] - 4.0).abs() < 1e-6);
        assert!((e[3] - 0.5).abs() < 1e-6, "a large expectation must fail the ratio");
    }

    #[test]
    fn merge_keeps_the_best_pixel_per_region() {
        // one strong peak with two adjacent shoulders, plus a distant peak
        let pts = vec![(10, 20, 1e-9), (11, 20, 1e-7), (10, 21, 1e-6), (60, 80, 1e-8)];
        let k = merge_peaks(&pts, 2);
        assert_eq!(k.len(), 2, "adjacent pixels must collapse to one loop");
        assert!(k.contains(&0) && k.contains(&3));
    }

    #[test]
    fn poisson_uses_the_raw_count_scale() {
        // identical normalized values, but norm factors below one mean fewer
        // actual reads and so LESS significance
        let (w, h) = (40usize, 40usize);
        let o = vec![1.0f32; w * h]; let e = vec![1.0f32; w * h];
        let oi = Integral::new(&o, w, h); let ei = Integral::new(&e, w, h);
        let pr = DonutParams { p: 2, w: 5 };
        let hi = score_pixel(&oi, &ei, 10.0, 1.0, 4.0, 20, 20, &pr);
        let lo = score_pixel(&oi, &ei, 10.0, 1.0, 0.25, 20, 20, &pr);
        assert!(hi.p_value <= lo.p_value,
                "more underlying reads must not be less significant ({} vs {})",
                hi.p_value, lo.p_value);
    }

    #[test]
    fn lambda_raw_tracks_the_norm_factors() {
        // identical normalized values; the raw-scale lambda must scale with
        // v_i*v_j, since that is what says how many reads are really behind it
        let (w, h) = (40usize, 40usize);
        let o = vec![1.0f32; w * h]; let e = vec![1.0f32; w * h];
        let oi = Integral::new(&o, w, h); let ei = Integral::new(&e, w, h);
        let pr = DonutParams { p: 2, w: 5 };
        let hi = score_pixel(&oi, &ei, 10.0, 1.0, 8.0, 20, 20, &pr);
        let lo = score_pixel(&oi, &ei, 10.0, 1.0, 0.5, 20, 20, &pr);
        assert!(hi.lambda_raw > lo.lambda_raw);
        assert!((hi.lambda - lo.lambda).abs() < 1e-6, "normalized lambda is unchanged");
    }

    #[test]
    fn poisson_tail_survives_large_lambda() {
        // lambda > 745: exp(-lambda) == 0.0 in f64
        assert!(poisson_tail(2000.0, 1000.0) < 1e-9);
        assert!(poisson_tail(500.0, 1000.0) > 0.999);
        let mid = poisson_tail(1000.0, 1000.0);
        assert!(mid > 0.4 && mid < 0.6, "got {mid}");
        // continuous across the branch point (the tail moves ~0.011 per unit
        // of lambda here, so 0.1 of lambda is worth ~0.0011)
        let (a, b) = (poisson_tail(720.0, 699.9), poisson_tail(720.0, 700.0));
        assert!(b > a && b - a < 2e-3, "{a} vs {b}");
    }

    #[test]
    fn rect_off_the_low_edge_is_empty() {
        let v = vec![1.0f32; 100];
        let t = Integral::new(&v, 10, 10);
        assert_eq!(t.rect(-5, -5, -2, 3), 0.0);
        assert_eq!(t.rect(0, -4, 3, -2), 0.0);
        assert_eq!(t.rect(-2, -2, 1, 1), 4.0);
        assert_eq!(t.rect(8, 8, 12, 12), 4.0);
    }

    #[test]
    fn poisson_tail_behaves() {
        assert!(poisson_tail(30.0, 2.0) < 1e-9);
        assert!(poisson_tail(1.0, 100.0) > 0.999);
        assert_eq!(poisson_tail(0.0, 5.0), 1.0);
        assert!(poisson_tail(10.0, 3.0) > 0.0 && poisson_tail(10.0, 3.0) < 1.0);
    }

    #[test]
    fn bh_is_applied_within_strata_not_globally() {
        // stratum 0 is all tiny p-values, stratum 1 all large. Pooling would let
        // stratum 0 drag stratum 1 across the line; stratified BH must not.
        let mut p = vec![]; let mut s = vec![];
        for _ in 0..100 { p.push(1e-8); s.push(0usize); }
        for i in 0..100 { p.push(0.5 + i as f64 * 0.004); s.push(1usize); }
        let keep = bh_by_stratum(&p, &s, 0.01);
        assert_eq!(keep[..100].iter().filter(|k| **k).count(), 100);
        assert_eq!(keep[100..].iter().filter(|k| **k).count(), 0);
    }

    #[test]
    fn bh_threshold_tightens_as_the_tested_set_grows() {
        // the same handful of small p-values, judged against 100 tests vs 10000
        let mut small: Vec<f32> = vec![1e-6; 10];
        let mut st: Vec<u8> = vec![0; 10];
        let t_small = bh_thresholds(&small, &st, 0.01);
        for _ in 0..9990 { small.push(0.5); st.push(0); }
        let t_big = bh_thresholds(&small, &st, 0.01);
        assert!(t_big[&0] <= t_small[&0],
                "adding untested-but-tested pixels must not loosen the threshold");
        // and with 10000 tests, q*k/m for k=10 is 1e-5, so 1e-6 still passes
        assert!(t_big[&0] > 0.0);
    }

    #[test]
    fn lambda_strata_increase_with_lambda() {
        assert!(lambda_stratum(1.0) <= lambda_stratum(4.0));
        assert!(lambda_stratum(4.0) < lambda_stratum(64.0));
        assert_eq!(lambda_stratum(0.0), 0);
    }
}

/// Enrichment ratios against each neighbourhood, in the order
/// donut, lower-left, horizontal, vertical.
#[inline]
pub fn enrichment(s: &DonutScore) -> [f32; 4] {
    let mut e = [0f32; 4];
    for k in 0..4 {
        e[k] = if s.lambdas[k] > 0.0 { s.observed / s.lambdas[k] } else { f32::INFINITY };
    }
    e
}

/// Greedy spatial merge: HiCCUPS reports one loop per contiguous significant
/// region, not one per pixel. Sorted by p-value, keep the best and suppress
/// anything within `radius` bins of it.
pub fn merge_peaks(pts: &[(usize, usize, f64)], radius: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|a, b| pts[*a].2.partial_cmp(&pts[*b].2).unwrap());
    let mut taken: Vec<(usize, usize)> = Vec::new();
    let mut keep = Vec::new();
    for i in order {
        let (x, y, _) = pts[i];
        if taken.iter().any(|(tx, ty)| {
            x.abs_diff(*tx) <= radius && y.abs_diff(*ty) <= radius
        }) { continue; }
        taken.push((x, y));
        keep.push(i);
    }
    keep
}
