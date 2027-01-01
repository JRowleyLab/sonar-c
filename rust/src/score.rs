//! Scoring for candidate loops, following SIP's peak-analysis score.
//!
//! SIP's local background is FOUR 5x5 BLOCKS at (x+-10, y+-10) — corners, not a
//! ring. That is the substantive difference from HiCCUPS's donut and the reason
//! the two callers disagree about what "local" means.
//!
//!   apscore   = centre / cornerAvg
//!   regional  = mean(5x5 at centre) / cornerAvg
//!
//! The empirical FDR reuses the same statistic at control offsets (+-10, +-25,
//! +-40) pooled over every candidate; the cutoff is the (1 - fdr) quantile of
//! that null, which is what SIP does (sort ascending, take the top `fdr`
//! fraction, keep its smallest member).

use crate::image::Img;

#[derive(Debug, Clone)]
pub struct Scores {
    pub apscore: f32,
    pub regional: f32,
    /// Poisson tail P(X >= centre) with the corner background as the rate.
    /// NOTE: SIP has a term in this position we could not read reliably, so this
    /// is our formulation, not a reproduction of theirs.
    pub poisson: f32,
    pub corner: f32,
    /// apscore recomputed at the +-10 / +-25 / +-40 control offsets
    pub controls: [f32; 3],
    /// regional score at those same control offsets
    pub controls_reg: [f32; 3],
}

/// Mean of a 5x5 block centred on (x, y); None if it leaves the image.
fn block5(img: &Img, x: isize, y: isize) -> Option<f32> {
    if x < 2 || y < 2 || x + 2 >= img.w as isize || y + 2 >= img.h as isize {
        return None;
    }
    let mut s = 0.0f64;
    for dy in -2..=2 {
        for dx in -2..=2 {
            s += img.at((x + dx) as usize, (y + dy) as usize) as f64;
        }
    }
    Some((s / 25.0) as f32)
}

/// Mean of the four 5x5 corner blocks at (x +- off, y +- off).
/// SIP substitutes 0.1 for a zero background so the ratio stays finite.
fn corner_avg(img: &Img, x: isize, y: isize, off: isize) -> Option<f32> {
    let mut s = 0.0f64;
    for (sx, sy) in [(-off, -off), (-off, off), (off, -off), (off, off)] {
        s += block5(img, x + sx, y + sy)? as f64;
    }
    let c = (s / 4.0) as f32;
    Some(if c <= 0.0 { 0.1 } else { c })
}

/// Poisson tail P(X >= k) for rate lambda, computed by forward recursion so the
/// factorial never overflows.
fn poisson_upper_tail(k: f64, lambda: f64) -> f32 {
    if lambda <= 0.0 { return 0.0; }
    let kk = k.floor().max(0.0) as u32;
    if lambda >= 700.0 {
        // exp(-lambda) is zero past ~745; carry the term in log space
        let ln_l = lambda.ln();
        let mut lt = -lambda;
        let mut cdf = lt.exp();
        for i in 1..=kk {
            lt += ln_l - (i as f64).ln();
            cdf += lt.exp();
        }
        return (1.0 - cdf).clamp(0.0, 1.0) as f32;
    }
    let mut term = (-lambda).exp();
    let mut cdf = term;
    for i in 1..=kk {
        term *= lambda / i as f64;
        cdf += term;
        if !cdf.is_finite() { return 0.0; }
    }
    (1.0 - cdf).clamp(0.0, 1.0) as f32
}

/// Score one candidate. Returns None when it sits too close to the tile edge for
/// the widest control offset to fit — the caller guarantees this via its margin.
pub fn score(img: &Img, x: usize, y: usize) -> Option<Scores> {
    let (xi, yi) = (x as isize, y as isize);
    let corner = corner_avg(img, xi, yi, 10)?;
    let centre = img.at(x, y);
    let regional = block5(img, xi, yi)? / corner;
    let mut controls = [0f32; 3];
    let mut controls_reg = [0f32; 3];
    for (i, off) in [10isize, 25, 40].iter().enumerate() {
        // SIP tries +off first and falls back to -off when that leaves the image
        let c = corner_avg(img, xi + off, yi + off, 10)
            .and_then(|cc| {
                let cv = if xi + off < img.w as isize && yi + off < img.h as isize {
                    img.at((xi + off) as usize, (yi + off) as usize)
                } else { return None };
                Some(cv / cc)
            })
            .or_else(|| {
                let cc = corner_avg(img, xi - off, yi - off, 10)?;
                if xi - off < 0 || yi - off < 0 { return None; }
                Some(img.at((xi - off) as usize, (yi - off) as usize) / cc)
            })
            .unwrap_or(f32::NAN);
        controls[i] = c;
        controls_reg[i] = [(xi + off, yi + off), (xi - off, yi - off)]
            .iter()
            .find_map(|(cx, cy)| {
                let cc = corner_avg(img, *cx, *cy, 10)?;
                Some(block5(img, *cx, *cy)? / cc)
            })
            .unwrap_or(f32::NAN);
    }
    Some(Scores {
        apscore: centre / corner,
        regional,
        poisson: poisson_upper_tail(centre as f64, corner as f64),
        corner,
        controls,
        controls_reg,
    })
}

/// The (1 - fdr) quantile of the pooled control scores, as SIP does it.
pub fn fdr_cutoff(controls: &[f32], fdr: f64) -> f32 {
    let mut v: Vec<f32> = controls.iter().copied().filter(|x| x.is_finite() && *x > 0.0).collect();
    if v.is_empty() { return f32::INFINITY; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n_top = ((v.len() as f64) * fdr).max(1.0) as usize;
    v[v.len() - n_top]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, v: f32) -> Img {
        let mut i = Img::new(w, w);
        for p in i.v.iter_mut() { *p = v; }
        i
    }

    #[test]
    fn apscore_is_one_on_a_flat_field() {
        let im = flat(120, 2.0);
        let s = score(&im, 60, 60).unwrap();
        assert!((s.apscore - 1.0).abs() < 1e-5);
        assert!((s.regional - 1.0).abs() < 1e-5);
    }

    #[test]
    fn apscore_tracks_a_focal_peak_over_the_corner_background() {
        let mut im = flat(120, 1.0);
        im.set(60, 60, 7.0);
        let s = score(&im, 60, 60).unwrap();
        assert!((s.apscore - 7.0).abs() < 1e-4, "centre/corner should be 7, got {}", s.apscore);
        // one hot pixel lifts the 5x5 mean by 6/25
        assert!((s.regional - (1.0 + 6.0 / 25.0)).abs() < 1e-4);
    }

    #[test]
    fn corner_background_is_corners_not_a_ring() {
        // A ring of signal around the peak must NOT change the corner background,
        // which is what distinguishes this from a donut.
        let mut a = flat(120, 1.0);
        a.set(60, 60, 5.0);
        let mut b = a.clone();
        for d in -3isize..=3 {
            b.set((60 + d) as usize, 57, 9.0);
            b.set((60 + d) as usize, 63, 9.0);
        }
        assert!((score(&a, 60, 60).unwrap().corner - score(&b, 60, 60).unwrap().corner).abs() < 1e-6);
    }

    #[test]
    fn fdr_cutoff_is_the_upper_quantile_of_the_null() {
        let v: Vec<f32> = (1..=1000).map(|i| i as f32 / 100.0).collect();
        let c = fdr_cutoff(&v, 0.01);          // top 1% -> ~9.91
        assert!(c > 9.8 && c <= 10.0, "got {c}");
        let c5 = fdr_cutoff(&v, 0.05);
        assert!(c5 < c, "a looser fdr must give a lower cutoff");
    }

    #[test]
    fn poisson_tail_is_monotone_and_bounded() {
        assert!(poisson_upper_tail(20.0, 2.0) < poisson_upper_tail(5.0, 2.0));
        assert!(poisson_upper_tail(1.0, 50.0) > 0.99);
        assert!((0.0..=1.0).contains(&poisson_upper_tail(10.0, 3.0)));
        assert_eq!(poisson_upper_tail(5.0, 0.0), 0.0);
        // lambda past the exp() underflow point
        assert!(poisson_upper_tail(2000.0, 1000.0) < 1e-6);
        assert!(poisson_upper_tail(500.0, 1000.0) > 0.999);
    }

    #[test]
    fn edge_candidates_are_rejected_not_clamped() {
        let im = flat(60, 1.0);
        assert!(score(&im, 5, 30).is_none(), "too close to the edge for the corners");
    }
}
