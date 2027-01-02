//! Aggregate peak analysis (APA) and the bullseye transform.
//!
//! The bullseye is a direct port of the lab's `bullseye.py`
//! rather than a reinvention. Its behaviour is
//! specific and worth stating, because an "obvious" implementation gets it
//! wrong:
//!
//!   * rings are MANHATTAN distance, and the ring count is
//!     `rings = floor(sqrt((matsize/2)^2 / 2))`, `maxrings = ceil(rings*sqrt2)`
//!     — NOT `flank + 1`.
//!   * within a ring the pixels are sorted by angle and then remapped to
//!     UNIFORM idealized angles, so a ring's pixels are spread evenly around
//!     the circle regardless of where they actually sat.
//!   * the output is nearest-neighbour RESAMPLED onto `(matsize-1)*100` angular
//!     slices. Nothing is averaged, so rings never have empty sectors.

/// A square aggregate window, `size x size`, row-major, `size = 2*flank+1`.
#[derive(Clone, Debug)]
pub struct Apa {
    pub size: usize,
    pub flank: usize,
    pub v: Vec<f64>,
    /// how many loops contributed
    pub n: usize,
}

impl Apa {
    pub fn new(flank: usize) -> Self {
        let size = 2 * flank + 1;
        Apa { size, flank, v: vec![0.0; size * size], n: 0 }
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.size + j]
    }
    /// Per-pixel MEDIAN over the contributing tiles. `tiles` holds `n`
    /// consecutive `size*size` blocks. A mean aggregate over a small loop set
    /// can be carried by a handful of very hot windows (HICCUPS-only at 5 kb:
    /// mean centre 15.9, median 3.7); the median metaplot is not.
    pub fn from_tiles_median(flank: usize, tiles: &[f32], n: usize) -> Apa {
        let mut out = Apa::new(flank);
        let sz = out.size * out.size;
        if n == 0 {
            return out;
        }
        let mut buf = vec![0.0f32; n];
        for k in 0..sz {
            for (t, b) in buf.iter_mut().enumerate() {
                *b = tiles[t * sz + k];
            }
            buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            out.v[k] = if n % 2 == 1 {
                buf[n / 2] as f64
            } else {
                0.5 * (buf[n / 2 - 1] as f64 + buf[n / 2] as f64)
            };
        }
        out.n = n;
        out
    }
    /// Per-pixel GEOMETRIC mean, from streamed logs: `logsum[k]` is the sum of
    /// `ln(x + c)` over the `logn[k]` tiles that contributed to pixel `k`.
    ///
    /// Zeros are the whole difficulty -- on a sparse map most window pixels are
    /// empty and `ln(0)` is undefined. Two handlings, both explicit:
    ///   * `c > 0`  every pixel contributes `ln(x + c)` and the result is
    ///     `exp(mean) - c`. Zeros are kept and pull the aggregate down, which is
    ///     what you want when a zero means "no contact here", not "not measured".
    ///     The result is shrunk toward 0 by roughly `c`, so it is comparable
    ///     BETWEEN sets at the same `c` but not against an arithmetic mean.
    ///   * `c == 0` zeros are dropped and the geometric mean is taken over the
    ///     positive pixels only. Unbiased for the pixels it sees, but on a
    ///     sparse map it reports the typical NON-EMPTY pixel, which runs well
    ///     above the typical pixel -- the caller must report the zero fraction.
    pub fn from_logs(flank: usize, logsum: &[f64], logn: &[usize], c: f64, n: usize) -> Apa {
        let mut out = Apa::new(flank);
        for k in 0..out.v.len() {
            out.v[k] = if logn[k] == 0 {
                0.0
            } else {
                let g = (logsum[k] / logn[k] as f64).exp();
                if c > 0.0 { g - c } else { g }
            };
        }
        out.n = n;
        out
    }
    /// mean over contributing loops
    pub fn normalized(&self) -> Apa {
        let mut out = self.clone();
        if self.n > 0 {
            for x in out.v.iter_mut() {
                *x /= self.n as f64;
            }
        }
        out
    }
}

/// `rings`, `maxrings`, `slices` for a given window size, per bullseye.py.
pub fn geometry(matsize: usize) -> (usize, usize, usize) {
    let half = (matsize / 2) as f64;
    let rings = (((half * half) / 2.0).sqrt()).floor() as usize;
    let maxrings = ((rings * rings + rings * rings) as f64).sqrt().ceil() as usize;
    let slices = (matsize - 1) * 100;
    (rings, maxrings, slices)
}

/// `takeClosest`: index of the nearest value in a sorted list.
/// QUIRK: returns the LAST index when the target is past the end, so the
/// angular axis wraps.
fn take_closest(sorted: &[f64], x: f64) -> usize {
    let pos = sorted.partition_point(|&v| v < x);
    if pos == 0 {
        return 0;
    }
    if pos == sorted.len() {
        return sorted.len() - 1; // python's -1
    }
    let (before, after) = (sorted[pos - 1], sorted[pos]);
    if after - x < x - before { pos } else { pos - 1 }
}

fn zscore(v: &[f64]) -> Vec<f64> {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt();
    if sd > 0.0 {
        v.iter().map(|x| (x - mean) / sd).collect()
    } else {
        vec![0.0; v.len()]
    }
}

/// Per-ring pixel values and angles, grouped by Manhattan distance.
fn rings_of(m: &Apa) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let ms = m.size;
    let c = ((ms - 1) / 2) as f64;
    let mut scores: Vec<Vec<f64>> = vec![Vec::new(); ms];
    let mut angles: Vec<Vec<f64>> = vec![Vec::new(); ms];
    for b in 0..ms {
        for cc in 0..ms {
            let d = ((cc as f64 - c).abs() + (b as f64 - c).abs()) as usize;
            if d < ms {
                scores[d].push(m.at(b, cc));
                angles[d].push((cc as f64 - c).atan2(b as f64 - c));
            }
        }
    }
    (scores, angles)
}

pub struct Bullseye {
    /// `slices x (maxrings+1)`, row-major over slices
    pub c: Vec<f64>,
    pub slices: usize,
    pub maxrings: usize,
    pub rings: usize,
    /// the ADA score, only meaningful with `znorm`
    pub ada: f64,
}

/// Port of bullseye.py's transform.
pub fn bullseye(m: &Apa, znorm: bool) -> Bullseye {
    let (rings, maxrings, slices) = geometry(m.size);
    let (scores_by_ring, angles_by_ring) = rings_of(m);
    let mut c = vec![0.0f64; slices * (maxrings + 1)];
    let (mut d1, mut d2) = (0usize, 0usize);

    for ring in 0..maxrings {
        let arctans = &angles_by_ring[ring];
        if arctans.is_empty() {
            continue;
        }
        let k = (slices as f64 / 2.0) / std::f64::consts::PI;
        let mut thetas: Vec<f64> = arctans.iter().map(|x| (x + std::f64::consts::PI) * k).collect();
        let mut sc: Vec<f64> = if znorm {
            if ring > 0 { zscore(&scores_by_ring[ring]) } else { vec![0.0] }
        } else {
            scores_by_ring[ring].clone()
        };
        // wrap-around: the first score is repeated at theta 0
        if thetas.len() != sc.len() {
            thetas.truncate(sc.len());
        }
        thetas.push(0.0);
        sc.push(sc[0]);

        let mut idx: Vec<usize> = (0..thetas.len()).collect();
        idx.sort_by(|&a, &b| thetas[a].partial_cmp(&thetas[b]).unwrap_or(std::cmp::Ordering::Equal));
        let sorted_scores: Vec<f64> = idx.iter().map(|&i| sc[i]).collect();
        let mut sorted_thetas: Vec<f64> = idx.iter().map(|&i| thetas[i]).collect();

        // ADA: how many of the second angular quarter clear 1, over all pixels
        if sorted_scores.len() > 1 {
            let q = ((sorted_scores.len() - 1) as f64 / 4.0) as usize;
            d1 += sorted_scores.len();
            for &v in sorted_scores.iter().take(q + q).skip(q + 1) {
                if v >= 1.0 {
                    d2 += 1;
                }
            }
        }
        // uniform remap: idealized, evenly spaced angles
        if ring > 0 {
            let per = slices as f64 / (sorted_scores.len() - 1) as f64;
            for (t, slot) in sorted_thetas.iter_mut().enumerate() {
                *slot = per * t as f64;
            }
        }
        for i in 0..slices {
            let j = take_closest(&sorted_thetas, i as f64);
            c[i * (maxrings + 1) + ring] = sorted_scores[j];
        }
    }
    let ada = if d1 > 0 { d2 as f64 / d1 as f64 * 100.0 } else { 0.0 };
    Bullseye { c, slices, maxrings, rings, ada }
}

impl Bullseye {
    /// mean over one ring's resampled slices
    pub fn ring_mean(&self, ring: usize) -> f64 {
        if ring > self.maxrings {
            return f64::NAN;
        }
        let mut s = 0.0;
        for i in 0..self.slices {
            s += self.c[i * (self.maxrings + 1) + ring];
        }
        s / self.slices as f64
    }
}

/// Crop to the square bullseye.py plots as `_normal.png`: the centre +- `rings`,
/// where `rings` is the inscribed-square radius from `geometry`. For a 21x21
/// window that is 15x15.
pub fn square_crop(m: &Apa) -> Apa {
    let (rings, _, _) = geometry(m.size);
    let c = m.flank;
    let r = rings.min(c);
    let mut out = Apa::new(r);
    for i in 0..out.size {
        for j in 0..out.size {
            out.v[i * out.size + j] = m.at(c - r + i, c - r + j);
        }
    }
    out.n = m.n;
    out
}

/// Median of a square's four borders — the background convention the square
/// style uses in place of the outer Manhattan ring.
pub fn border_median(m: &Apa) -> f64 {
    let mut e = Vec::new();
    for k in 0..m.size {
        e.push(m.at(0, k));
        e.push(m.at(m.size - 1, k));
        e.push(m.at(k, 0));
        e.push(m.at(k, m.size - 1));
    }
    e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = e.len();
    if n == 0 { f64::NAN } else if n % 2 == 1 { e[n / 2] } else { 0.5 * (e[n / 2 - 1] + e[n / 2]) }
}

/// Centre-versus-border scores on the square-cropped window.
pub fn square_scores(m: &Apa) -> Scores {
    let q = square_crop(m);
    let c = q.flank;
    let centre = q.at(c, c);
    let mut s3 = 0.0;
    for i in c - 1..=c + 1 {
        for j in c - 1..=c + 1 {
            s3 += q.at(i, j);
        }
    }
    let centre3 = s3 / 9.0;
    let bg = border_median(&q);
    let r = |x: f64| if bg > 0.0 { x / bg } else { f64::NAN };
    Scores { n: m.n, centre, centre3, outer_ring: bg, apa: r(centre), apa3: r(centre3) }
}

#[derive(Debug, Clone)]
pub struct Scores {
    pub n: usize,
    /// central pixel (bullseye ring 0)
    pub centre: f64,
    /// mean of the central 3x3 of the APA window
    pub centre3: f64,
    /// mean over the OUTER bullseye ring
    pub outer_ring: f64,
    /// APA: centre over outer ring
    pub apa: f64,
    /// APA using the 3x3 centre
    pub apa3: f64,
}

/// Centre-versus-outer-ring APA, on bullseye rings.
///
/// Computed on the raw rings. Per-ring z-scoring is a rarely used option for
/// DOMAIN analysis (see `ada_score`) and must not be applied here — it would
/// centre every ring on zero and destroy the enrichment the APA measures.
pub fn scores(m: &Apa) -> Scores {
    let b = bullseye(m, false);
    let centre = b.ring_mean(0);
    let outer_ring = b.ring_mean(b.maxrings.saturating_sub(1));
    let c = m.flank;
    let mut s3 = 0.0;
    for i in c - 1..=c + 1 {
        for j in c - 1..=c + 1 {
            s3 += m.at(i, j);
        }
    }
    let centre3 = s3 / 9.0;
    let r = |x: f64| if outer_ring > 0.0 { x / outer_ring } else { f64::NAN };
    Scores {
        n: m.n,
        centre,
        centre3,
        outer_ring,
        apa: r(centre),
        apa3: r(centre3),
    }
}

/// ADA score — a DOMAIN measure, not a loop one.
///
/// Requires per-ring z-scoring, and counts how much of the second angular
/// quarter clears 1. Reported only when explicitly asked for.
pub fn ada_score(m: &Apa) -> f64 {
    bullseye(m, true).ada
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(flank: usize, bg: f64, top: f64) -> Apa {
        let mut m = Apa::new(flank);
        for x in m.v.iter_mut() {
            *x = bg;
        }
        let s = m.size;
        m.v[flank * s + flank] = top;
        m.n = 1;
        m
    }

    #[test]
    fn geometry_matches_bullseye_py() {
        // matsize 21: rings = floor(sqrt(10^2/2)) = 7, maxrings = ceil(sqrt(98)) = 10
        assert_eq!(geometry(21), (7, 10, 2000));
        // matsize 11: rings = floor(sqrt(25/2)) = 3, maxrings = ceil(sqrt(18)) = 5
        assert_eq!(geometry(11), (3, 5, 1000));
        // and it is NOT flank+1
        let (_, mr, _) = geometry(21);
        assert_ne!(mr, 11);
    }

    #[test]
    fn ring_zero_is_the_centre_pixel_everywhere() {
        let m = peak(5, 1.0, 9.0);
        let b = bullseye(&m, false);
        for i in 0..b.slices {
            assert!((b.c[i * (b.maxrings + 1)] - 9.0).abs() < 1e-9);
        }
        assert!((b.ring_mean(0) - 9.0).abs() < 1e-9);
    }

    #[test]
    fn resampling_leaves_no_gaps() {
        // nearest-neighbour resampling means every slice is filled, even in
        // rings holding fewer pixels than there are slices
        let m = peak(5, 2.0, 20.0);
        let b = bullseye(&m, false);
        assert!(b.c.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn centre_over_outer_ring_is_the_enrichment() {
        let m = peak(10, 2.0, 20.0);
        let s = scores(&m);
        assert!((s.centre - 20.0).abs() < 1e-9);
        assert!((s.outer_ring - 2.0).abs() < 1e-9);
        assert!((s.apa - 10.0).abs() < 1e-9);
        assert!((s.centre3 - (20.0 + 8.0 * 2.0) / 9.0).abs() < 1e-9);
    }

    #[test]
    fn apa_is_measured_before_any_z_scoring() {
        // z-scoring centres each ring on zero, so an APA taken after it would
        // collapse toward a meaningless ratio. Guard that they differ.
        let m = peak(10, 2.0, 20.0);
        let raw = bullseye(&m, false).ring_mean(0);
        let zed = bullseye(&m, true).ring_mean(0);
        assert!((raw - 20.0).abs() < 1e-9, "raw ring 0 keeps the peak value");
        assert!((zed - 0.0).abs() < 1e-9, "z-scored ring 0 is defined as zero");
        assert!((scores(&m).apa - 10.0).abs() < 1e-9, "APA uses the raw rings");
    }

    #[test]
    fn flat_window_scores_one() {
        let s = scores(&peak(10, 3.0, 3.0));
        assert!((s.apa - 1.0).abs() < 1e-9);
    }

    #[test]
    fn square_crop_uses_the_inscribed_radius() {
        // 21x21 -> rings = 7 -> a 15x15 crop, as bullseye.py's `_normal` plot
        let m = peak(10, 1.0, 9.0);
        let q = square_crop(&m);
        assert_eq!(q.size, 15);
        assert!((q.at(7, 7) - 9.0).abs() < 1e-9, "peak stays centred");
    }

    #[test]
    fn square_scores_use_the_border_not_the_outer_ring() {
        let mut m = peak(10, 2.0, 20.0);
        // make the far corners extreme: the outer MANHATTAN ring would notice,
        // the square border of the crop should not
        let s = m.size;
        m.v[0] = 100.0;
        m.v[s * s - 1] = 100.0;
        let sq = square_scores(&m);
        assert!((sq.outer_ring - 2.0).abs() < 1e-9, "border median ignores the corners");
        assert!((sq.apa - 10.0).abs() < 1e-9);
    }

    #[test]
    fn take_closest_wraps_past_the_end() {
        let v = vec![0.0, 10.0, 20.0];
        assert_eq!(take_closest(&v, -5.0), 0);
        assert_eq!(take_closest(&v, 9.0), 1);
        assert_eq!(take_closest(&v, 99.0), 2); // python's -1
    }
}

#[cfg(test)]
mod agg_tests {
    use super::*;

    /// flank 0 -> a 1x1 window, so each "tile" is a single pixel and the
    /// aggregators are exercised directly on known numbers.
    fn tiles(v: &[f32]) -> Vec<f32> {
        v.to_vec()
    }

    #[test]
    fn median_is_the_middle_value_and_averages_the_middle_pair() {
        let a = Apa::from_tiles_median(0, &tiles(&[1.0, 10.0, 2.0]), 3);
        assert!((a.v[0] - 2.0).abs() < 1e-12, "odd count takes the middle: {}", a.v[0]);
        let b = Apa::from_tiles_median(0, &tiles(&[1.0, 2.0, 3.0, 10.0]), 4);
        assert!((b.v[0] - 2.5).abs() < 1e-12, "even count averages the pair: {}", b.v[0]);
    }

    /// The median must ignore the hot outlier that carries the mean -- this is
    /// the whole reason `--agg median` exists.
    #[test]
    fn median_ignores_an_outlier_that_dominates_the_mean() {
        let v = [2.0f32, 2.0, 2.0, 2.0, 1000.0];
        let med = Apa::from_tiles_median(0, &tiles(&v), 5).v[0];
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / 5.0;
        assert!((med - 2.0).abs() < 1e-12);
        assert!(mean > 100.0, "the mean is carried by the outlier: {mean}");
    }

    #[test]
    fn geomean_with_zeros_dropped_is_the_plain_geometric_mean() {
        // ln 1 and ln 4 contribute; the zero is skipped -> sqrt(1*4) = 2
        let (mut ls, mut ln_) = (vec![0.0], vec![0usize]);
        for x in [1.0f64, 4.0, 0.0] {
            if x > 0.0 {
                ls[0] += x.ln();
                ln_[0] += 1;
            }
        }
        let a = Apa::from_logs(0, &ls, &ln_, 0.0, 3);
        assert!((a.v[0] - 2.0).abs() < 1e-12, "got {}", a.v[0]);
    }

    #[test]
    fn geomean_with_a_pseudocount_keeps_zeros_and_pulls_the_value_down() {
        // exp(mean(ln2, ln5, ln1)) - 1 = (2*5*1)^(1/3) - 1
        let c = 1.0;
        let (mut ls, mut ln_) = (vec![0.0], vec![0usize]);
        for x in [1.0f64, 4.0, 0.0] {
            ls[0] += (x + c).ln();
            ln_[0] += 1;
        }
        let a = Apa::from_logs(0, &ls, &ln_, c, 3);
        let want = 10.0f64.powf(1.0 / 3.0) - 1.0;
        assert!((a.v[0] - want).abs() < 1e-12, "got {} want {want}", a.v[0]);
        assert!(a.v[0] < 2.0, "keeping the zero must pull below the drop-zeros value");
    }

    #[test]
    fn geomean_pixel_with_no_contributions_is_zero_not_nan() {
        let a = Apa::from_logs(0, &[0.0], &[0], 0.0, 0);
        assert_eq!(a.v[0], 0.0);
        assert!(a.v[0].is_finite());
    }
}
