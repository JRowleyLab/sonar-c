//! The SONAR noise metric (formerly JUKEBOX).
//!
//! For every genomic bin *i* a symmetric window of half-width `W` bins is taken
//! from the contact matrix, divided by the chromosome-wide distance-decay
//! expectation, and reduced to
//!
//! ```text
//!     N_i = 1 / |lag-1 autocovariance of (O + 1) / (E + 1)|
//! ```
//!
//! Two details decide whether this agrees with the Python implementation, and both
//! were bugs there before being fixed:
//!
//! * the expectation must be divided out — the autocovariance of raw counts is
//!   dominated by the distance-decay envelope and by the row's own depth;
//! * the expectation is a property of the whole chromosome, not of whatever slice
//!   is in memory, or the result depends on the chunking.
//!
//! `acovf` is the biased, mean-removed estimator statsmodels uses by default
//! (`adjusted=false`, `demean=true`), i.e. the sum of lagged products divided by
//! `n`, not `n - 1`.

use crate::hic::Contact;

/// Window half-width in bp, by resolution. Mirrors `_default_bindist_bp`.
pub fn default_window_bp(resolution: i32) -> i64 {
    if resolution >= 100_000 {
        10_000_000
    } else if resolution >= 50_000 {
        6_000_000
    } else if resolution >= 25_000 {
        4_000_000
    } else {
        1_000_000
    }
}

/// Band stored row-wise: `cols[offsets[i]..offsets[i+1]]` are the partners of bin i.
pub struct Band {
    pub n_bins: usize,
    offsets: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f32>,
}

impl Band {
    /// Build the symmetric band. Duplicate (i, j) pairs are summed, matching
    /// `coo_matrix(...).sum_duplicates()` on the Python side.
    pub fn build(contacts: &[Contact], n_bins: usize) -> Band {
        let mut degree = vec![0usize; n_bins + 1];
        for c in contacts {
            let (a, b) = (c.bin1 as usize, c.bin2 as usize);
            if a >= n_bins || b >= n_bins {
                continue;
            }
            degree[a] += 1;
            if a != b {
                degree[b] += 1;
            }
        }
        let mut offsets = vec![0usize; n_bins + 1];
        let mut acc = 0usize;
        for i in 0..n_bins {
            offsets[i] = acc;
            acc += degree[i];
        }
        offsets[n_bins] = acc;

        let mut cursor = offsets.clone();
        let mut cols = vec![0u32; acc];
        let mut vals = vec![0f32; acc];
        for c in contacts {
            let (a, b) = (c.bin1 as usize, c.bin2 as usize);
            if a >= n_bins || b >= n_bins {
                continue;
            }
            cols[cursor[a]] = b as u32;
            vals[cursor[a]] = c.count;
            cursor[a] += 1;
            if a != b {
                cols[cursor[b]] = a as u32;
                vals[cursor[b]] = c.count;
                cursor[b] += 1;
            }
        }
        // Sum duplicate (i, j) records, as `coo_matrix(...).sum_duplicates()` does.
        // They were stored side by side, so the window took whichever came last
        // and the expectation counted the pair twice. Rows are rebuilt sorted by
        // column with duplicates merged; a file with none is unchanged.
        let mut m_off = vec![0usize; n_bins + 1];
        let mut m_cols: Vec<u32> = Vec::with_capacity(acc);
        let mut m_vals: Vec<f32> = Vec::with_capacity(acc);
        let mut row: Vec<(u32, f32)> = Vec::new();
        for i in 0..n_bins {
            m_off[i] = m_cols.len();
            row.clear();
            row.extend(cols[offsets[i]..offsets[i + 1]].iter().cloned()
                .zip(vals[offsets[i]..offsets[i + 1]].iter().cloned()));
            if row.windows(2).any(|w| w[1].0 <= w[0].0) {
                row.sort_by_key(|x| x.0);
            }
            for &(c, v) in row.iter() {
                if m_cols.len() > m_off[i] && *m_cols.last().unwrap() == c {
                    *m_vals.last_mut().unwrap() += v;
                } else {
                    m_cols.push(c);
                    m_vals.push(v);
                }
            }
        }
        m_off[n_bins] = m_cols.len();
        Band { n_bins, offsets: m_off, cols: m_cols, vals: m_vals }
    }

    #[inline]
    fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let (s, e) = (self.offsets[i], self.offsets[i + 1]);
        (&self.cols[s..e], &self.vals[s..e])
    }
}

/// Chromosome-wide distance-decay curve over lags `0..=w`, plus the fallback used
/// where a lag carries no observed contact.
pub fn expected_curve(band: &Band, w: usize) -> (Vec<f64>, f64) {
    let mut sums = vec![0f64; w + 1];
    let mut counts = vec![0u64; w + 1];
    for i in 0..band.n_bins {
        let (cols, vals) = band.row(i);
        for (c, v) in cols.iter().zip(vals.iter()) {
            let lag = (*c as i64 - i as i64).unsigned_abs() as usize;
            if lag <= w {
                sums[lag] += *v as f64;
                counts[lag] += 1;
            }
        }
    }
    let mut means = vec![0f64; w + 1];
    let mut n_present = 0usize;
    let mut total = 0f64;
    for k in 0..=w {
        if counts[k] > 0 {
            means[k] = sums[k] / counts[k] as f64;
            total += means[k];
            n_present += 1;
        }
    }
    let default = if n_present > 0 { total / n_present as f64 } else { 0.0 };
    (means, default)
}

/// numpy's `allclose` against a scalar, with numpy's default tolerances.
#[inline]
fn all_close_to_first(x: &[f64]) -> bool {
    let x0 = x[0];
    let tol = 1e-8 + 1e-5 * x0.abs();
    x.iter().all(|v| (v - x0).abs() <= tol)
}

/// statsmodels `acovf(x, adjusted=False, demean=True)[1]`.
#[inline]
fn acov_lag1(x: &[f64]) -> f64 {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n as f64;
    let mut s = 0f64;
    for t in 1..n {
        s += (x[t] - mean) * (x[t - 1] - mean);
    }
    s / n as f64
}

/// Per-bin tracks: `noise`, `density`, `mad`, and the two DIRECTIONAL halves
/// `up` / `dn`.
///
/// MAD_i is the blacklist-validation statistic from the Methods: the mean of
/// |O/E - 1| across the 2W window positions, where an unobserved position
/// contributes |0 - 1| = 1. Note this one uses the raw ratio, without the
/// pseudo-count the noise metric applies.
///
/// `up_i` / `dn_i` are the same 1/|acov_1| statistic computed on the upstream
/// half `[0, w)` and the downstream half `[w, 2w)` of the window separately.
/// The symmetric metric averages the two directions, and that averaging
/// cancels most of the loop-anchor signal: an anchor is quiet specifically in
/// the direction its loop points (HANDOFF §11, ~1.7 SD vs 0.85 SD symmetric).
/// A .hic normalization vector cannot use this (one value per bin), but a
/// per-loop score can, because it knows which anchor is upstream. Matches
/// `analysis/build_updn_track.py`: `nz(s[:W])`, `nz(s[W:])`.
#[derive(Clone, Debug)]
pub struct PerBin {
    pub noise: Vec<f64>,
    pub density: Vec<f64>,
    pub mad: Vec<f64>,
    pub up: Vec<f64>,
    pub dn: Vec<f64>,
    /// fraction of window positions with zero observed count (sample-noise's `empty_ratio`)
    pub ebr: Vec<f64>,
    /// mean of the finite (obs+1)/(exp+1) scores in the window (sample-noise's row filter)
    pub mean_score: Vec<f64>,
}

/// 1/|acov_1| with the same degeneracy rules as the symmetric metric.
#[inline]
fn noise_of(scores: &[f64]) -> f64 {
    if scores.len() < 3 || all_close_to_first(scores) {
        return f64::NAN;
    }
    let ac = acov_lag1(scores);
    if ac == 0.0 { f64::NAN } else { 1.0 / ac.abs() }
}

pub fn per_bin(band: &Band, w: usize) -> PerBin {
    per_bin_with_default(band, w, None)
}

/// `per_bin` with the expected value used at EMPTY window positions overridden.
///
/// Two conventions exist upstream for that value: `noise-bedgraph` uses the mean of the
/// lag means inside the window (`None` here — what the bedgraph tracks carry), while
/// `sample-noise` uses the mean of the lag means over the WHOLE chromosome (all lags),
/// which is much smaller. The Global Noise Score reference model was calibrated on the
/// latter, so the GNS pass calls this with `Some(sample_noise_default)`.
pub fn per_bin_with_default(band: &Band, w: usize, default_override: Option<f64>) -> PerBin {
    let (expected_lookup, band_default) = expected_curve(band, w);
    let default_expected = default_override.unwrap_or(band_default);
    let window = 2 * w;
    let mut noise = vec![f64::NAN; band.n_bins];
    let mut density = vec![0f64; band.n_bins];
    let mut mad = vec![f64::NAN; band.n_bins];
    let mut up = vec![f64::NAN; band.n_bins];
    let mut dn = vec![f64::NAN; band.n_bins];
    let mut ebr = vec![1f64; band.n_bins];
    let mut mean_score = vec![0f64; band.n_bins];

    let mut observed = vec![0f64; window];
    let mut expected = vec![0f64; window];
    let mut scores = vec![0f64; window];

    for i in 0..band.n_bins {
        observed.iter_mut().for_each(|v| *v = 0.0);
        expected.iter_mut().for_each(|v| *v = default_expected);

        let (cols, vals) = band.row(i);
        for (c, v) in cols.iter().zip(vals.iter()) {
            let j = *c as i64;
            let d = j - i as i64;
            if d == 0 {
                continue; // the diagonal is excluded from the window
            }
            let lag = d.unsigned_abs() as usize;
            if lag > w {
                continue;
            }
            // Upstream partners fill positions below the centre, downstream above,
            // leaving the diagonal on the boundary between w-1 and w.
            let pos = if d < 0 { w - lag } else { w - 1 + lag };
            observed[pos] = *v as f64;
            let e = expected_lookup[lag];
            expected[pos] = if e > 0.0 { e } else { default_expected };
        }

        let mut total = 0f64;
        let mut dep = 0f64;
        let mut non_empty = 0usize;
        for t in 0..window {
            total += observed[t];
            if observed[t] != 0.0 { non_empty += 1; }
            scores[t] = (observed[t] + 1.0) / (expected[t] + 1.0);
            // MAD: raw O/E, unobserved positions contribute |0 - 1| = 1
            dep += if expected[t] > 0.0 {
                (observed[t] / expected[t] - 1.0).abs()
            } else {
                1.0
            };
        }
        density[i] = total;
        mad[i] = dep / window as f64;
        if window > 0 {
            ebr[i] = 1.0 - non_empty as f64 / window as f64;
            let fin: Vec<f64> = scores.iter().cloned().filter(|v| v.is_finite()).collect();
            mean_score[i] = if fin.is_empty() { 0.0 } else { fin.iter().sum::<f64>() / fin.len() as f64 };
        }

        // directional halves first: they do not depend on the symmetric test
        up[i] = noise_of(&scores[..w]);
        dn[i] = noise_of(&scores[w..]);

        if window < 2 || all_close_to_first(&scores) {
            noise[i] = f64::NAN;
            continue;
        }
        let ac = acov_lag1(&scores);
        noise[i] = if ac == 0.0 { f64::NAN } else { 1.0 / ac.abs() };
    }
    PerBin { noise, density, mad, up, dn, ebr, mean_score }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hic::Contact;

    fn c(a: u32, b: u32, v: f32) -> Contact {
        Contact { bin1: a, bin2: b, count: v }
    }

    #[test]
    fn directional_halves_use_the_same_statistic_as_the_symmetric_metric() {
        // The full window statistic and the half-window statistics must be the
        // same function of the same O/E scores; a symmetric window built from
        // two identical halves has up == dn, and noise_of(full) == the metric.
        let scores: Vec<f64> = (0..40).map(|t| 1.0 + 0.3 * ((t as f64) * 0.7).sin()).collect();
        let full = noise_of(&scores);
        let ac = acov_lag1(&scores);
        assert!((full - 1.0 / ac.abs()).abs() < 1e-12);
        let mut mirrored = scores[..20].to_vec();
        mirrored.extend(scores[..20].iter().cloned());
        assert!((noise_of(&mirrored[..20]) - noise_of(&mirrored[20..])).abs() < 1e-12);
        // degenerate halves are NaN, exactly like the symmetric metric
        assert!(noise_of(&[1.0, 1.0, 1.0, 1.0]).is_nan());
        assert!(noise_of(&[1.0, 2.0]).is_nan());
    }

    #[test]
    fn window_table_matches_the_methods() {
        assert_eq!(default_window_bp(100_000), 10_000_000);
        assert_eq!(default_window_bp(250_000), 10_000_000);
        assert_eq!(default_window_bp(50_000), 6_000_000);
        assert_eq!(default_window_bp(25_000), 4_000_000);
        assert_eq!(default_window_bp(10_000), 1_000_000);
        assert_eq!(default_window_bp(1_000), 1_000_000);
    }

    #[test]
    fn band_is_symmetric_and_sums_duplicates() {
        // (0,1) appears twice and must sum, matching coo.sum_duplicates()
        let band = Band::build(&[c(0, 1, 2.0), c(0, 1, 3.0), c(1, 2, 7.0)], 3);
        let mut row0: Vec<_> = {
            let (cols, vals) = band.row(0);
            cols.iter().zip(vals).map(|(a, b)| (*a, *b)).collect()
        };
        row0.sort_by_key(|x| x.0);
        // the two (0,1) records are ONE entry carrying their sum
        assert_eq!(row0, vec![(1u32, 5.0f32)]);
        // and the window sees 5, not whichever record came last
        let d = per_bin(&band, 2).density;
        assert!((d[0] - 5.0).abs() < 1e-12, "got {}", d[0]);
        // the mirror exists
        let (cols2, _) = band.row(2);
        assert!(cols2.contains(&1), "lower triangle was not mirrored");
    }

    #[test]
    fn expected_curve_is_the_mean_over_observed_contacts_at_each_lag() {
        // lag 1: values 5 and 7 -> mean 6 (mean over OBSERVED pairs, not all pairs)
        let band = Band::build(&[c(0, 1, 5.0), c(3, 4, 7.0)], 10);
        let (means, _default) = expected_curve(&band, 5);
        assert!((means[1] - 6.0).abs() < 1e-12, "got {}", means[1]);
        assert_eq!(means[2], 0.0, "lag 2 has no contacts");
    }

    #[test]
    fn acov_lag1_matches_the_biased_demeaned_estimator() {
        // statsmodels acovf(x, adjusted=False, demean=True)[1]
        let x = [1.0, 3.0, 2.0, 8.0, 5.0];
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let want: f64 = (1..x.len())
            .map(|t| (x[t] - mean) * (x[t - 1] - mean))
            .sum::<f64>()
            / n;
        assert!((acov_lag1(&x) - want).abs() < 1e-12);
    }

    #[test]
    fn constant_window_is_unmeasurable() {
        // no contacts anywhere: every O/E score is (0+1)/(default+1), a constant
        let band = Band::build(&[c(50, 51, 1.0)], 200);
        let noise = per_bin(&band, 5).noise;
        assert!(noise[150].is_nan(), "an empty window must be NaN, not a number");
    }

    #[test]
    fn noise_responds_to_disorder_not_to_depth() {
        // Same structure at two depths: the O/E ratios are unchanged, so the noise
        // must be too. The raw-count autocovariance this replaced would move by k^2.
        let mut a = Vec::new();
        let mut b = Vec::new();
        // A deterministic wobble on top of the decay: without it the O/E series is
        // exactly constant, which is correctly reported as unmeasurable.
        for i in 0u32..120 {
            for lag in 1u32..=8 {
                let wobble = 1.0 + 0.35 * (((i * 7 + lag * 13) % 11) as f32 / 11.0);
                let v = (40.0 / lag as f32) * wobble;
                a.push(c(i, i + lag, v));
                b.push(c(i, i + lag, v * 8.0));
            }
        }
        let na = per_bin(&Band::build(&a, 140), 8).noise;
        let nb = per_bin(&Band::build(&b, 140), 8).noise;
        let (x, y) = (na[60], nb[60]);
        assert!(x.is_finite() && y.is_finite());
        let ratio = y / x;
        assert!(
            ratio > 0.25 && ratio < 4.0,
            "noise moved {ratio:.4} under a pure 8x depth rescale"
        );
    }

    #[test]
    fn density_is_the_window_row_sum_excluding_the_diagonal() {
        let contacts = vec![c(10, 11, 3.0), c(10, 12, 4.0), c(10, 10, 99.0), c(10, 40, 5.0)];
        let band = Band::build(&contacts, 60);
        let d = per_bin(&band, 5).density; // window half-width 5 bins
        // bin 40 is outside the window, the diagonal is excluded: 3 + 4 = 7
        assert!((d[10] - 7.0).abs() < 1e-12, "got {}", d[10]);
    }
}


// ---------------------------------------------------------------------------
// Density-conditioned noise gradient — port of jukebox_hic.noise_gradient (PR #2)
// and the PR #3 low-tail gate (filters._low_tail_gate). Column-for-column the same
// table as `jukebox-hic noise-gradient` writes to gradient.tsv, plus a `gated`
// flag; the z columns are UNGATED exactly as upstream's are (the gate is a
// selection applied by consumers — the blacklist rule, the normalization vector).
// ---------------------------------------------------------------------------

/// numpy-style linear-interpolation percentile of a sorted slice.
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() { return f64::NAN; }
    let pos = q / 100.0 * (sorted.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi { sorted[lo] } else { sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64) }
}

fn median_of(v: &mut Vec<f64>) -> f64 {
    if v.is_empty() { return f64::NAN; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Per-bin noise gradient for one chromosome on the full bin grid.
#[derive(Debug, Clone)]
pub struct Gradient {
    /// log10(noise) − running-median trend at the bin's density (NaN where unmeasurable)
    pub residual: Vec<f64>,
    /// robust z of `residual` (median / 1.4826·MAD, IQR and SD fallbacks); ungated
    pub z_self: Vec<f64>,
    pub z_minus1: Vec<f64>,
    pub z_plus1: Vec<f64>,
    /// max / mean over the finite members of {z_minus1, z_self, z_plus1}
    pub z_max: Vec<f64>,
    pub z_mean: Vec<f64>,
    /// how many of the three neighbourhood values were finite (0–3)
    pub n_finite: Vec<u8>,
    /// 1 where density or noise was not finite
    pub unmappable: Vec<u8>,
    /// PR #3 low-tail gate: z_self <= -gate_k AND (abuts an unmappable bin OR density below the
    /// `gate_pct` quantile of the chromosome). These are degenerate near-empty rows, not smooth ones.
    pub gated: Vec<bool>,
}

impl Gradient {
    pub fn summary(&self, which: &str) -> &Vec<f64> {
        match which { "mean" => &self.z_mean, "self" => &self.z_self, _ => &self.z_max }
    }
    /// z_self with the gated bins set to NaN — what the `gradient` normalization scheme consumes.
    pub fn z_for_weights(&self) -> Vec<f64> {
        self.z_self.iter().zip(&self.gated).map(|(&z, &g)| if g { f64::NAN } else { z }).collect()
    }
}

/// Build the gradient table. `fit_window` 0 = auto (~2% of usable bins, clamped to [51, 2001], odd);
/// `gate_k` <= 0 disables the gate; `gate_pct` in [0, 1] adds the optional density floor (0 = off,
/// upstream default). Fewer than 4 usable bins → every column NaN/0.
pub fn gradient_table(density: &[f64], noise: &[f64], fit_window: usize, gate_k: f64, gate_pct: f64) -> Gradient {
    let n = density.len().min(noise.len());
    let nan = || vec![f64::NAN; n];
    let mut g = Gradient { residual: nan(), z_self: nan(), z_minus1: nan(), z_plus1: nan(), z_max: nan(), z_mean: nan(),
                           n_finite: vec![0; n], unmappable: vec![0; n], gated: vec![false; n] };
    let finite: Vec<bool> = (0..n).map(|i| density[i].is_finite() && noise[i].is_finite()).collect();
    for i in 0..n { g.unmappable[i] = (!finite[i]) as u8; }
    let idx: Vec<usize> = (0..n).filter(|&i| finite[i]).collect();
    if idx.len() >= 4 {
        let x: Vec<f64> = idx.iter().map(|&i| density[i].max(1e-12).log10()).collect();
        let y: Vec<f64> = idx.iter().map(|&i| noise[i].max(1e-12).log10()).collect();
        let m = idx.len();
        let mut window = if fit_window > 0 { fit_window } else { (m / 50).clamp(51, 2001) };
        window = std::cmp::max(3, window | 1);
        let half = window / 2;
        // stable order by density (ties by bin index) — matches np.argsort(kind="stable")
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap().then(a.cmp(&b)));
        let ys: Vec<f64> = order.iter().map(|&k| y[k]).collect();
        let mut buf: Vec<f64> = Vec::with_capacity(window);
        let mut resid = vec![0.0; m];
        for (rank, &k) in order.iter().enumerate() {
            let lo = rank.saturating_sub(half);
            let hi = std::cmp::min(m, rank + half + 1);
            buf.clear(); buf.extend_from_slice(&ys[lo..hi]);
            resid[k] = y[k] - median_of(&mut buf);
        }
        // robust centre / scale with the upstream fallbacks (MAD → IQR → SD; "negligible" = 1e-9)
        let centre = median_of(&mut resid.clone());
        let negligible = 1e-9;
        let mut sigma = 1.4826 * median_of(&mut resid.iter().map(|r| (r - centre).abs()).collect());
        if sigma <= negligible {
            let mut srt = resid.clone(); srt.sort_by(|a, b| a.partial_cmp(b).unwrap());
            sigma = (percentile_sorted(&srt, 75.0) - percentile_sorted(&srt, 25.0)) / 1.349;
        }
        if sigma <= negligible {
            let mean = resid.iter().sum::<f64>() / m as f64;
            sigma = (resid.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / m as f64).sqrt();
            if sigma <= negligible { sigma = 0.0; }
        }
        for (k, &i) in idx.iter().enumerate() {
            g.residual[i] = resid[k];
            g.z_self[i] = if sigma <= 0.0 { if resid[k] > centre { f64::INFINITY } else { 0.0 } } else { (resid[k] - centre) / sigma };
        }
        // gate: adjacency to an unmappable bin (by bin index), optional density floor
        if gate_k > 0.0 {
            let floor = if gate_pct > 0.0 {
                let mut d: Vec<f64> = idx.iter().map(|&i| density[i]).collect();
                d.sort_by(|a, b| a.partial_cmp(b).unwrap());
                Some(percentile_sorted(&d, 100.0 * gate_pct.min(1.0)))
            } else { None };
            for &i in &idx {
                if g.z_self[i] <= -gate_k {
                    let adj = (i > 0 && !finite[i - 1]) || (i + 1 < n && !finite[i + 1]);
                    let low = floor.map_or(false, |f| density[i] <= f);
                    g.gated[i] = adj || low;
                }
            }
        }
    }
    // neighbours by bin index; NaN neighbours are skipped, not poisoning
    for i in 0..n {
        if i > 0 { g.z_minus1[i] = g.z_self[i - 1]; }
        if i + 1 < n { g.z_plus1[i] = g.z_self[i + 1]; }
        let vals = [g.z_minus1[i], g.z_self[i], g.z_plus1[i]];
        let fin: Vec<f64> = vals.iter().cloned().filter(|v| v.is_finite()).collect();
        g.n_finite[i] = fin.len() as u8;
        if !fin.is_empty() {
            g.z_max[i] = fin.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            g.z_mean[i] = fin.iter().sum::<f64>() / fin.len() as f64;
        }
    }
    g
}

/// Upstream `z_self` (ungated). Kept as the simple entry point.
pub fn gradient_z(density: &[f64], noise: &[f64], fit_window: usize) -> Vec<f64> {
    gradient_table(density, noise, fit_window, 0.0, 0.0).z_self
}

/// `z_self` with the PR #3 gate applied (gated bins → NaN): the normalization-weight input.
pub fn gradient_z_gated(density: &[f64], noise: &[f64], fit_window: usize, gate_k: f64) -> Vec<f64> {
    gradient_table(density, noise, fit_window, gate_k, 0.0).z_for_weights()
}

#[cfg(test)]
mod gradient_tests {
    use super::*;
    fn xorshift(seed: &mut u64) -> f64 { *seed ^= *seed << 13; *seed ^= *seed >> 7; *seed ^= *seed << 17; (*seed % 1_000_000) as f64 / 1_000_000.0 }
    #[test]
    fn on_trend_data_is_centred_and_unit_scaled() {
        let n = 5000usize; let mut seed = 12345u64;
        let density: Vec<f64> = (0..n).map(|i| 50.0 + i as f64).collect();
        let noise: Vec<f64> = density.iter().map(|d| d.powf(-0.5) * 10f64.powf(0.3 * (xorshift(&mut seed) - 0.5))).collect();
        let z = gradient_z(&density, &noise, 0);
        let mut zs: Vec<f64> = z.iter().cloned().filter(|v| v.is_finite()).collect();
        let med = median_of(&mut zs.clone());
        let mad = 1.4826 * median_of(&mut zs.iter().map(|v| (v - med).abs()).collect());
        assert!(med.abs() < 0.05, "median z {med}"); assert!((mad - 1.0).abs() < 0.1, "robust sd {mad}"); assert_eq!(zs.len(), n);
    }
    #[test]
    fn sparse_but_typical_bins_are_not_penalised() {
        let density: Vec<f64> = (0..3000).map(|i| if i < 300 { 20.0 } else { 2000.0 }).collect();
        let noise: Vec<f64> = density.iter().map(|d| 3.0 / d.sqrt()).collect();
        let z = gradient_z(&density, &noise, 0);
        assert!(z[..300].iter().cloned().fold(f64::MIN, f64::max) < 1.0);
    }
    #[test]
    fn neighbour_columns_summary_and_unmappable_flag() {
        let n = 400usize; let mut seed = 99u64;
        let mut density = vec![1000.0; n]; let mut noise: Vec<f64> = (0..n).map(|_| 10f64.powf(0.1 * (xorshift(&mut seed) - 0.5))).collect();
        density[200] = f64::NAN; noise[200] = f64::NAN; noise[100] = 50.0;   // a gap and a spike
        let g = gradient_table(&density, &noise, 0, 4.0, 0.0);
        assert_eq!(g.unmappable[200], 1); assert!(g.z_self[200].is_nan());
        assert_eq!(g.n_finite[199], 2); assert_eq!(g.n_finite[150], 3); assert_eq!(g.n_finite[0], 2);
        assert!((g.z_plus1[99] - g.z_self[100]).abs() < 1e-12 && (g.z_minus1[101] - g.z_self[100]).abs() < 1e-12);
        assert!(g.z_max[99] >= g.z_self[100] - 1e-12 && g.z_max[101] >= g.z_self[100] - 1e-12, "a spike taints both flanks' z_max");
        assert!(g.z_mean[99] < g.z_max[99]);
    }
    #[test]
    fn gate_masks_gap_adjacent_low_tail_only() {
        let n = 3000usize; let mut seed = 7u64;
        let mut density = vec![1000.0; n]; let mut noise: Vec<f64> = (0..n).map(|_| 10f64.powf(0.1 * (xorshift(&mut seed) - 0.5))).collect();
        density[1500] = f64::NAN; noise[1500] = f64::NAN; noise[1501] = 1e-3; noise[800] = 1e-3;
        let g = gradient_table(&density, &noise, 0, 4.0, 0.0);
        assert!(g.gated[1501] && !g.gated[800] && g.z_self[800] < -4.0, "only the gap-adjacent smooth bin is gated");
        assert!(g.z_self[1501].is_finite(), "z_self itself stays ungated, as upstream");
        let w = g.z_for_weights(); assert!(w[1501].is_nan() && w[800].is_finite());
        let g2 = gradient_table(&density, &noise, 0, 4.0, 0.5);      // density floor at the median admits the isolated bin too
        density[800] = 1.0; let g3 = gradient_table(&density, &noise, 0, 4.0, 0.05);
        assert!(!g2.gated[800] || g3.gated[800]);
        let g0 = gradient_table(&density, &noise, 0, 0.0, 0.0); assert!(g0.gated.iter().all(|&b| !b));
    }
    #[test]
    fn nan_inputs_stay_nan_and_short_chroms_give_nan() {
        assert!(gradient_z(&[1.0, f64::NAN, 3.0], &[1.0, 1.0, 1.0], 0).iter().all(|v| v.is_nan()));
        let z = gradient_z(&[100.0, 200.0, f64::NAN, 300.0, 400.0], &[1.0, 1.0, 1.0, 1.0, 1.0], 0);
        assert!(z[2].is_nan() && z[0].is_finite());
    }
}


// ---------------------------------------------------------------------------
// Global Noise Score — port of jukebox_hic.reference (compute_noise_model,
// classify_quality_percentile, aggregate_genome_wide_noise_ebr) and the
// per-chromosome summary of jukebox_hic.noise_sampling.compute_sampled_noise.
// ---------------------------------------------------------------------------
pub mod gns {
    const DEGREE: usize = 3;
    const L_MIN: f64 = -4.051144;
    const L_MAX: f64 = 5.374635;
    const INTERIOR: [f64; 5] = [-0.705123, 0.259331, 1.042659, 1.782153, 2.886834];
    pub const BETA_MEAN: [f64; 11] = [-8.908941, 5.209811, 5.866539, 9.138779, 10.189710, 9.792181, 10.133563, 10.204176, 10.199352, 3.057336, -2.047100];
    pub const BETA_UPPER: [f64; 11] = [-10.700096, 6.684422, 6.519458, 10.852507, 12.107708, 11.714808, 12.167096, 12.170927, 12.210863, 3.565983, -2.338288];
    pub const BETA_LOWER: [f64; 11] = [-9.544795, 7.090679, 7.139118, 9.895400, 10.650998, 10.211015, 10.424150, 10.656722, 10.592492, 2.558768, -1.847717];
    const DEC_INTERIOR: [f64; 5] = [-0.70512324, 0.25933136, 1.04265875, 1.78215330, 2.88683441];
    const DEC_L_MIN: f64 = -4.05114379;
    const DEC_L_MAX: f64 = 5.37463540;
    const DECILES: [(u32, [f64; 11]); 9] = [
        (10, [-9.7430, 6.8718, 7.3579, 10.0377, 10.7694, 10.3195, 10.4304, 10.7010, 10.5921, 2.4502, -1.8769]),
        (20, [-9.4172, 6.9640, 7.0586, 9.7539, 10.4912, 10.0538, 10.2463, 10.4742, 10.4272, 2.5183, -1.8338]),
        (30, [-9.6105, 7.2113, 7.1612, 9.9671, 10.7384, 10.3050, 10.5358, 10.7649, 10.7080, 2.6019, -1.8435]),
        (40, [-9.4982, 6.8836, 6.8846, 9.8332, 10.6857, 10.2387, 10.5280, 10.7166, 10.6876, 2.7279, -1.8874]),
        (50, [-9.5537, 6.6355, 6.6372, 9.8448, 10.7966, 10.3451, 10.6819, 10.8515, 10.8268, 2.9097, -1.9698]),
        (60, [-9.6776, 6.3950, 6.3759, 9.9090, 10.9728, 10.5357, 10.9102, 11.0527, 11.0105, 3.1340, -2.0709]),
        (70, [-10.5867, 6.6732, 6.5670, 10.7372, 11.9476, 11.5479, 11.9546, 12.0301, 12.0440, 3.4744, -2.2855]),
        (80, [-10.6838, 6.4941, 6.3865, 10.8508, 12.1604, 11.7751, 12.2638, 12.1899, 12.2361, 3.6430, -2.4016]),
        (90, [-10.0198, 5.9371, 6.0107, 10.3712, 11.7477, 11.3243, 12.0291, 11.5292, 11.8412, 3.5812, -2.4003]),
    ];
    /// ENCODE guidance: at or above this many contacts no further sequencing is advised.
    pub const ENCODE_SUFFICIENT_CONTACTS: f64 = 2_000_000_000.0;

    fn knots(lmin: f64, lmax: f64, interior: &[f64; 5]) -> Vec<f64> {
        let mut k = vec![lmin; DEGREE + 1]; k.extend_from_slice(interior); k.extend(std::iter::repeat(lmax).take(DEGREE + 1)); k
    }

    /// Cubic B-spline basis values at x (clamped to the knot range) — scipy `BSpline` with the
    /// augmented knot vector, the right endpoint evaluated on the last non-degenerate interval.
    fn bspline_basis(x: f64, t: &[f64]) -> Vec<f64> {
        let n = t.len() - DEGREE - 1;
        let x = x.clamp(t[0], t[t.len() - 1]);
        // interval k with t[k] <= x < t[k+1]; at the right end use the last interval with t[k] < t[k+1]
        let mut k = DEGREE;
        while k + 1 < t.len() - DEGREE - 1 && x >= t[k + 1] { k += 1; }
        if x >= t[t.len() - DEGREE - 1] { k = t.len() - DEGREE - 2; while k > 0 && t[k] == t[k + 1] { k -= 1; } }
        // Cox–de Boor
        let mut b = vec![0.0; n];
        let mut n0 = vec![0.0; DEGREE + 1]; n0[0] = 1.0;              // degree-0 basis on interval k
        for d in 1..=DEGREE {
            let mut nd = vec![0.0; DEGREE + 1];
            for j in 0..=d {
                let i = k + j - d;                                       // basis index i = k-d+j
                let mut v = 0.0;
                if j > 0 { let den = t[i + d] - t[i]; if den > 0.0 { v += (x - t[i]) / den * n0[j - 1]; } }
                if j < d { let den = t[i + d + 1] - t[i + 1]; if den > 0.0 { v += (t[i + d + 1] - x) / den * n0[j]; } }
                nd[j] = v;
            }
            n0 = nd;
        }
        for j in 0..=DEGREE { let i = k + j - DEGREE; if i < n { b[i] = n0[j]; } }
        b
    }

    /// 11-element design row [1, s0..s7, EBR, L·EBR] (first spline basis dropped, patsy convention).
    pub fn design(l_rho: f64, ebr: f64) -> [f64; 11] {
        let t = knots(L_MIN, L_MAX, &INTERIOR); let l = l_rho.clamp(L_MIN, L_MAX);
        let b = bspline_basis(l, &t);
        let mut d = [0.0; 11]; d[0] = 1.0;
        for i in 1..9 { d[i] = if b[i].is_finite() { b[i] } else { 0.0 }; }
        d[9] = ebr; d[10] = l * ebr; d
    }
    fn design_decile(l_rho: f64, ebr: f64) -> [f64; 11] {
        let t = knots(DEC_L_MIN, DEC_L_MAX, &DEC_INTERIOR); let l = l_rho.clamp(DEC_L_MIN, DEC_L_MAX);
        let b = bspline_basis(l, &t);
        let mut d = [0.0; 11]; d[0] = 1.0;
        for i in 1..9 { d[i] = if b[i].is_finite() { b[i] } else { 0.0 }; }
        d[9] = ebr; d[10] = l * ebr; d
    }
    fn dot(a: &[f64; 11], b: &[f64; 11]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

    #[derive(Debug, Clone)]
    pub struct NoiseModel {
        pub rho_win: f64, pub l_rho: f64, pub obs_log_n: f64,
        pub pred_log_n: f64, pub pred_upper: f64, pub pred_lower: f64,
        /// the Global Noise Score: log10(median noise) − predicted, positive = noisier than comparable maps
        pub gns: f64, pub z_map: f64, pub gamma: f64,
        pub status: &'static str, pub percentile: u32,
    }

    /// `reference.compute_noise_model` + `classify_quality_percentile`.
    pub fn noise_model(contacts: f64, chrom_len: i64, res: i32, window_bp: i64, median_noise: f64, ebr: f64) -> NoiseModel {
        let rho_win = contacts / ((chrom_len as f64 / res as f64) * (window_bp as f64 / res as f64));
        let l_rho = rho_win.max(1e-300).log10();
        let x = design(l_rho, ebr);
        let (pm, pu, pl) = (dot(&x, &BETA_MEAN), dot(&x, &BETA_UPPER), dot(&x, &BETA_LOWER));
        let (y_up, y_lo) = (pu.max(pl), pu.min(pl));
        let obs = median_noise.max(1e-300).log10();
        let gns = obs - pm;
        let half = (y_up - y_lo) / 2.0;
        let z_map = if half > 0.0 { gns / half } else { 0.0 };
        let status = if obs > y_up { "Fail_High" } else if obs < y_lo { "Fail_Masked" } else { "Pass" };
        // decile diagnostic (monotone envelope of the decile predictions)
        let xd = design_decile(l_rho, ebr);
        let mut running = f64::NEG_INFINITY; let mut percentile = 95u32;
        for (q, beta) in DECILES.iter() {
            running = running.max(dot(&xd, beta));
            if obs <= running { percentile = *q; break; }
        }
        NoiseModel { rho_win, l_rho, obs_log_n: obs, pred_log_n: pm, pred_upper: y_up, pred_lower: y_lo, gns, z_map,
                     gamma: 1.0 + z_map.max(0.0) * 0.5, status, percentile }
    }

    /// sample-noise's per-chromosome summary from a `PerBin`: rows in [edge, n - edge) (a full
    /// window on both sides) that pass the filter mean_score >= 0.2 and (1 - ebr) >= 0.01; median
    /// noise over the passing rows with finite noise; mean EBR over the passing rows.
    pub fn chrom_summary(pb: &super::PerBin, min_mean_score: f64, min_nonzero_frac: f64, edge: usize) -> (usize, f64, f64) {
        let mut noise: Vec<f64> = Vec::new(); let mut ebr_sum = 0.0; let mut n = 0usize;
        let len = pb.noise.len();
        for i in 0..len {
            // sample-noise iterates rows whose window fits entirely inside the chromosome: [w, n - w)
            if i < edge || i + edge >= len { continue; }
            if pb.mean_score[i] < min_mean_score || (1.0 - pb.ebr[i]) < min_nonzero_frac { continue; }
            n += 1; ebr_sum += pb.ebr[i];
            if pb.noise[i].is_finite() { noise.push(pb.noise[i]); }
        }
        let med = if noise.is_empty() { f64::NAN } else { super::median_of(&mut noise) };
        (n, med, if n > 0 { ebr_sum / n as f64 } else { f64::NAN })
    }

    /// contact-weighted genome-wide aggregation of (median noise, EBR) — `aggregate_genome_wide_noise_ebr`.
    pub fn aggregate(rows: &[(f64, f64, f64)]) -> Option<(f64, f64)> {
        let ok: Vec<&(f64, f64, f64)> = rows.iter().filter(|(c, m, e)| c.is_finite() && *c > 0.0 && m.is_finite() && e.is_finite()).collect();
        if ok.is_empty() { return None; }
        let w: f64 = ok.iter().map(|r| r.0).sum();
        Some((ok.iter().map(|r| r.1 * r.0).sum::<f64>() / w, ok.iter().map(|r| r.2 * r.0).sum::<f64>() / w))
    }

    /// `select_advisor_resolution`: the ENCODE tier for a total contact count (None = at/above 2B).
    pub fn advisor_resolution(total_contacts: f64, finest_available: i32) -> Option<i32> {
        if total_contacts >= ENCODE_SUFFICIENT_CONTACTS { return None; }
        Some(if total_contacts < 5e7 { 100_000 } else if total_contacts < 1e8 { 25_000 } else if total_contacts < 2.5e8 { 10_000 }
             else if total_contacts < 5e8 { 5_000 } else if total_contacts < 1e9 { 1_000 } else { finest_available })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        fn close(a: &[f64], b: &[f64], tol: f64) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol) }
        #[test]
        fn design_rows_match_python() {
            assert!(close(&design(-2.0, 0.05), &[1.0, 0.38456191090675795, 0.44002125311675233, 0.11746068118892398, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, -0.1], 1e-9));
            assert!(close(&design(0.0, 0.1), &[1.0, 0.0009732659378857336, 0.15620866963161065, 0.7591996588159615, 0.08361840561454202, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0], 1e-9));
            assert!(close(&design(1.3, 0.3), &[1.0, 0.0, 0.0, 0.04001721343631235, 0.6163507132551687, 0.34074735025080516, 0.002884723057713963, 0.0, 0.0, 0.3, 0.39], 1e-9));
            assert!(close(&design(3.0, 0.02), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.3458552026950612, 0.5276639198944142, 0.12638675327896284, 9.412413156189801e-05, 0.02, 0.06], 1e-9));
            assert!(close(&design(5.374635, 0.5), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 2.6873175], 1e-9));
            assert!(close(&design(-4.051144, 0.0), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-9));
            assert!(close(&design(7.0, 0.1), &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.5374635], 1e-9));   // clamped to L_MAX
        }
        #[test]
        fn noise_model_matches_python_k562_chr1() {
            let m = noise_model(178852627.0, 248956422, 10000, 1_000_000, 8.786517334945055, 0.04766952301840599);
            assert!((m.rho_win - 71.84093728660673).abs() < 1e-8);
            assert!((m.pred_log_n - 0.960178318655026).abs() < 1e-9);
            assert!((m.pred_upper - 1.099280294659485).abs() < 1e-9);
            assert!((m.pred_lower - 0.734040436575816).abs() < 1e-9);
            assert!((m.gns - -0.016361548464906672).abs() < 1e-9);
            assert!((m.z_map - -0.08959344443266413).abs() < 1e-9);
            assert_eq!(m.status, "Pass"); assert_eq!(m.percentile, 60); assert!((m.gamma - 1.0).abs() < 1e-12);
        }
        #[test]
        fn aggregate_is_contact_weighted() {
            let (m, e) = aggregate(&[(100.0, 1.0, 0.1), (300.0, 3.0, 0.3), (0.0, 99.0, 0.9)]).unwrap();
            assert!((m - 2.5).abs() < 1e-12 && (e - 0.25).abs() < 1e-12);
            assert_eq!(advisor_resolution(2.6e9, 1000), None); assert_eq!(advisor_resolution(1.5e8, 1000), Some(10_000)); assert_eq!(advisor_resolution(1.2e9, 5000), Some(5000));
        }
    }
}


// ---------------------------------------------------------------------------
// Depth simulation — port of the `subsample_ratios` path of
// jukebox_hic.noise_sampling.compute_sampled_noise / _compute_row_metrics: every row that
// passes sample-noise's filter is binomially thinned to each ratio (sequentially, highest
// ratio first, so the sub-samples are nested) and the row statistics are recomputed on the
// thinned integer counts against the ratio-scaled expectation.
// ---------------------------------------------------------------------------
pub mod subsample {
    use super::{acov_lag1, all_close_to_first, expected_curve, Band};

    /// xoshiro256** — small, fast, and good enough for binomial thinning.
    pub struct Rng([u64; 4]);
    impl Rng {
        pub fn new(seed: u64) -> Rng {
            // splitmix64 expansion of the seed
            let mut s = seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut next = || { s = s.wrapping_add(0x9E3779B97F4A7C15); let mut z = s; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) };
            Rng([next(), next(), next(), next()])
        }
        pub fn next_u64(&mut self) -> u64 {
            let s = &mut self.0;
            let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
            let t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = s[3].rotate_left(45);
            result
        }
        /// uniform in [0, 1)
        pub fn uniform(&mut self) -> f64 { (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) }
        /// standard normal (Box–Muller)
        pub fn normal(&mut self) -> f64 {
            let u1 = self.uniform().max(1e-300); let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
        /// Binomial(n, p): exact inversion for small n·min(p,1−p), normal approximation otherwise.
        pub fn binomial(&mut self, n: u64, p: f64) -> u64 {
            if n == 0 || p <= 0.0 { return 0; }
            if p >= 1.0 { return n; }
            let (pp, flip) = if p > 0.5 { (1.0 - p, true) } else { (p, false) };
            let mean = n as f64 * pp;
            let k = if mean < 30.0 {
                // inversion: walk the CDF from 0
                let q = 1.0 - pp;
                let mut pmf = q.powf(n as f64);
                if pmf <= 0.0 {
                    // underflow guard: fall back to Bernoulli trials
                    (0..n).filter(|_| self.uniform() < pp).count() as u64
                } else {
                    let u = self.uniform();
                    let mut cdf = pmf; let mut k = 0u64;
                    while u > cdf && k < n {
                        pmf *= (n - k) as f64 / (k + 1) as f64 * pp / q;
                        k += 1; cdf += pmf;
                    }
                    k
                }
            } else {
                let sd = (mean * (1.0 - pp)).sqrt();
                let x = (mean + sd * self.normal()).round();
                x.clamp(0.0, n as f64) as u64
            };
            if flip { n - k } else { k }
        }
    }

    /// Per-row statistics at one depth ratio, over the rows that passed the filter.
    #[derive(Debug, Clone)]
    pub struct RatioStats {
        pub ratio: f64,
        pub noise: Vec<f64>,
        pub row_mean: Vec<f64>,
        pub row_std: Vec<f64>,
        pub acf: Vec<f64>,
        pub empty_ratio: Vec<f64>,
    }

    /// `_compute_row_metrics`: (noise_raw, row_mean, row_std [ddof 1], acf lag 1, empty ratio).
    pub fn row_metrics(counts: &[f64], expected: &[f64]) -> (f64, f64, f64, f64, f64) {
        let n = counts.len();
        let empty_ratio = if n == 0 { 1.0 } else { 1.0 - counts.iter().filter(|c| **c != 0.0).count() as f64 / n as f64 };
        let finite: Vec<f64> = counts.iter().zip(expected).map(|(c, e)| (c + 1.0) / (e + 1.0)).filter(|s| s.is_finite()).collect();
        if finite.len() < 2 || all_close_to_first(&finite) {
            let mean = if finite.is_empty() { 0.0 } else { finite.iter().sum::<f64>() / finite.len() as f64 };
            return (f64::NAN, mean, 0.0, 0.0, empty_ratio);
        }
        let m = finite.len() as f64;
        let mean = finite.iter().sum::<f64>() / m;
        let var1 = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0);
        let ac1 = acov_lag1(&finite);
        let ac0 = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / m;
        let noise = if ac1 == 0.0 { f64::NAN } else { 1.0 / ac1.abs() };
        let acf = if ac0 > 0.0 { ac1 / ac0 } else { 0.0 };
        (noise, mean, var1.sqrt(), acf, empty_ratio)
    }

    /// Rows in [w, n−w) passing `min_mean_score` / `min_nonzero_frac` (on the raw window, as
    /// upstream), thinned to every ratio (descending, nested). `default_override` is
    /// sample-noise's whole-chromosome default expectation. Ratio 1.0 is always included.
    pub fn per_bin_subsampled(band: &Band, w: usize, default_override: Option<f64>, ratios: &[f64], seed: u64, min_mean_score: f64, min_nonzero_frac: f64) -> Vec<RatioStats> {
        let mut rs: Vec<f64> = ratios.iter().cloned().filter(|r| r.is_finite() && *r > 0.0 && *r <= 1.0).collect();
        if !rs.contains(&1.0) { rs.push(1.0); }
        rs.sort_by(|a, b| b.partial_cmp(a).unwrap()); rs.dedup();
        let mut out: Vec<RatioStats> = rs.iter().map(|&r| RatioStats { ratio: r, noise: vec![], row_mean: vec![], row_std: vec![], acf: vec![], empty_ratio: vec![] }).collect();
        let (expected_lookup, band_default) = expected_curve(band, w);
        let default_expected = default_override.unwrap_or(band_default);
        let window = 2 * w;
        let n = band.n_bins;
        let stop = std::cmp::max(w + 1, n.saturating_sub(w));
        if stop <= w { return out; }
        let mut rng = Rng::new(seed);
        let mut observed = vec![0f64; window];
        let mut expected = vec![0f64; window];
        let mut counts = vec![0u64; window];
        let mut cf = vec![0f64; window];
        let mut ef = vec![0f64; window];
        for i in w..stop {
            observed.iter_mut().for_each(|v| *v = 0.0);
            expected.iter_mut().for_each(|v| *v = default_expected);
            let (cols, vals) = band.row(i);
            for (c, v) in cols.iter().zip(vals.iter()) {
                let d = *c as i64 - i as i64;
                if d == 0 { continue; }
                let lag = d.unsigned_abs() as usize;
                if lag > w { continue; }
                let pos = if d < 0 { w - lag } else { w - 1 + lag };
                observed[pos] = *v as f64;
                let e = expected_lookup[lag];
                expected[pos] = if e > 0.0 { e } else { default_expected };
            }
            // sample-noise's row filter on the raw window
            let (mut ssum, mut sn, mut nz) = (0f64, 0usize, 0usize);
            for t in 0..window {
                let s = (observed[t] + 1.0) / (expected[t] + 1.0);
                if s.is_finite() { ssum += s; sn += 1; }
                if observed[t] != 0.0 { nz += 1; }
            }
            let mean_score = if sn == 0 { 0.0 } else { ssum / sn as f64 };
            if mean_score < min_mean_score || (nz as f64 / window as f64) < min_nonzero_frac { continue; }
            // integer counts, then nested thinning
            for t in 0..window { counts[t] = observed[t].round().max(0.0) as u64; }
            let mut prev = 1.0;
            for (k, r) in rs.iter().enumerate() {
                if *r != 1.0 {
                    let inc = (r / prev).clamp(0.0, 1.0);
                    for t in 0..window { counts[t] = rng.binomial(counts[t], inc); }
                    prev = *r;
                }
                for t in 0..window { cf[t] = counts[t] as f64; ef[t] = expected[t] * r; }
                let (noise, mean, sd, acf, er) = row_metrics(&cf, &ef);
                let o = &mut out[k];
                o.noise.push(noise); o.row_mean.push(mean); o.row_std.push(sd); o.acf.push(acf); o.empty_ratio.push(er);
            }
        }
        out
    }

    /// (rows, mean, median, std [ddof 0], mean_row_mean, mean_row_std, mean_acf, mean_ebr) — NaN-aware like numpy.
    pub fn summarize(s: &RatioStats) -> (usize, f64, f64, f64, f64, f64, f64, f64) {
        let nanmean = |v: &[f64]| { let f: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect(); if f.is_empty() { f64::NAN } else { f.iter().sum::<f64>() / f.len() as f64 } };
        let fin: Vec<f64> = s.noise.iter().cloned().filter(|x| x.is_finite()).collect();
        let mean = nanmean(&s.noise);
        let med = super::median_of(&mut fin.clone());
        let sd = if fin.is_empty() { f64::NAN } else { (fin.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / fin.len() as f64).sqrt() };
        (s.noise.len(), mean, med, sd, nanmean(&s.row_mean), nanmean(&s.row_std), nanmean(&s.acf), nanmean(&s.empty_ratio))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::hic::Contact;

        #[test]
        fn binomial_has_the_right_moments_in_both_regimes() {
            let mut rng = Rng::new(42);
            for &(n, p) in &[(10u64, 0.3f64), (5, 0.9), (200, 0.5), (1000, 0.05), (3, 0.5)] {
                let draws: Vec<f64> = (0..20000).map(|_| rng.binomial(n, p) as f64).collect();
                let mean = draws.iter().sum::<f64>() / draws.len() as f64;
                let var = draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / draws.len() as f64;
                let (em, ev) = (n as f64 * p, n as f64 * p * (1.0 - p));
                assert!((mean - em).abs() < 0.05 * em.max(1.0), "n={n} p={p}: mean {mean} vs {em}");
                assert!((var - ev).abs() < 0.1 * ev.max(1.0), "n={n} p={p}: var {var} vs {ev}");
                assert!(draws.iter().all(|d| *d <= n as f64));
            }
            assert_eq!(rng.binomial(0, 0.5), 0); assert_eq!(rng.binomial(7, 1.0), 7); assert_eq!(rng.binomial(7, 0.0), 0);
        }

        #[test]
        fn row_metrics_match_the_python_conventions() {
            let (noise, mean, sd, acf, er) = row_metrics(&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0]);
            assert!(noise.is_nan() && sd == 0.0 && acf == 0.0 && (mean - 1.0).abs() < 1e-12 && er == 0.0);
            let c = [0.0, 3.0, 1.0, 5.0, 0.0, 2.0];
            let e = [1.0; 6];
            let (noise, mean, sd, acf, er) = row_metrics(&c, &e);
            let scores: Vec<f64> = c.iter().map(|v| (v + 1.0) / 2.0).collect();
            let m = scores.iter().sum::<f64>() / 6.0;
            let want_sd = (scores.iter().map(|v| (v - m).powi(2)).sum::<f64>() / 5.0).sqrt();
            let ac1 = acov_lag1(&scores);
            assert!((mean - m).abs() < 1e-12 && (sd - want_sd).abs() < 1e-12);
            assert!((noise - 1.0 / ac1.abs()).abs() < 1e-9);
            assert!((acf - ac1 / (scores.iter().map(|v| (v - m).powi(2)).sum::<f64>() / 6.0)).abs() < 1e-12);
            assert!((er - 2.0 / 6.0).abs() < 1e-12);
        }

        #[test]
        fn thinning_is_nested_and_ratio_one_is_the_raw_window() {
            let mut cs = Vec::new();
            let mut seed = 3u64;
            for i in 0u32..400 { for lag in 1u32..=12 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; let v = (60.0 / lag as f64 * (0.5 + (seed % 1000) as f64 / 1000.0)).round(); if v > 0.0 { cs.push(Contact { bin1: i, bin2: i + lag, count: v as f32 }); } } }
            let band = Band::build(&cs, 420);
            let out = per_bin_subsampled(&band, 12, None, &[0.5, 0.1], 7, 0.2, 0.01);
            assert_eq!(out.iter().map(|o| o.ratio).collect::<Vec<_>>(), vec![1.0, 0.5, 0.1]);
            assert_eq!(out[0].noise.len(), out[2].noise.len());
            let (n1, _, _, _, _, _, _, e1) = summarize(&out[0]);
            let (_, _, _, _, _, _, _, e01) = summarize(&out[2]);
            assert!(n1 > 300 && e01 > e1, "thinning empties positions: EBR {e1} -> {e01}");
            // ratio 1.0 equals the un-thinned per_bin statistic on integer counts
            let pb = super::super::per_bin(&band, 12);
            let first_row = 12usize;
            assert!((out[0].noise[0] - pb.noise[first_row]).abs() < 1e-9 * pb.noise[first_row].abs().max(1.0));
        }
    }
}
