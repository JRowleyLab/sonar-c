//! Shared track I/O and small numerics used by the normalization-vector, blacklist and
//! plot commands — ports of the helpers in `jukebox_hic.noise_to_weights` /
//! `jukebox_hic.filters` (`_load_bedgraph`, `_load_chrom_sizes`, `_is_decoy_chrom`,
//! `_canonical_chrom_key`, `_validate_grid`, `_reindex_to_full_grid`) plus the scipy /
//! numpy primitives they rely on (`gaussian_filter1d`, linear-interpolation percentiles,
//! a NaN-aware running median).

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// One bedGraph interval.
#[derive(Debug, Clone, Copy)]
pub struct Bin {
    pub start: i64,
    pub end: i64,
    pub value: f64,
}

/// A bedGraph grouped by chromosome, in first-appearance order.
#[derive(Debug, Clone, Default)]
pub struct BedGraph {
    pub chroms: Vec<String>,
    pub bins: HashMap<String, Vec<Bin>>,
}

impl BedGraph {
    pub fn get(&self, chrom: &str) -> Option<&Vec<Bin>> {
        self.bins.get(chrom)
    }
}

/// Whitespace-separated 4-column bedGraph; a non-numeric value column is NaN
/// (`pd.to_numeric(errors="coerce")`). `track`/`browser`/`#` lines are skipped.
pub fn load_bedgraph<P: AsRef<Path>>(path: P) -> Result<BedGraph> {
    let path = path.as_ref();
    let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = BedGraph::default();
    for (ln, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("track") || t.starts_with("browser") {
            continue;
        }
        let mut it = t.split_whitespace();
        let (Some(c), Some(s), Some(e), Some(v)) = (it.next(), it.next(), it.next(), it.next()) else {
            bail!("{}:{}: expected 4 columns", path.display(), ln + 1);
        };
        let start: i64 = s.parse().with_context(|| format!("{}:{}: bad start {s:?}", path.display(), ln + 1))?;
        let end: i64 = e.parse().with_context(|| format!("{}:{}: bad end {e:?}", path.display(), ln + 1))?;
        let value: f64 = parse_float_coerce(v);
        if !out.bins.contains_key(c) {
            out.chroms.push(c.to_string());
        }
        out.bins.entry(c.to_string()).or_default().push(Bin { start, end, value });
    }
    if out.chroms.is_empty() {
        bail!("BedGraph {} is empty", path.display());
    }
    Ok(out)
}

/// Python-style float parsing: `nan`, `NaN`, `inf`, `-inf`; anything else non-numeric → NaN.
pub fn parse_float_coerce(s: &str) -> f64 {
    match s.to_ascii_lowercase().as_str() {
        "nan" | "na" | "." | "" => f64::NAN,
        "inf" | "+inf" | "infinity" => f64::INFINITY,
        "-inf" | "-infinity" => f64::NEG_INFINITY,
        other => other.parse().unwrap_or(f64::NAN),
    }
}

/// Two-column `chrom<ws>length` file; `None`/empty → empty map (= no size validation).
pub fn load_chrom_sizes(path: Option<&str>) -> Result<HashMap<String, i64>> {
    let mut m = HashMap::new();
    let Some(p) = path.filter(|p| !p.is_empty()) else { return Ok(m) };
    let f = File::open(p).with_context(|| format!("Chrom sizes file not found: {p}"))?;
    for line in BufReader::new(f).lines() {
        let line = line?;
        let mut it = line.split_whitespace();
        if let (Some(c), Some(l)) = (it.next(), it.next()) {
            m.insert(c.to_string(), l.parse().with_context(|| format!("bad length {l:?} in {p}"))?);
        }
    }
    Ok(m)
}

/// `noise_to_weights._is_decoy_chrom`: unplaced / alternate / patch / decoy sequences.
pub fn is_decoy_chrom(chrom: &str) -> bool {
    let lowered = chrom.to_ascii_lowercase();
    if lowered.starts_with("chrun") || lowered.starts_with("un_") {
        return true;
    }
    if chrom.contains('_') {
        return true;
    }
    for tok in ["random", "alt", "fix", "decoy", "hap", "patch"] {
        if lowered.contains(tok) {
            return true;
        }
    }
    for pre in ["gl", "ki", "jh", "hs", "chrz", "chrw"] {
        if lowered.starts_with(pre) {
            return true;
        }
    }
    false
}

/// `filters._canonical_chrom_key`: (not chr-prefixed, numeric rank with X=23 Y=24 M=25 else 99, name).
pub fn canonical_chrom_key(c: &str) -> (bool, i64, String) {
    let num_str = c.replace("chr", "").replace('X', "23").replace('Y', "24").replace('M', "25");
    let num_str = num_str.split('_').next().unwrap_or("");
    let rank = if !num_str.is_empty() && num_str.chars().all(|ch| ch.is_ascii_digit()) {
        num_str.parse().unwrap_or(99)
    } else {
        99
    };
    (!c.starts_with("chr"), rank, c.to_string())
}

/// `noise_to_weights._validate_grid`: sorted, aligned, uniform bins (final may be shorter).
/// Returns the sorted bins or an error message identical in spirit to upstream's.
pub fn validate_grid(bins: &[Bin], res: i64, chrom_len: Option<i64>) -> Result<Vec<Bin>> {
    if bins.is_empty() {
        return Ok(Vec::new());
    }
    if bins.iter().any(|b| b.start < 0 || b.end < 0) {
        bail!("BedGraph contains negative coordinates");
    }
    if bins.iter().any(|b| b.end <= b.start) {
        bail!("BedGraph contains zero or negative length intervals");
    }
    let mut v = bins.to_vec();
    if v.windows(2).any(|w| w[1].start < w[0].start) {
        v.sort_by_key(|b| b.start);
    }
    if let Some(w) = v.windows(2).find(|w| w[1].start == w[0].start) {
        bail!("Duplicate bins detected at starts: [{}]", w[0].start);
    }
    if let Some(b) = v.iter().find(|b| b.start % res != 0) {
        bail!("Start {} not aligned to resolution {res}", b.start);
    }
    let last = v.len() - 1;
    for (i, b) in v.iter().enumerate() {
        let len = b.end - b.start;
        let approx = (len - res).abs() <= 1;
        let mut shorter_final = false;
        if i == last {
            let within_terminal = chrom_len.map_or(true, |cl| (b.end - cl).abs() <= res);
            shorter_final = len <= res && within_terminal;
        }
        if !(approx || shorter_final) || len <= 0 {
            bail!(
                "Intervals do not match expected resolution grid (start={} end={} length={len}, expected {res})",
                b.start, b.end
            );
        }
    }
    if let Some(cl) = chrom_len {
        let max_end = v.iter().map(|b| b.end).max().unwrap();
        if max_end > cl {
            bail!("Intervals exceed declared length for chromosome (end={max_end} > {cl})");
        }
    }
    Ok(v)
}

/// `noise_to_weights._reindex_to_full_grid`: positional array of length ceil(len/res)
/// (or max bin + 1 without a length), NaN where a bin is absent.
pub fn reindex_to_full_grid(bins: &[Bin], res: i64, chrom_len: Option<i64>) -> Vec<f64> {
    let n_bins = match chrom_len {
        Some(cl) => ((cl + res - 1) / res) as usize,
        None => bins.iter().map(|b| (b.start / res) as usize + 1).max().unwrap_or(0),
    };
    let mut out = vec![f64::NAN; n_bins];
    for b in bins {
        let i = b.start / res;
        if i >= 0 && (i as usize) < n_bins {
            out[i as usize] = b.value;
        }
    }
    out
}

/// Values of a chromosome's bins as they appear (no grid), NaN-coerced.
pub fn values(bins: &[Bin]) -> Vec<f64> {
    bins.iter().map(|b| b.value).collect()
}

// ---------------------------------------------------------------------------
// numerics
// ---------------------------------------------------------------------------

/// numpy `percentile(..., q)` (linear interpolation) on an ascending sorted slice.
pub fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q / 100.0 * (sorted.len() as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    }
}

pub fn sorted_finite(v: &[f64]) -> Vec<f64> {
    let mut s: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s
}

/// Median of the finite values (NaN if none) — `np.nanmedian`.
pub fn nanmedian(v: &[f64]) -> f64 {
    let s = sorted_finite(v);
    if s.is_empty() {
        return f64::NAN;
    }
    let n = s.len();
    if n % 2 == 1 { s[n / 2] } else { 0.5 * (s[n / 2 - 1] + s[n / 2]) }
}

pub fn nanmean(v: &[f64]) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for x in v {
        if x.is_finite() {
            s += x;
            n += 1;
        }
    }
    if n == 0 { f64::NAN } else { s / n as f64 }
}

/// `hic_norm.smooth_track`: NaN-aware running median over `window` bins (window <= 1 → copy).
pub fn running_median(track: &[f64], window: usize) -> Vec<f64> {
    if window <= 1 {
        return track.to_vec();
    }
    let n = track.len();
    let half = window / 2;
    let mut out = vec![f64::NAN; n];
    let mut buf: Vec<f64> = Vec::with_capacity(window);
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        buf.clear();
        buf.extend(track[lo..hi].iter().cloned().filter(|v| v.is_finite()));
        if !buf.is_empty() {
            buf.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = buf.len();
            out[i] = if m % 2 == 1 { buf[m / 2] } else { 0.5 * (buf[m / 2 - 1] + buf[m / 2]) };
        }
    }
    out
}

/// `scipy.ndimage.gaussian_filter1d(x, sigma)` with the defaults (order 0, mode "reflect",
/// truncate 4.0): radius = int(4σ + 0.5), kernel normalised to sum 1, reflect boundary
/// `d c b a | a b c d | d c b a`.
pub fn gaussian_filter1d(x: &[f64], sigma: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    let mut w: Vec<f64> = (0..=radius)
        .map(|i| (-(i as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f64 = w[0] + 2.0 * w[1..].iter().sum::<f64>();
    for v in &mut w {
        *v /= total;
    }
    let reflect = |mut j: i64| -> usize {
        // scipy "reflect": period 2n, indices mirrored about -0.5 and n-0.5
        let n = n as i64;
        if n == 1 {
            return 0;
        }
        let p = 2 * n;
        j = j.rem_euclid(p);
        if j >= n {
            j = p - 1 - j;
        }
        j as usize
    };
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut acc = w[0] * x[i];
        for k in 1..=radius {
            acc += w[k] * (x[reflect(i as i64 - k as i64)] + x[reflect(i as i64 + k as i64)]);
        }
        out[i] = acc;
    }
    out
}

/// `filters._robust_centre_scale`: median and 1.4826·MAD with IQR/1.349 and SD fallbacks.
pub fn robust_centre_scale(v: &[f64]) -> (f64, f64) {
    let centre = nanmedian(v);
    let negligible = 1e-9;
    let dev: Vec<f64> = v.iter().map(|x| (x - centre).abs()).collect();
    let mut sigma = 1.4826 * nanmedian(&dev);
    if sigma > negligible {
        return (centre, sigma);
    }
    let s = sorted_finite(v);
    sigma = (percentile_sorted(&s, 75.0) - percentile_sorted(&s, 25.0)) / 1.349;
    if sigma > negligible {
        return (centre, sigma);
    }
    let mean = nanmean(v);
    sigma = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    (centre, if sigma > negligible { sigma } else { 0.0 })
}

/// `filters._residual_robust_z`.
pub fn residual_robust_z(residual: &[f64]) -> Vec<f64> {
    let (centre, sigma) = robust_centre_scale(residual);
    residual
        .iter()
        .map(|r| {
            if sigma <= 0.0 {
                if *r > centre { f64::INFINITY } else { 0.0 }
            } else {
                (r - centre) / sigma
            }
        })
        .collect()
}

/// `filters._density_conditioned_residuals`: log10(noise) minus a running median (in
/// density order, stable sort, window auto = clamp(n/50, 51, 2001) forced odd, min 3,
/// `min_periods=1`) of log10(noise). Inputs are the FINITE pairs only.
pub fn density_conditioned_residuals(density: &[f64], noise: &[f64], fit_window: usize) -> Vec<f64> {
    let m = density.len().min(noise.len());
    let x: Vec<f64> = density[..m].iter().map(|d| d.max(1e-12).log10()).collect();
    let y: Vec<f64> = noise[..m].iter().map(|v| v.max(1e-12).log10()).collect();
    let mut window = if fit_window > 0 { fit_window } else { (m / 50).clamp(51, 2001) };
    window = std::cmp::max(3, window | 1);
    let half = window / 2;
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let ys: Vec<f64> = order.iter().map(|&k| y[k]).collect();
    let trend_sorted = running_median(&ys, 2 * half + 1);
    let mut resid = vec![0.0; m];
    for (rank, &k) in order.iter().enumerate() {
        resid[k] = y[k] - trend_sorted[rank];
    }
    resid
}

/// `filters._low_tail_gate`: finite bins adjacent (by bin index) to an unmappable bin, or
/// below the `gate_pct` density quantile. `finite` and `density` are on the full grid;
/// the result is over the finite bins in grid order.
pub fn low_tail_gate(finite: &[bool], density: &[f64], gate_pct: f64) -> Vec<bool> {
    let n = finite.len();
    let d_fin: Vec<f64> = (0..n).filter(|&i| finite[i]).map(|i| density[i]).collect();
    let floor = if gate_pct > 0.0 {
        let s = sorted_finite(&d_fin);
        Some(percentile_sorted(&s, 100.0 * gate_pct.min(1.0)))
    } else {
        None
    };
    (0..n)
        .filter(|&i| finite[i])
        .map(|i| {
            let adj = (i > 0 && !finite[i - 1]) || (i + 1 < n && !finite[i + 1]);
            adj || floor.map_or(false, |f| density[i] <= f)
        })
        .collect()
}

/// Python `repr(float)` — the shortest round-trip form, `.0` on integers, `nan`/`inf`.
pub fn py_repr(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let a = v.abs();
    if a != 0.0 && (a >= 1e16 || a < 1e-4) {
        // Python switches to exponent notation here; Rust's {:e} gives e.g. 1.5e-5 like Python's 1.5e-05
        let s = format!("{v:e}");
        let (mant, exp) = s.split_once('e').unwrap();
        let exp: i32 = exp.parse().unwrap();
        let mant = if mant.contains('.') { mant.to_string() } else { format!("{mant}.0") };
        return format!("{mant}e{}{:02}", if exp < 0 { "-" } else { "+" }, exp.abs());
    }
    format!("{v:?}")
}

/// `%.6g`-like formatting used by upstream TSVs.
pub fn fmt_g6(v: f64) -> String {
    if v.is_nan() {
        return String::new();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if v == 0.0 {
        return "0".into();
    }
    let exp = v.abs().log10().floor() as i32;
    if exp < -4 || exp >= 6 {
        let s = format!("{:.5e}", v);
        let (mant, e) = s.split_once('e').unwrap();
        let mant = mant.trim_end_matches('0').trim_end_matches('.');
        let e: i32 = e.parse().unwrap();
        format!("{mant}e{}{:02}", if e < 0 { "-" } else { "+" }, e.abs())
    } else {
        let decimals = (5 - exp).max(0) as usize;
        let s = format!("{:.*}", decimals, v);
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoy_detection_matches_upstream_rules() {
        for d in ["chrUn_gl000220", "chr1_KI270762v1_alt", "chr6_ssto_hap7", "hs37d5", "GL000191.1", "chrM_random"] {
            assert!(is_decoy_chrom(d), "{d}");
        }
        for k in ["chr1", "chrX", "chrY", "chrM", "1", "X", "22"] {
            assert!(!is_decoy_chrom(k), "{k}");
        }
        // upstream's heuristics: 'chrEBV' is NOT caught (no token matches), 'hs37d5' is
        assert!(!is_decoy_chrom("chrMT") && !is_decoy_chrom("chrEBV"));
    }

    #[test]
    fn canonical_order_is_numeric_then_xym() {
        let mut v = vec!["chrX", "chr10", "chr2", "chrM", "chr1", "chrY", "foo"];
        v.sort_by_key(|c| canonical_chrom_key(c));
        assert_eq!(v, vec!["chr1", "chr2", "chr10", "chrX", "chrY", "chrM", "foo"]);
    }

    #[test]
    fn grid_validation_and_reindex() {
        let bins = vec![Bin { start: 0, end: 10, value: 1.0 }, Bin { start: 20, end: 30, value: 3.0 }, Bin { start: 30, end: 35, value: 4.0 }];
        let v = validate_grid(&bins, 10, Some(35)).unwrap();
        let g = reindex_to_full_grid(&v, 10, Some(35));
        assert_eq!(g.len(), 4);
        assert!(g[1].is_nan() && g[0] == 1.0 && g[2] == 3.0 && g[3] == 4.0);
        assert!(validate_grid(&[Bin { start: 5, end: 15, value: 1.0 }], 10, None).is_err());
        assert!(validate_grid(&[Bin { start: 0, end: 10, value: 1.0 }, Bin { start: 0, end: 10, value: 2.0 }], 10, None).is_err());
    }

    #[test]
    fn gaussian_filter_matches_scipy_reflect() {
        // scipy.ndimage.gaussian_filter1d(np.arange(8.), 1.0) (mode reflect, truncate 4)
        let x: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let y = gaussian_filter1d(&x, 1.0);
        let want = [0.42704095, 1.06795587, 2.00483335, 3.00013383, 3.99986617, 4.99516665, 5.93204413, 6.57295905];
        for (a, b) in y.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{y:?}");
        }
        // sigma 10 on a step: the mass is preserved
        // gaussian_filter1d([0,0,0,1,1,1,1,1,1,1], 10.0) — a wide kernel on a short array
        let s = gaussian_filter1d(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 10.0);
        let want = [0.6963445, 0.69670072, 0.69737742, 0.69831993, 0.69941845, 0.70057673, 0.70167998, 0.70261925, 0.703302, 0.70366103];
        for (a, b) in s.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{s:?}");
        }
    }

    #[test]
    fn percentile_and_median() {
        let s = [1.0, 2.0, 3.0, 4.0];
        assert!((percentile_sorted(&s, 75.0) - 3.25).abs() < 1e-12);
        assert!((nanmedian(&[3.0, f64::NAN, 1.0, 2.0]) - 2.0).abs() < 1e-12);
        assert_eq!(running_median(&[1.0, 9.0, 2.0, f64::NAN, 3.0], 3), vec![5.0, 2.0, 5.5, 2.5, 3.0]);
    }

    #[test]
    fn python_repr_and_g6() {
        assert_eq!(py_repr(1.0), "1.0");
        assert_eq!(py_repr(0.5), "0.5");
        assert_eq!(py_repr(1.5e-5), "1.5e-05");
        assert_eq!(py_repr(f64::NAN), "nan");
        assert_eq!(fmt_g6(0.992127), "0.992127");
        assert_eq!(fmt_g6(3518.0), "3518");
        assert_eq!(fmt_g6(363297.4), "363297");
        assert_eq!(fmt_g6(13960.31), "13960.3");
        assert_eq!(fmt_g6(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g6(0.0000123), "1.23e-05");
    }
}
