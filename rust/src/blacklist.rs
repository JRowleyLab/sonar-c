//! Elbow (Kneedle) blacklist — port of `jukebox_hic.filters` (`_kneedle`, `_apply_transform`,
//! `detect_upper_elbow`, `detect_lower_elbow`, `_analyse_chrom_elbow`, `detect_elbow_thresholds`,
//! `_stratified_noise_thresholds`, `_merge_intervals`, `build_blacklist_from_elbow_thresholds`)
//! and the `blacklist` subcommand: `elbow_blacklist.bed` + `elbow_thresholds.tsv`.

use anyhow::{bail, Result};
use clap::Parser;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::tracks;

pub const DENSITY_RESIDUAL_RULES: [&str; 3] = ["density-residual", "density-residual-abs", "density-residual-gated"];
pub const RULES: [&str; 8] = ["noise-high", "density-residual", "density-residual-abs", "density-residual-gated", "union", "intersection", "mask", "density-stratified"];

/// `filters._apply_transform`.
pub fn apply_transform(y: &[f64], transform: &str) -> Result<Vec<f64>> {
    Ok(match transform {
        "sqrt" => y.iter().map(|v| v.max(0.0).sqrt()).collect(),
        "cbrt" => y.iter().map(|v| v.cbrt()).collect(),
        "log1p" => y.iter().map(|v| v.max(0.0).ln_1p()).collect(),
        "none" => y.to_vec(),
        other => bail!("unknown transform {other:?}; expected none, sqrt, cbrt or log1p"),
    })
}

/// `filters._kneedle` on an ascending sorted slice: index of the maximal perpendicular
/// distance between the smoothed, transformed, unit-normalised curve and the diagonal.
pub fn kneedle(values: &[f64], smooth_sigma: f64, transform: &str) -> Result<usize> {
    let n = values.len();
    if n == 0 {
        return Ok(0);
    }
    let y = tracks::gaussian_filter1d(values, smooth_sigma.max(1.0));
    let y = apply_transform(&y, transform)?;
    let span = y[n - 1] - y[0];
    if span < 1e-12 {
        return Ok(n - 1);
    }
    let mut best = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for i in 0..n {
        let y_n = (y[i] - y[0]) / span;
        let x_n = if n > 1 { i as f64 / (n as f64 - 1.0) } else { 0.0 };
        let d = (y_n - x_n).abs() / std::f64::consts::SQRT_2;
        if d > best_v {
            best_v = d;
            best = i;
        }
    }
    Ok(best)
}

pub fn detect_upper_elbow(values: &[f64], search_frac: f64, smooth_sigma: f64, transform: &str) -> Result<usize> {
    let n = values.len();
    let start = ((n as f64 * (1.0 - search_frac)) as i64).max(0) as usize;
    Ok(start + kneedle(&values[start.min(n)..], smooth_sigma, transform)?)
}

pub fn detect_lower_elbow(values: &[f64], search_frac: f64, smooth_sigma: f64, transform: &str) -> Result<usize> {
    let end = ((values.len() as f64 * search_frac) as usize).max(3).min(values.len());
    kneedle(&values[..end], smooth_sigma, transform)
}

#[derive(Debug, Clone)]
pub struct ChromThresholds {
    pub chrom: String,
    pub n_bins: usize,
    pub density_lower: (f64, f64),
    pub density_upper: (f64, f64),
    pub noise_lower: (f64, f64),
    pub noise_upper: (f64, f64),
    pub idx: [usize; 4],
}

#[derive(Debug, Clone)]
pub struct ElbowParams {
    pub smooth_sigma: f64,
    pub density_upper_frac: f64,
    pub density_lower_frac: f64,
    pub noise_upper_frac: f64,
    pub noise_lower_frac: f64,
    pub density_transform: String,
    pub noise_transform: String,
}

impl Default for ElbowParams {
    fn default() -> Self {
        ElbowParams { smooth_sigma: 10.0, density_upper_frac: 0.01, density_lower_frac: 0.01, noise_upper_frac: 0.10, noise_lower_frac: 0.01, density_transform: "none".into(), noise_transform: "sqrt".into() }
    }
}

/// `filters._analyse_chrom_elbow` on sorted finite density / noise values.
pub fn analyse_chrom(chrom: &str, d_sorted: &[f64], n_sorted: &[f64], p: &ElbowParams) -> Result<ChromThresholds> {
    let d_lo = detect_lower_elbow(d_sorted, p.density_lower_frac, p.smooth_sigma, &p.density_transform)?;
    let d_hi = detect_upper_elbow(d_sorted, p.density_upper_frac, p.smooth_sigma, &p.density_transform)?;
    let n_lo = detect_lower_elbow(n_sorted, p.noise_lower_frac, p.smooth_sigma, &p.noise_transform)?;
    let n_hi = detect_upper_elbow(n_sorted, p.noise_upper_frac, p.smooth_sigma, &p.noise_transform)?;
    let t = |arr: &[f64], i: usize| (arr[i], 100.0 * i as f64 / arr.len() as f64);
    Ok(ChromThresholds {
        chrom: chrom.to_string(),
        n_bins: d_sorted.len(),
        density_lower: t(d_sorted, d_lo),
        density_upper: t(d_sorted, d_hi),
        noise_lower: t(n_sorted, n_lo),
        noise_upper: t(n_sorted, n_hi),
        idx: [d_lo, d_hi, n_lo, n_hi],
    })
}

/// `filters.detect_elbow_thresholds`: shared non-decoy chromosomes in canonical order,
/// chromosomes with fewer than 4 finite values in either track skipped.
pub fn detect_elbow_thresholds(d: &tracks::BedGraph, n: &tracks::BedGraph, p: &ElbowParams) -> Result<Vec<ChromThresholds>> {
    let nset: HashSet<&String> = n.chroms.iter().collect();
    let mut chroms: Vec<&String> = d.chroms.iter().filter(|c| nset.contains(c) && !tracks::is_decoy_chrom(c)).collect();
    chroms.sort_by_key(|c| tracks::canonical_chrom_key(c));
    let mut out = Vec::new();
    for c in chroms {
        let ds = tracks::sorted_finite(&tracks::values(d.get(c).unwrap()));
        let ns = tracks::sorted_finite(&tracks::values(n.get(c).unwrap()));
        if ds.len() < 4 || ns.len() < 4 {
            continue;
        }
        out.push(analyse_chrom(c, &ds, &ns, p)?);
    }
    Ok(out)
}

/// `filters._stratified_noise_thresholds`: per-bin noise cutoffs from an upper elbow inside each
/// density stratum (`np.array_split` over the density order), with the global elbow as fallback
/// for strata under 30 bins.
pub fn stratified_noise_thresholds(density: &[f64], noise: &[f64], n_strata: usize, noise_upper_frac: f64, smooth_sigma: f64, noise_transform: &str) -> Result<Vec<f64>> {
    let n = density.len();
    let mut thresholds = vec![0.0; n];
    let global = tracks::sorted_finite(noise);
    let fallback = global[detect_upper_elbow(&global, noise_upper_frac, smooth_sigma, noise_transform)?];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| density[a].partial_cmp(&density[b]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let k = n_strata.max(1);
    let (q, r) = (n / k, n % k);
    let mut pos = 0usize;
    for s in 0..k {
        let size = q + if s < r { 1 } else { 0 };
        let group = &order[pos..pos + size];
        pos += size;
        if group.len() < 30 {
            for &i in group {
                thresholds[i] = fallback;
            }
            continue;
        }
        let ss = tracks::sorted_finite(&group.iter().map(|&i| noise[i]).collect::<Vec<_>>());
        let local = ss[detect_upper_elbow(&ss, noise_upper_frac, smooth_sigma, noise_transform)?];
        for &i in group {
            thresholds[i] = local;
        }
    }
    Ok(thresholds)
}

#[derive(Debug, Clone)]
pub struct RuleParams {
    pub rule: String,
    pub density_strata: usize,
    pub density_fit_window: usize,
    pub density_residual_k: f64,
    pub density_gate_pct: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub start: i64,
    pub end: i64,
}

/// `filters._merge_intervals` per chromosome: overlapping or touching intervals collapse.
pub fn merge_intervals(mut iv: Vec<Interval>) -> Vec<Interval> {
    iv.sort_by_key(|i| i.start);
    let mut out: Vec<Interval> = Vec::new();
    let mut cur = match iv.first() {
        Some(f) => *f,
        None => return out,
    };
    for row in iv.iter().skip(1) {
        if row.start <= cur.end && row.start >= cur.start {
            cur.end = cur.end.max(row.end);
        } else {
            out.push(cur);
            cur = *row;
        }
    }
    out.push(cur);
    out
}

/// Bins of the outer join of density and noise on (chrom, start, end): density-file order
/// first, then noise-only bins.
struct Joined {
    start: Vec<i64>,
    end: Vec<i64>,
    density: Vec<f64>,
    noise: Vec<f64>,
}

fn join_chrom(d: Option<&Vec<tracks::Bin>>, n: Option<&Vec<tracks::Bin>>) -> Joined {
    let mut j = Joined { start: vec![], end: vec![], density: vec![], noise: vec![] };
    let mut nmap: HashMap<(i64, i64), f64> = HashMap::new();
    if let Some(n) = n {
        for b in n {
            nmap.insert((b.start, b.end), b.value);
        }
    }
    let mut seen: HashSet<(i64, i64)> = HashSet::new();
    if let Some(d) = d {
        for b in d {
            seen.insert((b.start, b.end));
            j.start.push(b.start);
            j.end.push(b.end);
            j.density.push(b.value);
            j.noise.push(nmap.get(&(b.start, b.end)).cloned().unwrap_or(f64::NAN));
        }
    }
    if let Some(n) = n {
        for b in n {
            if !seen.contains(&(b.start, b.end)) {
                j.start.push(b.start);
                j.end.push(b.end);
                j.density.push(f64::NAN);
                j.noise.push(b.value);
            }
        }
    }
    j
}

/// `filters.build_blacklist_from_elbow_thresholds`: flagged bins per chromosome, merged.
/// Returns (thresholds, merged intervals by chromosome in lexicographic order).
pub fn build_blacklist(d: &tracks::BedGraph, n: &tracks::BedGraph, elbow: &ElbowParams, rp: &RuleParams, thresholds: Option<Vec<ChromThresholds>>) -> Result<(Vec<ChromThresholds>, BTreeMap<String, Vec<Interval>>)> {
    if !RULES.contains(&rp.rule.as_str()) {
        bail!("unknown blacklist rule {:?}; expected one of {:?}", rp.rule, RULES);
    }
    let thresholds = match thresholds {
        Some(t) => t,
        None => detect_elbow_thresholds(d, n, elbow)?,
    };
    let by_chrom: HashMap<&str, &ChromThresholds> = thresholds.iter().map(|t| (t.chrom.as_str(), t)).collect();
    let mut all_chroms: Vec<String> = d.chroms.clone();
    for c in &n.chroms {
        if !all_chroms.contains(c) {
            all_chroms.push(c.clone());
        }
    }
    let mut merged: BTreeMap<String, Vec<Interval>> = BTreeMap::new();
    for chrom in all_chroms {
        let j = join_chrom(d.get(&chrom), n.get(&chrom));
        let m = j.start.len();
        let mut flagged: Vec<bool> = (0..m).map(|i| !j.density[i].is_finite() || !j.noise[i].is_finite()).collect();
        if let Some(t) = by_chrom.get(chrom.as_str()) {
            let (d_lo, d_hi, n_lo, n_hi) = (t.density_lower.0, t.density_upper.0, t.noise_lower.0, t.noise_upper.0);
            let density_oob = |i: usize| j.density[i] <= d_lo || j.density[i] >= d_hi;
            let noise_oob = |i: usize| j.noise[i] <= n_lo || j.noise[i] >= n_hi;
            match rp.rule.as_str() {
                "noise-high" => (0..m).for_each(|i| flagged[i] |= j.noise[i] >= n_hi),
                "mask" => {}
                "intersection" => (0..m).for_each(|i| flagged[i] |= density_oob(i) && noise_oob(i)),
                "union" => (0..m).for_each(|i| flagged[i] |= density_oob(i) || noise_oob(i)),
                r if DENSITY_RESIDUAL_RULES.contains(&r) => {
                    let finite: Vec<bool> = (0..m).map(|i| j.density[i].is_finite() && j.noise[i].is_finite()).collect();
                    let fi: Vec<usize> = (0..m).filter(|&i| finite[i]).collect();
                    if !fi.is_empty() {
                        let dv: Vec<f64> = fi.iter().map(|&i| j.density[i]).collect();
                        let nv: Vec<f64> = fi.iter().map(|&i| j.noise[i]).collect();
                        let z = tracks::residual_robust_z(&tracks::density_conditioned_residuals(&dv, &nv, rp.density_fit_window));
                        let k = rp.density_residual_k;
                        let gate = if r == "density-residual-gated" { Some(low_tail_gate_by_start(&j.start, &finite, &j.density, rp.density_gate_pct)) } else { None };
                        for (rank, &i) in fi.iter().enumerate() {
                            let sel = match r {
                                "density-residual" => z[rank] >= k,
                                "density-residual-abs" => z[rank].abs() >= k,
                                _ => z[rank] >= k || (z[rank] <= -k && gate.as_ref().unwrap()[rank]),
                            };
                            flagged[i] |= sel;
                        }
                    }
                }
                "density-stratified" => {
                    let fi: Vec<usize> = (0..m).filter(|&i| j.density[i].is_finite() && j.noise[i].is_finite()).collect();
                    if !fi.is_empty() {
                        let dv: Vec<f64> = fi.iter().map(|&i| j.density[i]).collect();
                        let nv: Vec<f64> = fi.iter().map(|&i| j.noise[i]).collect();
                        let th = stratified_noise_thresholds(&dv, &nv, rp.density_strata, elbow.noise_upper_frac, elbow.smooth_sigma, &elbow.noise_transform)?;
                        for (rank, &i) in fi.iter().enumerate() {
                            flagged[i] |= nv[rank] >= th[rank];
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        let iv: Vec<Interval> = (0..m).filter(|&i| flagged[i]).map(|i| Interval { start: j.start[i], end: j.end[i] }).collect();
        if !iv.is_empty() {
            merged.insert(chrom.clone(), merge_intervals(iv));
        }
    }
    Ok((thresholds, merged))
}

/// `filters._low_tail_gate` with bin ids derived from the start coordinates (res = median
/// spacing of the unique starts), over the finite bins in order.
fn low_tail_gate_by_start(starts: &[i64], finite: &[bool], density: &[f64], gate_pct: f64) -> Vec<bool> {
    let mut uniq: Vec<i64> = starts.to_vec();
    uniq.sort();
    uniq.dedup();
    let res = if uniq.len() > 1 {
        let mut diffs: Vec<f64> = uniq.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (tracks::nanmedian(&diffs) as i64).max(1)
    } else {
        1
    };
    let bins: Vec<i64> = starts.iter().map(|s| s / res).collect();
    let unmappable: HashSet<i64> = (0..starts.len()).filter(|&i| !finite[i]).map(|i| bins[i]).collect();
    let fin: Vec<usize> = (0..starts.len()).filter(|&i| finite[i]).collect();
    let floor = if gate_pct > 0.0 {
        let s = tracks::sorted_finite(&fin.iter().map(|&i| density[i]).collect::<Vec<_>>());
        Some(tracks::percentile_sorted(&s, 100.0 * gate_pct.min(1.0)))
    } else {
        None
    };
    fin.iter().map(|&i| (unmappable.contains(&(bins[i] - 1)) || unmappable.contains(&(bins[i] + 1))) || floor.map_or(false, |f| density[i] <= f)).collect()
}

pub fn write_thresholds_tsv(path: &Path, t: &[ChromThresholds]) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, "chrom\tn_bins\tdensity_lower_value\tdensity_lower_pct\tdensity_upper_value\tdensity_upper_pct\tnoise_lower_value\tnoise_lower_pct\tnoise_upper_value\tnoise_upper_pct")?;
    for r in t {
        let g = tracks::fmt_g6;
        writeln!(w, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", r.chrom, r.n_bins, g(r.density_lower.0), g(r.density_lower.1), g(r.density_upper.0), g(r.density_upper.1), g(r.noise_lower.0), g(r.noise_lower.1), g(r.noise_upper.0), g(r.noise_upper.1))?;
    }
    w.flush()?;
    Ok(())
}

pub fn write_bed(path: &Path, merged: &BTreeMap<String, Vec<Interval>>) -> Result<usize> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let mut w = BufWriter::new(File::create(path)?);
    let mut n = 0;
    for (c, iv) in merged {
        for i in iv {
            writeln!(w, "{c}\t{}\t{}", i.start, i.end)?;
            n += 1;
        }
    }
    w.flush()?;
    Ok(n)
}

#[derive(Parser, Debug, Clone)]
#[command(about = "Per-chromosome BED blacklist from elbow detection on the density and noise tracks (jukebox-hic blacklist)")]
pub struct Args {
    /// Output directory; writes elbow_blacklist.bed and elbow_thresholds.tsv
    #[arg(long = "out_dir")]
    pub out_dir: PathBuf,
    #[arg(long = "density_bedgraph")]
    pub density_bedgraph: PathBuf,
    #[arg(long = "noise_bedgraph")]
    pub noise_bedgraph: PathBuf,
    /// none | sqrt | cbrt | log1p
    #[arg(long = "density_transform", default_value = "none")]
    pub density_transform: String,
    #[arg(long = "noise_transform", default_value = "sqrt")]
    pub noise_transform: String,
    #[arg(long = "density_upper_frac", default_value_t = 0.01)]
    pub density_upper_frac: f64,
    #[arg(long = "density_lower_frac", default_value_t = 0.01)]
    pub density_lower_frac: f64,
    #[arg(long = "noise_upper_frac", default_value_t = 0.10)]
    pub noise_upper_frac: f64,
    #[arg(long = "noise_lower_frac", default_value_t = 0.01)]
    pub noise_lower_frac: f64,
    #[arg(long = "elbow_smooth_sigma", default_value_t = 10.0)]
    pub elbow_smooth_sigma: f64,
    #[arg(long = "density_strata", default_value_t = 5)]
    pub density_strata: usize,
    #[arg(long = "density_fit_window", default_value_t = 0)]
    pub density_fit_window: usize,
    #[arg(long = "density_residual_k", default_value_t = 4.0)]
    pub density_residual_k: f64,
    #[arg(long = "density_gate_pct", default_value_t = 0.0)]
    pub density_gate_pct: f64,
    /// noise-high | density-residual | density-residual-abs | density-residual-gated | union | intersection | mask | density-stratified
    /// (default: union, or intersection with --require_both_metrics)
    #[arg(long)]
    pub rule: Option<String>,
    #[arg(long = "require_both_metrics", default_value_t = false)]
    pub require_both_metrics: bool,
    /// Output file prefix inside out_dir (default "elbow")
    #[arg(long, default_value = "elbow")]
    pub prefix: String,
}

impl Args {
    pub fn elbow(&self) -> ElbowParams {
        ElbowParams { smooth_sigma: self.elbow_smooth_sigma, density_upper_frac: self.density_upper_frac, density_lower_frac: self.density_lower_frac, noise_upper_frac: self.noise_upper_frac, noise_lower_frac: self.noise_lower_frac, density_transform: self.density_transform.clone(), noise_transform: self.noise_transform.clone() }
    }
    pub fn rule_params(&self) -> RuleParams {
        let rule = self.rule.clone().unwrap_or_else(|| if self.require_both_metrics { "intersection".into() } else { "union".into() });
        RuleParams { rule, density_strata: self.density_strata, density_fit_window: self.density_fit_window, density_residual_k: self.density_residual_k, density_gate_pct: self.density_gate_pct }
    }
}

pub fn run(a: Args) -> Result<()> {
    fs::create_dir_all(&a.out_dir)?;
    let d = tracks::load_bedgraph(&a.density_bedgraph)?;
    let n = tracks::load_bedgraph(&a.noise_bedgraph)?;
    let (thresholds, merged) = build_blacklist(&d, &n, &a.elbow(), &a.rule_params(), None)?;
    let bed = a.out_dir.join(format!("{}_blacklist.bed", a.prefix));
    let tsv = a.out_dir.join(format!("{}_thresholds.tsv", a.prefix));
    let k = write_bed(&bed, &merged)?;
    write_thresholds_tsv(&tsv, &thresholds)?;
    let total: i64 = merged.values().flatten().map(|i| i.end - i.start).sum();
    eprintln!("[sonar blacklist] rule {}: {} intervals ({:.2} Mb) on {} chromosomes -> {}", a.rule_params().rule, k, total as f64 / 1e6, merged.len(), bed.display());
    eprintln!("[sonar blacklist] thresholds for {} chromosomes -> {}", thresholds.len(), tsv.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kneedle_finds_the_knee_of_a_hockey_stick() {
        // flat then steep: the knee is where the slope changes
        let v: Vec<f64> = (0..400).map(|i| if i < 300 { i as f64 * 0.01 } else { 3.0 + (i - 300) as f64 * 0.5 }).collect();
        let k = kneedle(&v, 1.0, "none").unwrap();
        assert!((295..=305).contains(&k), "knee at {k}");
        assert_eq!(kneedle(&[1.0; 50], 10.0, "none").unwrap(), 49, "flat curve → last index");
        // upper elbow searches the top 40 % only; lower elbow the bottom 30 %
        let hi = detect_upper_elbow(&v, 0.40, 1.0, "none").unwrap();
        assert!((295..=305).contains(&hi), "{hi}");
        let lo = detect_lower_elbow(&v, 0.30, 1.0, "none").unwrap();
        assert!(lo < 120);
    }

    #[test]
    fn transforms() {
        assert_eq!(apply_transform(&[4.0, -1.0], "sqrt").unwrap(), vec![2.0, 0.0]);
        assert_eq!(apply_transform(&[8.0], "cbrt").unwrap(), vec![2.0]);
        assert!((apply_transform(&[0.0], "log1p").unwrap()[0]).abs() < 1e-12);
        assert!(apply_transform(&[1.0], "bogus").is_err());
    }

    #[test]
    fn merge_collapses_touching_and_overlapping() {
        let iv = vec![Interval { start: 30, end: 40 }, Interval { start: 0, end: 10 }, Interval { start: 10, end: 20 }, Interval { start: 15, end: 18 }, Interval { start: 50, end: 60 }];
        let m = merge_intervals(iv);
        assert_eq!(m, vec![Interval { start: 0, end: 20 }, Interval { start: 30, end: 40 }, Interval { start: 50, end: 60 }]);
    }

    #[test]
    fn stratified_split_matches_array_split_sizes() {
        // 103 bins into 5 strata: sizes 21,21,21,20,20 — every stratum >= 30? no: all fall back to global.
        let d: Vec<f64> = (0..103).map(|i| i as f64).collect();
        let n: Vec<f64> = (0..103).map(|i| (i as f64 * 0.37).sin().abs() + 0.1).collect();
        let t = stratified_noise_thresholds(&d, &n, 5, 0.10, 10.0, "sqrt").unwrap();
        assert!(t.iter().all(|v| (v - t[0]).abs() < 1e-12), "small strata use the global fallback");
        // 500 bins: strata of 100, each with its own elbow
        let d: Vec<f64> = (0..500).map(|i| i as f64).collect();
        let n: Vec<f64> = (0..500).map(|i| (i as f64 * 0.37).sin().abs() + 0.001 * i as f64).collect();
        let t = stratified_noise_thresholds(&d, &n, 5, 0.10, 10.0, "sqrt").unwrap();
        assert!(t[0] < t[499], "higher-density strata (noisier here) get a higher cutoff");
    }

    #[test]
    fn union_rule_flags_tails_and_masks_nan() {
        use crate::tracks::{BedGraph, Bin};
        let mut d = BedGraph::default();
        let mut n = BedGraph::default();
        d.chroms.push("chr1".into());
        n.chroms.push("chr1".into());
        let mut db = Vec::new();
        let mut nb = Vec::new();
        for i in 0..1000i64 {
            let dens = if i == 500 { f64::NAN } else { 100.0 + (i % 97) as f64 };
            let noise = if i == 10 { 1e6 } else { 1.0 + ((i * 31) % 89) as f64 / 10.0 };
            db.push(Bin { start: i * 10, end: i * 10 + 10, value: dens });
            nb.push(Bin { start: i * 10, end: i * 10 + 10, value: noise });
        }
        d.bins.insert("chr1".into(), db);
        n.bins.insert("chr1".into(), nb);
        let rp = RuleParams { rule: "union".into(), density_strata: 5, density_fit_window: 0, density_residual_k: 4.0, density_gate_pct: 0.0 };
        let (t, m) = build_blacklist(&d, &n, &ElbowParams::default(), &rp, None).unwrap();
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].n_bins, 999);
        let iv = &m["chr1"];
        assert!(iv.iter().any(|i| i.start <= 5000 && i.end >= 5010), "the NaN bin is masked");
        assert!(iv.iter().any(|i| i.start <= 100 && i.end >= 110), "the noise spike is flagged");
        let rp2 = RuleParams { rule: "mask".into(), ..rp.clone() };
        let (_, m2) = build_blacklist(&d, &n, &ElbowParams::default(), &rp2, None).unwrap();
        assert_eq!(m2["chr1"], vec![Interval { start: 5000, end: 5010 }]);
        assert!(build_blacklist(&d, &n, &ElbowParams::default(), &RuleParams { rule: "nope".into(), ..rp }, None).is_err());
    }
}
