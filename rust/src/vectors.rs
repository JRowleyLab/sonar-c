//! Normalization vectors — port of `jukebox_hic.hic_norm` (`bias_from_noise`,
//! `bias_from_gradient`, `depth_adaptive_exponent`, `smooth_track`, `sanitize_weights`,
//! `_blocks_for_resolution`, `add_norms_to_hic`) and of the legacy
//! `noise_to_weights.build_bias_vectors_from_bedgraphs` / `reference.
//! process_normalization_vectors_jukebox` residual-root path.
//!
//! Two subcommands share this module:
//!   `sonar add-norm`      build vector blocks from a noise directory and (optionally)
//!                         append them to a copy of the .hic with juicer_tools `addNorm`
//!   `sonar bias-vectors`  the legacy residual-root vector from a `subsample_summary.tsv`

use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::noise;
use crate::tracks::{self, Bin};

pub const MIN_USABLE_WEIGHT: f64 = 1e-8;
pub const NORMAL_IQR: f64 = 1.349;
/// `auto` exponent: a monotone saturating ramp in log10(median density),
/// gated off below AUTO_MIN_DENSITY.
///
/// The previous rule was a Gaussian peaked at ~400 contacts/bin, so the
/// correction fell away again on deep maps. Measured against a fixed loop set
/// across a 400x depth ladder, loop contrast rises monotonically with e at
/// every depth -- there is no depth at which backing off helps -- so the shape
/// is now non-decreasing: 0 below the gate, rising through the ramp, and
/// saturating at AUTO_MAX_EXPONENT where the noise track is well determined.
pub const AUTO_MAX_EXPONENT: f64 = 1.0;
/// density at which the ramp is at half of AUTO_MAX_EXPONENT (10^2.7 ~ 500/bin)
pub const AUTO_LOG_DENSITY_CENTRE: f64 = 2.7;
pub const AUTO_LOG_DENSITY_WIDTH: f64 = 0.35;
/// below this the noise estimate is itself noise, so do not correct at all
pub const AUTO_MIN_DENSITY: f64 = 100.0;
pub const AUTO_GATE_WIDTH: f64 = 0.08;
pub const SCHEMES: [&str; 3] = ["power", "residual-root", "gradient"];
/// `--base_norm auto`: the balancing to compose on, best first. A .hic stores
/// KR and/or SCALE (the modern replacement) and VC (vanilla coverage); "ICE"
/// is the cooler world's name for the same iterative balancing KR/SCALE do, so
/// it is not a vector name here.
pub const BASE_NORM_CANDIDATES: [&str; 3] = ["KR", "SCALE", "VC"];

/// The one rule for "which balancing does this map carry": the first candidate
/// present. `add-norm`, `loops` and `meta` all resolve `auto` through here.
pub fn pick_base_norm(available: &[String]) -> Option<String> {
    BASE_NORM_CANDIDATES.iter().find(|c| available.iter().any(|n| n == *c)).map(|c| c.to_string())
}

/// One normalization to build (upstream's `spec` dict).
#[derive(Debug, Clone)]
pub struct Spec {
    pub name: String,
    pub scheme: String,
    /// `None` = preset `auto`: chosen per resolution from the density track
    pub exponent: Option<f64>,
    pub scale: String,
    pub squash: String,
    pub smooth: usize,
    pub smooth_bp: Option<i64>,
    pub max_log2_fold: Option<f64>,
    pub base_norm: Option<String>,
    /// residual-root parameters
    pub alpha: f64,
    pub p: f64,
    pub ebr: f64,
    /// gradient parameters
    pub fit_window: usize,
    pub gate_k: f64,
    pub gate_pct: f64,
}

impl Default for Spec {
    fn default() -> Self {
        Spec {
            name: "SONAR".into(),
            scheme: "power".into(),
            exponent: Some(1.0),
            // iqr + tanh, matching ensemble::anchor_weights, so a vector built
            // with the defaults is the same transform the loop caller reasons
            // about. Without them the log-ratio is in raw decades and the tails
            // are bounded only by max_log2_fold instead of saturating.
            scale: "iqr".into(),
            squash: "tanh".into(),
            smooth: 1,
            smooth_bp: None,
            max_log2_fold: Some(3.0),
            // compose on the map's own balancing by default: the SONAR bias is
            // a noise reweighting, not a replacement for coverage correction
            base_norm: Some("auto".into()),
            alpha: 0.5,
            p: 2.0,
            ebr: 0.05,
            fit_window: 0,
            gate_k: 4.0,
            gate_pct: 0.0,
        }
    }
}

/// `hic_norm.PRESETS`.
pub fn preset(name: &str) -> Option<Spec> {
    // scale/squash now come from Spec::default(); the presets differ only in
    // name and exponent.
    let base = Spec { scheme: "power".into(), ..Spec::default() };
    match name {
        "low" => Some(Spec { name: "SONAR_LOW".into(), exponent: Some(0.25), ..base }),
        "medium" => Some(Spec { name: "SONAR_MEDIUM".into(), exponent: Some(0.5), ..base }),
        "high" => Some(Spec { name: "SONAR_HIGH".into(), exponent: Some(1.0), ..base }),
        // the default. Its name is distinct from every fixed-exponent one, so a
        // map can carry the adaptive vector and the whole series at once.
        "auto" => Some(Spec { name: "SONAR_ADAPTIVE".into(), exponent: None, ..base }),
        _ => None,
    }
}

/// `hic_norm.smooth_window_bins`: a bp window as an odd bin count (>= 1).
pub fn smooth_window_bins(smooth_bp: i64, resolution: i32) -> usize {
    if smooth_bp <= 0 {
        return 1;
    }
    let raw = smooth_bp as f64 / resolution as f64;
    if raw <= 1.0 {
        return 1;
    }
    let k = (((raw - 1.0) / 2.0).round() as i64) * 2 + 1;
    k.max(1) as usize
}

/// `hic_norm.depth_adaptive_exponent`.
pub fn depth_adaptive_exponent(density: &[f64]) -> f64 {
    let d: Vec<f64> = density.iter().cloned().filter(|v| v.is_finite() && *v > 0.0).collect();
    if d.is_empty() {
        return 0.0;
    }
    let med = tracks::nanmedian(&d);
    if !med.is_finite() || med <= 0.0 {
        return 0.0;
    }
    let x = med.log10();
    // monotone ramp, then the low-density gate
    let ramp = AUTO_MAX_EXPONENT / (1.0 + (-(x - AUTO_LOG_DENSITY_CENTRE) / AUTO_LOG_DENSITY_WIDTH).exp());
    let gate = 1.0 / (1.0 + (-(x - AUTO_MIN_DENSITY.log10()) / AUTO_GATE_WIDTH).exp());
    (ramp * gate).clamp(0.0, 1.0)
}

fn clamp_log10(log_bias: &mut [f64], max_log2_fold: Option<f64>) {
    if let Some(m) = max_log2_fold.filter(|m| m.is_finite() && *m > 0.0) {
        let lim = m * 2f64.log10();
        for v in log_bias.iter_mut() {
            if v.is_finite() {
                *v = v.clamp(-lim, lim);
            }
        }
    }
}

/// `hic_norm.bias_from_noise` for the `power` scheme (the `residual-root` branch is
/// [`residual_root`]).
pub fn bias_from_noise(noise_track: &[f64], spec: &Spec) -> Result<Vec<f64>> {
    let track = if spec.smooth > 1 { tracks::running_median(noise_track, spec.smooth) } else { noise_track.to_vec() };
    let bad: Vec<bool> = track.iter().map(|v| !v.is_finite() || *v <= 0.0).collect();
    let good: Vec<f64> = track.iter().zip(&bad).filter(|(_, b)| !**b).map(|(v, _)| *v).collect();
    if good.is_empty() {
        return Ok(vec![f64::NAN; track.len()]);
    }
    let med = tracks::nanmedian(&good);
    if !med.is_finite() || med <= 0.0 {
        return Ok(vec![f64::NAN; track.len()]);
    }
    let mut log_ratio: Vec<f64> = track.iter().zip(&bad).map(|(v, b)| if *b { 0.0 } else { (v / med).log10() }).collect();
    match spec.scale.as_str() {
        "iqr" => {
            let s = tracks::sorted_finite(&log_ratio.iter().zip(&bad).filter(|(_, b)| !**b).map(|(v, _)| *v).collect::<Vec<_>>());
            let iqr = tracks::percentile_sorted(&s, 75.0) - tracks::percentile_sorted(&s, 25.0);
            if iqr.is_finite() && iqr > 0.0 {
                log_ratio.iter_mut().for_each(|v| *v /= iqr);
            }
        }
        "none" => {}
        other => bail!("unknown scale {other:?}; expected 'none' or 'iqr'"),
    }
    match spec.squash.as_str() {
        "tanh" => log_ratio.iter_mut().for_each(|v| *v = v.tanh()),
        "none" => {}
        other => bail!("unknown squash {other:?}; expected 'none' or 'tanh'"),
    }
    let e = spec.exponent.unwrap_or(1.0);
    let mut log_bias: Vec<f64> = log_ratio.iter().map(|v| e * v).collect();
    clamp_log10(&mut log_bias, spec.max_log2_fold);
    Ok(log_bias.iter().zip(&bad).map(|(v, b)| if *b { f64::NAN } else { 10f64.powf(*v) }).collect())
}

/// `hic_norm.bias_from_gradient`: L = tanh(z / 1.349), log10 B = e·L, clamped; NaN where z is not finite.
pub fn bias_from_gradient(z: &[f64], exponent: f64, max_log2_fold: Option<f64>) -> Vec<f64> {
    let mut log_bias: Vec<f64> = z.iter().map(|v| if v.is_finite() { exponent * (v / NORMAL_IQR).tanh() } else { 0.0 }).collect();
    clamp_log10(&mut log_bias, max_log2_fold);
    z.iter().zip(&log_bias).map(|(zv, lb)| if zv.is_finite() { 10f64.powf(*lb) } else { f64::NAN }).collect()
}

/// `reference.process_normalization_vectors_jukebox`: Gaussian-smoothed log10 noise (σ = 1 + EBR,
/// NaN filled with the median), residual against `pred_log_n`, re-anchored at its median,
/// signed |ε|^(1/p)·α, clamped, mean-centred in log space; NaN where the input was.
pub fn residual_root(noise_track: &[f64], pred_log_n: f64, ebr: f64, p: f64, alpha: f64, max_log2_fold: Option<f64>) -> Vec<f64> {
    let n = noise_track.len();
    let is_nan: Vec<bool> = noise_track.iter().map(|v| !v.is_finite()).collect();
    let mut median = tracks::nanmedian(noise_track);
    if !median.is_finite() {
        median = 0.0;
    }
    let clean: Vec<f64> = noise_track.iter().zip(&is_nan).map(|(v, b)| if *b { median } else { *v }).collect();
    let smoothed = tracks::gaussian_filter1d(&clean, 1.0 + ebr);
    let mut residual: Vec<f64> = smoothed.iter().map(|v| v.max(1e-12).log10() - pred_log_n).collect();
    let valid: Vec<f64> = residual.iter().zip(&is_nan).filter(|(_, b)| !**b).map(|(v, _)| *v).collect();
    if !valid.is_empty() {
        let anchor = tracks::nanmedian(&valid);
        if anchor.is_finite() {
            residual.iter_mut().for_each(|v| *v -= anchor);
        }
    }
    let mut compressed: Vec<f64> = residual.iter().map(|r| r.signum() * r.abs().powf(1.0 / p) * alpha).collect();
    // np.sign(0) = 0 → 0 * anything = 0; signum(0.0) = 1 in Rust, so fix exact zeros
    for (c, r) in compressed.iter_mut().zip(&residual) {
        if *r == 0.0 {
            *c = 0.0;
        }
    }
    clamp_log10(&mut compressed, max_log2_fold);
    // _center_log_bias: subtract the mean over valid entries
    let vals: Vec<f64> = compressed.iter().zip(&is_nan).filter(|(_, b)| !**b).map(|(v, _)| *v).collect();
    if !vals.is_empty() {
        let shift = vals.iter().sum::<f64>() / vals.len() as f64;
        if shift.is_finite() {
            for (c, b) in compressed.iter_mut().zip(&is_nan) {
                if !*b {
                    *c -= shift;
                }
            }
        }
    }
    (0..n).map(|i| if is_nan[i] { f64::NAN } else { 10f64.powf(compressed[i]) }).collect()
}

/// `hic_norm.sanitize_weights`: non-finite, non-positive or sub-1e-8 weights → NaN.
pub fn sanitize_weights(w: &mut [f64]) {
    for v in w.iter_mut() {
        if !v.is_finite() || *v <= 0.0 || *v < MIN_USABLE_WEIGHT {
            *v = f64::NAN;
        }
    }
}

/// Where a base normalization comes from when composing (`--base_norm`).
pub trait NormSource {
    /// `None` when the file has no such vector for that chromosome (→ masked block, as upstream).
    fn base_norm(&self, chrom: &str, res: i32, name: &str) -> Option<Vec<f64>>;
}

pub struct NoBase;
impl NormSource for NoBase {
    fn base_norm(&self, _: &str, _: i32, _: &str) -> Option<Vec<f64>> {
        None
    }
}

/// One `vector NAME CHROM RES BP` block.
#[derive(Debug, Clone)]
pub struct Block {
    pub name: String,
    pub chrom: String,
    pub res: i32,
    pub weights: Vec<f64>,
}

impl Block {
    pub fn write<W: Write>(&self, out: &mut W, nan_token: &str) -> Result<()> {
        writeln!(out, "vector {} {} {} BP", self.name, self.chrom, self.res)?;
        for v in &self.weights {
            if v.is_nan() {
                writeln!(out, "{nan_token}")?;
            } else {
                writeln!(out, "{}", tracks::py_repr(*v))?;
            }
        }
        Ok(())
    }
}

/// Load `{res}.bedgraph` (and `_density` for the gradient scheme) from a noise directory.
fn noise_paths(noise_dir: &Path, res: i32) -> (PathBuf, PathBuf) {
    (noise_dir.join(format!("{res}.bedgraph")), noise_dir.join(format!("{res}_density.bedgraph")))
}

/// `hic_norm._blocks_for_resolution`: one block per non-decoy chromosome of the noise track.
pub fn blocks_for_resolution(
    noise_bedgraph: &Path,
    res: i32,
    spec: &Spec,
    chrom_sizes: &HashMap<String, i64>,
    skip_decoys: bool,
    base: &dyn NormSource,
    log: &mut dyn FnMut(&str),
) -> Result<Vec<Block>> {
    let bg = tracks::load_bedgraph(noise_bedgraph)?;
    let dens = if spec.scheme == "gradient" {
        let dpath = PathBuf::from(noise_bedgraph.to_string_lossy().replace(".bedgraph", "_density.bedgraph"));
        if !dpath.is_file() {
            bail!("scheme 'gradient' needs {} next to {}", dpath.file_name().unwrap().to_string_lossy(), noise_bedgraph.display());
        }
        Some(tracks::load_bedgraph(&dpath)?)
    } else {
        None
    };
    let exponent = spec.exponent.unwrap_or(1.0);
    let mut chroms = bg.chroms.clone();
    chroms.sort(); // pandas groupby(sort=True): lexicographic
    let mut out = Vec::new();
    for chrom in chroms {
        if skip_decoys && tracks::is_decoy_chrom(&chrom) {
            continue;
        }
        let chrom_len = chrom_sizes.get(&chrom).cloned();
        let group = match tracks::validate_grid(bg.get(&chrom).unwrap(), res as i64, chrom_len) {
            Ok(g) => g,
            Err(e) => {
                log(&format!("[WARN] {chrom} @ {res}: skipping — {e}"));
                continue;
            }
        };
        let mut track = tracks::reindex_to_full_grid(&group, res as i64, chrom_len);
        if track.is_empty() {
            continue;
        }
        let mut bias = if spec.scheme == "gradient" {
            let dbg = dens.as_ref().unwrap();
            let dgroup: Vec<Bin> = dbg.get(&chrom).cloned().unwrap_or_default();
            let mut d = if dgroup.is_empty() { vec![f64::NAN; track.len()] } else { tracks::reindex_to_full_grid(&dgroup, res as i64, chrom_len) };
            let n_bins = d.len().max(track.len());
            d.resize(n_bins, f64::NAN);
            track.resize(n_bins, f64::NAN);
            let g = noise::gradient_table(&d, &track, spec.fit_window, spec.gate_k, spec.gate_pct);
            let z = g.z_for_weights();
            bias_from_gradient(&z, exponent, spec.max_log2_fold)
        } else if spec.scheme == "residual-root" {
            residual_root(&track, 0.0, spec.ebr, spec.p, spec.alpha, spec.max_log2_fold)
        } else if spec.scheme == "power" {
            bias_from_noise(&track, &Spec { exponent: Some(exponent), ..spec.clone() })?
        } else {
            bail!("unknown scheme {:?}; expected one of {:?}", spec.scheme, SCHEMES);
        };
        if let Some(bn) = spec.base_norm.as_ref().filter(|b| !b.eq_ignore_ascii_case("NONE")) {
            // "auto": take the first balancing the map actually carries. Named
            // explicitly: use that one, and mask if it is missing rather than
            // silently falling back to something the caller did not ask for.
            let picked: Option<(String, Vec<f64>)> = if bn.eq_ignore_ascii_case("auto") {
                BASE_NORM_CANDIDATES.iter().find_map(|c| {
                    base.base_norm(&chrom, res, c).map(|v| ((*c).to_string(), v))
                })
            } else {
                let up = bn.to_uppercase();
                base.base_norm(&chrom, res, &up).map(|v| (up, v))
            };
            match picked {
                None => {
                    log(&format!(
                        "[INFO] {chrom} @ {res}: no {} vector — emitting masked block",
                        if bn.eq_ignore_ascii_case("auto") {
                            BASE_NORM_CANDIDATES.join("/")
                        } else { bn.to_uppercase() }
                    ));
                    bias = vec![f64::NAN; bias.len()];
                }
                Some((used, b)) => {
                    if bn.eq_ignore_ascii_case("auto") && used != BASE_NORM_CANDIDATES[0] {
                        log(&format!("[INFO] {chrom} @ {res}: composing on {used} ({} absent)",
                                     BASE_NORM_CANDIDATES[0]));
                    }
                    let k = b.len().min(bias.len());
                    let mut composed = vec![f64::NAN; bias.len()];
                    for i in 0..k {
                        composed[i] = b[i] * bias[i];
                    }
                    bias = composed;
                }
            }
        }
        sanitize_weights(&mut bias);
        out.push(Block { name: spec.name.clone(), chrom, res, weights: bias });
    }
    Ok(out)
}

/// Detect `{res}.bedgraph` files in a noise directory (sorted).
pub fn detect_resolutions(noise_dir: &Path) -> Result<Vec<i32>> {
    let mut v = Vec::new();
    for e in fs::read_dir(noise_dir).with_context(|| format!("reading {}", noise_dir.display()))? {
        let p = e?.path();
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        if (ext == "bedgraph" || ext == "bg") && stem.chars().all(|c| c.is_ascii_digit()) && !stem.is_empty() {
            v.push(stem.parse()?);
        }
    }
    v.sort();
    v.dedup();
    Ok(v)
}

/// `hic_norm.add_norms_to_hic` up to (not including) the juicer call: every block for every spec.
pub fn build_blocks(
    noise_dir: &Path,
    specs: &[Spec],
    resolutions: Option<&[i32]>,
    chrom_sizes: &HashMap<String, i64>,
    skip_decoys: bool,
    base: &dyn NormSource,
    log: &mut dyn FnMut(&str),
) -> Result<Vec<Block>> {
    if specs.is_empty() {
        bail!("no normalization specs given");
    }
    let mut names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    if names.iter().any(|n| n.is_empty()) {
        bail!("every spec needs a 'name'");
    }
    let all = names.clone();
    names.sort();
    names.dedup();
    if names.len() != all.len() {
        bail!("duplicate normalization names: {all:?}");
    }
    let resolutions: Vec<i32> = match resolutions {
        Some(r) if !r.is_empty() => r.to_vec(),
        _ => detect_resolutions(noise_dir)?,
    };
    if resolutions.is_empty() {
        bail!("no {{res}}.bedgraph tracks found in {}", noise_dir.display());
    }
    let mut blocks = Vec::new();
    for spec in specs {
        log(&format!(
            "building '{}'{}",
            spec.name,
            spec.base_norm.as_ref().map(|b| format!(" composed on {b}")).unwrap_or_default()
        ));
        let n_before = blocks.len();
        for &res in &resolutions {
            let (path, dpath) = noise_paths(noise_dir, res);
            if !path.is_file() {
                log(&format!("[WARN] no noise track for {res} bp — skipping that resolution"));
                continue;
            }
            let mut sp = spec.clone();
            if let Some(bp) = spec.smooth_bp {
                sp.smooth = smooth_window_bins(bp, res);
                log(&format!("  {res:>8} bp: smoothing window {bp} bp -> {} bins", sp.smooth));
            }
            if spec.exponent.is_none() {
                if !dpath.is_file() {
                    bail!("preset 'auto' needs {res}_density.bedgraph in {}", noise_dir.display());
                }
                let d = tracks::load_bedgraph(&dpath)?;
                let dens: Vec<f64> = d.chroms.iter().flat_map(|c| d.get(c).unwrap().iter().map(|b| b.value)).collect();
                let e = depth_adaptive_exponent(&dens);
                log(&format!("  {res:>8} bp: auto exponent {e:.3} (median density {:.0})", tracks::nanmedian(&dens)));
                sp.exponent = Some(e);
            }
            let got = blocks_for_resolution(&path, res, &sp, chrom_sizes, skip_decoys, base, log)?;
            log(&format!("  {res:>8} bp: {} chromosome blocks", got.len()));
            blocks.extend(got);
        }
        if blocks.len() == n_before {
            bail!("no vector blocks were produced for '{}'", spec.name);
        }
    }
    Ok(blocks)
}

pub fn write_vector_file(path: &Path, blocks: &[Block], nan_token: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut w = BufWriter::new(File::create(path)?);
    for b in blocks {
        b.write(&mut w, nan_token)?;
    }
    w.flush()?;
    Ok(())
}

/// `juicer_tools addNorm <out.hic> <vector>` on a fresh copy of the input.
pub fn juicer_add_norm(hic: &Path, out: &Path, juicer_tools: &Path, vector: &Path, java: &str, java_mem: &str, overwrite: bool, log: &mut dyn FnMut(&str)) -> Result<()> {
    if !hic.is_file() {
        bail!("{} not found", hic.display());
    }
    if !juicer_tools.is_file() {
        bail!("juicer_tools jar not found: {}", juicer_tools.display());
    }
    if fs::canonicalize(hic).ok() == fs::canonicalize(out).ok() {
        bail!("refusing to write the normalization into the input file");
    }
    if out.exists() && !overwrite {
        bail!("{} exists; pass --overwrite to replace it", out.display());
    }
    log(&format!("copying {} -> {}", hic.display(), out.display()));
    if let Some(p) = out.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    fs::copy(hic, out)?;
    let cmd = [java.to_string(), format!("-Xmx{java_mem}"), "-jar".into(), juicer_tools.to_string_lossy().into(), "addNorm".into(), out.to_string_lossy().into(), vector.to_string_lossy().into()];
    log(&format!("  {}", cmd.join(" ")));
    let output = std::process::Command::new(&cmd[0]).args(&cmd[1..]).output().with_context(|| format!("running {}", cmd[0]))?;
    if !output.status.success() {
        let so = String::from_utf8_lossy(&output.stdout);
        let se = String::from_utf8_lossy(&output.stderr);
        bail!("juicer_tools addNorm failed ({}):\n{}\n{}", output.status, &so[so.len().saturating_sub(2000)..], &se[se.len().saturating_sub(2000)..]);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// legacy `bias-vectors`: residual-root against sample-noise's per-chromosome model
// ---------------------------------------------------------------------------

/// `noise_to_weights._load_zmap_summary`: per-chromosome EBR and pred_log_N at ratio 1.0.
/// Reads both upstream's `subsample_summary.tsv` and `sonar norm`'s `{res}_subsample_summary.tsv`.
pub fn load_zmap_summary(path: &Path) -> Result<HashMap<String, (Option<f64>, Option<f64>)>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let Some(header) = lines.next() else { return Ok(HashMap::new()) };
    let cols: Vec<&str> = header.split('\t').collect();
    let idx = |name: &str| cols.iter().position(|c| *c == name);
    let (ic, ir, ie, ip) = (idx("chrom"), idx("ratio"), idx("mean_empty_bin_ratio"), idx("pred_log_N"));
    let ic = ic.ok_or_else(|| anyhow!("{}: no 'chrom' column", path.display()))?;
    let mut m = HashMap::new();
    for l in lines {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() <= ic {
            continue;
        }
        if let Some(r) = ir {
            if f.get(r).map(|v| tracks::parse_float_coerce(v)) != Some(1.0) {
                continue;
            }
        }
        let g = |i: Option<usize>| i.and_then(|i| f.get(i)).map(|v| tracks::parse_float_coerce(v)).filter(|v| v.is_finite());
        m.insert(f[ic].to_string(), (g(ie), g(ip)));
    }
    Ok(m)
}

#[derive(Parser, Debug, Clone)]
#[command(about = "Legacy residual-root bias vectors from a noise track and a sample-noise summary (jukebox-hic bias-vectors)")]
pub struct BiasVectorsArgs {
    /// Directory holding {res}.bedgraph (a `sonar norm` output directory)
    #[arg(long = "noise_dir")]
    pub noise_dir: PathBuf,
    /// Resolution in bp (auto-detected when the directory holds exactly one)
    #[arg(long)]
    pub res: Option<i32>,
    /// Output directory; writes {res}.juicervector
    #[arg(long = "out_dir")]
    pub out_dir: PathBuf,
    /// subsample_summary.tsv from jukebox-hic sample-noise, or {res}_subsample_summary.tsv from `sonar norm`
    #[arg(long = "zmap_summary")]
    pub zmap_summary: PathBuf,
    #[arg(long = "chrom_sizes")]
    pub chrom_sizes: Option<String>,
    /// Token written for unusable bins: nan (default) or 0
    #[arg(long = "nan_fill", default_value = "nan")]
    pub nan_fill: String,
    #[arg(long = "include_decoys", default_value_t = false)]
    pub include_decoys: bool,
    #[arg(long, default_value_t = 0.5)]
    pub alpha: f64,
    #[arg(long = "p_factor", default_value_t = 2.0)]
    pub p_factor: f64,
    /// Clamp weights to ±this many log2 units (0 = no clamp)
    #[arg(long = "max_log2_fold", default_value_t = 3.0)]
    pub max_log2_fold: f64,
    /// Vector name written in the block headers
    #[arg(long, default_value = "SONAR")]
    pub name: String,
}

pub fn run_bias_vectors(a: BiasVectorsArgs) -> Result<()> {
    let res = match a.res {
        Some(r) => r,
        None => {
            let d = detect_resolutions(&a.noise_dir)?;
            match d.len() {
                0 => bail!("No {{res}}.bedgraph files found in {}. Use --res.", a.noise_dir.display()),
                1 => d[0],
                _ => bail!("Multiple resolutions found in {}: {d:?}. Use --res.", a.noise_dir.display()),
            }
        }
    };
    if !a.zmap_summary.is_file() {
        bail!("--zmap_summary file not found: {}", a.zmap_summary.display());
    }
    let (path, _) = noise_paths(&a.noise_dir, res);
    let bg = tracks::load_bedgraph(&path)?;
    let sizes = tracks::load_chrom_sizes(a.chrom_sizes.as_deref())?;
    let zmap = load_zmap_summary(&a.zmap_summary)?;
    fs::create_dir_all(&a.out_dir)?;
    let out_path = a.out_dir.join(format!("{res}.juicervector"));
    let max_fold = if a.max_log2_fold > 0.0 { Some(a.max_log2_fold) } else { None };
    let nan_token = if a.nan_fill == "nan" { "NaN" } else { "0.0" };
    let mut chroms = bg.chroms.clone();
    chroms.sort();
    let mut blocks = Vec::new();
    for chrom in chroms {
        if !a.include_decoys && tracks::is_decoy_chrom(&chrom) {
            continue;
        }
        let chrom_len = sizes.get(&chrom).cloned();
        let group = match tracks::validate_grid(bg.get(&chrom).unwrap(), res as i64, chrom_len) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[WARN] {chrom}: skipping — {e}");
                continue;
            }
        };
        let track = tracks::reindex_to_full_grid(&group, res as i64, chrom_len);
        if track.is_empty() {
            eprintln!("[WARN] {chrom}: no bins after grid projection — skipping");
            continue;
        }
        let (ebr, pred) = zmap.get(&chrom).cloned().unwrap_or((None, None));
        let Some(pred_log_n) = pred else {
            eprintln!("[WARN] {chrom}: pred_log_N missing from zmap_summary — skipping");
            continue;
        };
        let bias = residual_root(&track, pred_log_n, ebr.unwrap_or(0.0), a.p_factor, a.alpha, max_fold);
        blocks.push(Block { name: a.name.clone(), chrom, res, weights: bias });
    }
    write_vector_file(&out_path, &blocks, nan_token)?;
    eprintln!("[sonar bias-vectors] {} blocks -> {}", blocks.len(), out_path.display());
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonar add-norm`
// ---------------------------------------------------------------------------

#[derive(Parser, Debug, Clone)]
#[command(about = "Build SONAR normalization vectors from noise tracks and add them to a copy of a .hic (jukebox-hic add-norm)")]
pub struct AddNormArgs {
    /// Input .hic (never modified). With --base_norm the base vectors are read from here (.hic or .cool).
    #[arg(long)]
    pub hic: PathBuf,
    /// Output .hic — a copy that receives the normalization (omit to only write the vector file)
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// juicer_tools jar (1.22.01 preserves .hic v8; needed only when --out is given)
    #[arg(long = "juicer_tools")]
    pub juicer_tools: Option<PathBuf>,
    /// Directory with {res}.bedgraph (+ {res}_density.bedgraph) from `sonar norm`.
    /// Omit it and the tracks are built here from --hic, for the resolutions
    /// given by --res.
    #[arg(long = "noise_dir")]
    pub noise_dir: Option<PathBuf>,
    /// Where to keep tracks built because --noise_dir was omitted
    /// (default: a temporary directory, removed afterwards)
    #[arg(long = "noise_out")]
    pub noise_out: Option<PathBuf>,
    /// Worker threads for the noise pass when tracks are built here
    #[arg(long)]
    pub threads: Option<usize>,
    /// Resolutions to build. With --noise_dir: default is every {res}.bedgraph
    /// present. Without it: required, since there is nothing to detect.
    #[arg(long, value_delimiter = ',')]
    pub res: Option<Vec<i32>>,
    /// low | medium | high | auto | all. SONAR_LOW (e=0.25), SONAR_MEDIUM (e=0.5), SONAR_HIGH (e=1.0), SONAR_ADAPTIVE (e per resolution). DEFAULT is auto; `all` writes all four
    #[arg(long)]
    pub preset: Option<String>,
    /// Normalization name (default SONAR)
    #[arg(long, default_value = "SONAR")]
    pub name: String,
    /// power | residual-root | gradient
    #[arg(long, default_value = "power")]
    pub scheme: String,
    /// Fixed exponent. Giving it selects the fixed path instead of the default
    /// adaptive preset; omit it to let `auto` choose e per resolution.
    #[arg(long, allow_hyphen_values = true)]
    pub exponent: Option<f64>,
    /// Balancing to compose on: weight = base × bias. `auto` (the default)
    /// takes the first of KR, SCALE, VC that the map carries; a name uses that
    /// one and masks where it is missing; NONE composes on nothing.
    #[arg(long = "base_norm", default_value = "auto")]
    pub base_norm: Option<String>,
    /// none | iqr. Defaults to iqr so the bias matches `sonar loops`, whose
    /// anchor weights are tanh(log10(v/median) / IQR) (ensemble::anchor_weights).
    #[arg(long, default_value = "iqr")]
    pub scale: String,
    /// none | tanh. Defaults to tanh for the same reason as --scale.
    #[arg(long, default_value = "tanh")]
    pub squash: String,
    /// Running-median smoothing window in bp (converted per resolution)
    #[arg(long = "smooth_bp")]
    pub smooth_bp: Option<i64>,
    /// Running-median smoothing window in bins (default 1 = off)
    #[arg(long, default_value_t = 1)]
    pub smooth: usize,
    /// Clamp weights to ±this many log2 units (0 = no clamp)
    #[arg(long = "max_log2_fold", default_value_t = 3.0)]
    pub max_log2_fold: f64,
    #[arg(long = "chrom_sizes")]
    pub chrom_sizes: Option<String>,
    #[arg(long = "include_decoys", default_value_t = false)]
    pub include_decoys: bool,
    #[arg(long, default_value = "java")]
    pub java: String,
    #[arg(long = "java_mem", default_value = "32g")]
    pub java_mem: String,
    #[arg(long, default_value_t = false)]
    pub overwrite: bool,
    /// Keep the vector text file here (default: a temporary file when --out is given, otherwise required)
    #[arg(long = "keep_vector")]
    pub keep_vector: Option<PathBuf>,
    /// residual-root: scaling constant
    #[arg(long, default_value_t = 0.5)]
    pub alpha: f64,
    /// residual-root: root order p
    #[arg(long = "p_factor", default_value_t = 2.0)]
    pub p_factor: f64,
    /// residual-root: EBR used for the smoothing sigma (1 + EBR)
    #[arg(long, default_value_t = 0.05)]
    pub ebr: f64,
    /// gradient: running-median window in bins (0 = auto)
    #[arg(long = "fit_window", default_value_t = 0)]
    pub fit_window: usize,
    /// gradient: low-tail gate k (0 = off)
    #[arg(long = "gate_k", default_value_t = 4.0)]
    pub gate_k: f64,
    /// gradient: optional density floor quantile for the gate
    #[arg(long = "gate_pct", default_value_t = 0.0)]
    pub gate_pct: f64,
}

pub fn specs_from_args(a: &AddNormArgs) -> Result<Vec<Spec>> {
    let max_fold = if a.max_log2_fold > 0.0 { Some(a.max_log2_fold) } else { None };
    let mut specs = Vec::new();
    // The DEFAULT is the adaptive preset. An explicit --exponent is the only
    // thing that selects the fixed path without naming a preset, so the common
    // case needs no flags at all.
    // A non-default --scheme is also an explicit request for the fixed path:
    // the presets are all `power`, so falling through to `auto` there threw the
    // scheme away without a word.
    let chosen: Option<String> = match (&a.preset, a.exponent) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(_)) => None,
        (None, None) if a.scheme != "power" => None,
        (None, None) => Some("auto".into()),
    };
    if let Some(p) = &chosen {
        let keys: Vec<&str> = match p.as_str() {
            "both" => vec!["low", "medium"],
            // the whole series in one pass, so a single addNorm writes every
            // vector and a map can be compared across e without re-copying it
            "all" => vec!["low", "medium", "high", "auto"],
            "low" | "medium" | "high" | "auto" => vec![p.as_str()],
            other => bail!("unknown preset {other:?}; expected low, medium, high, both, auto or all"),
        };
        // Flags a preset cannot honour are refused rather than dropped.
        if a.scheme != "power" {
            bail!("--preset {p} is a `power` normalization; --scheme {} cannot be combined with it \
                   (drop --preset to use that scheme)", a.scheme);
        }
        if a.preset.is_some() && a.exponent.is_some() {
            bail!("--preset {p} fixes the exponent; give --exponent without --preset for a custom one");
        }
        if a.name != "SONAR" && keys.len() > 1 {
            bail!("--name {} cannot label the {} vectors of --preset {p}; they are named per preset",
                  a.name, keys.len());
        }
        for k in keys {
            let mut s = preset(k).unwrap();
            // --name, --scale and --squash apply to a preset too
            if a.name != "SONAR" { s.name = a.name.clone(); }
            s.scale = a.scale.clone();
            s.squash = a.squash.clone();
            s.base_norm = a.base_norm.clone();
            s.max_log2_fold = max_fold;
            s.smooth_bp = a.smooth_bp;
            s.smooth = a.smooth;
            specs.push(s);
        }
        return Ok(specs);
    }
    if !SCHEMES.contains(&a.scheme.as_str()) {
        bail!("unknown scheme {:?}; expected one of {:?}", a.scheme, SCHEMES);
    }
    specs.push(Spec {
        name: a.name.clone(),
        scheme: a.scheme.clone(),
        exponent: Some(a.exponent.unwrap_or(1.0)),
        scale: a.scale.clone(),
        squash: a.squash.clone(),
        smooth: a.smooth,
        smooth_bp: a.smooth_bp,
        max_log2_fold: max_fold,
        base_norm: a.base_norm.clone(),
        alpha: a.alpha,
        p: a.p_factor,
        ebr: a.ebr,
        fit_window: a.fit_window,
        gate_k: a.gate_k,
        gate_pct: a.gate_pct,
    });
    Ok(specs)
}

/// Run the noise pass into `dir` for `res`, reusing `sonar norm`'s own defaults
/// by going through its parser rather than restating them here.
fn build_noise_tracks(hic: &Path, dir: &Path, res: &[i32], threads: Option<usize>) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut argv: Vec<String> = vec![
        "norm".into(),
        "--hic".into(), hic.display().to_string(),
        "--out_dir".into(), dir.display().to_string(),
        "--res".into(), res.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(","),
    ];
    if let Some(t) = threads {
        argv.push("--threads".into());
        argv.push(t.to_string());
    }
    crate::norm_cli::run(<crate::norm_cli::Args as Parser>::parse_from(argv))
}

pub fn run_add_norm(a: AddNormArgs, base: &dyn NormSource) -> Result<()> {
    let specs = specs_from_args(&a)?;
    // juicer_tools addNorm does not replace a vector the file already has: the
    // stored one keeps being read, so "adding" the name again changes nothing.
    // Refuse up front, before any noise pass is spent on it.
    if a.out.is_some() {
        let src = crate::source::open(&a.hic.to_string_lossy())?;
        for r in src.resolutions().iter() {
            let have = src.norm_names(*r).unwrap_or_default();
            if let Some(s) = specs.iter().find(|s| have.iter().any(|n| *n == s.name)) {
                bail!("{} already carries a normalization named '{}' (at {} bp). juicer_tools would keep \
                       the stored vector, so the new one would have no effect: choose another --name, \
                       or start from a map without it", a.hic.display(), s.name, r);
            }
        }
    }
    let sizes = tracks::load_chrom_sizes(a.chrom_sizes.as_deref())?;
    let mut log = |s: &str| eprintln!("[sonar add-norm] {s}");

    // No --noise_dir: build the tracks from --hic first. --res is required in
    // that case, because with no directory there is nothing to detect and
    // guessing a ladder would silently cost an hour of noise passes.
    let mut scratch: Option<PathBuf> = None;
    let noise_dir: PathBuf = match &a.noise_dir {
        Some(d) => d.clone(),
        None => {
            let res = a.res.clone().unwrap_or_default();
            if res.is_empty() {
                bail!("--noise_dir was omitted, so the tracks are built here: \
                       give --res with the resolutions to build (e.g. --res 5000,10000)");
            }
            let dir = match &a.noise_out {
                Some(d) => d.clone(),
                None => {
                    let d = std::env::temp_dir()
                        .join(format!("sonar-noise-{}", std::process::id()));
                    scratch = Some(d.clone());
                    d
                }
            };
            log(&format!("no --noise_dir: building tracks at {res:?} in {}", dir.display()));
            build_noise_tracks(&a.hic, &dir, &res, a.threads)?;
            dir
        }
    };

    let blocks = build_blocks(&noise_dir, &specs, a.res.as_deref(), &sizes, !a.include_decoys, base, &mut log)?;
    if blocks.is_empty() {
        bail!("no vector blocks were produced");
    }
    let out = a.out.clone();
    let vec_path = match (&a.keep_vector, &out) {
        (Some(k), _) => k.clone(),
        (None, Some(o)) => PathBuf::from(format!("{}.sonar.vector.tmp", o.display())),
        (None, None) => bail!("give --out (with --juicer_tools) to write a .hic, or --keep_vector to write only the vector file"),
    };
    write_vector_file(&vec_path, &blocks, "NaN")?;
    eprintln!("[sonar add-norm] {} blocks -> {}", blocks.len(), vec_path.display());
    if let Some(o) = out {
        let jt = a.juicer_tools.as_ref().ok_or_else(|| anyhow!("--out needs --juicer_tools"))?;
        juicer_add_norm(&a.hic, &o, jt, &vec_path, &a.java, &a.java_mem, a.overwrite, &mut |s| eprintln!("[sonar add-norm] {s}"))?;
        if a.keep_vector.is_none() {
            let _ = fs::remove_file(&vec_path);
        }
        let names: Vec<String> = specs.iter().map(|s| format!("'{}'", s.name)).collect();
        eprintln!("[sonar add-norm] added {} to {}", names.join(", "), o.display());
    }
    if let Some(d) = scratch {
        let _ = fs::remove_dir_all(&d);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_and_smoothing_windows() {
        assert_eq!(preset("low").unwrap().name, "SONAR_LOW");
        assert_eq!(preset("low").unwrap().exponent, Some(0.25));
        assert_eq!(preset("medium").unwrap().name, "SONAR_MEDIUM");
        assert_eq!(preset("medium").unwrap().exponent, Some(0.5));
        assert_eq!(preset("high").unwrap().name, "SONAR_HIGH");
        assert_eq!(preset("high").unwrap().exponent, Some(1.0));
        assert_eq!(preset("auto").unwrap().name, "SONAR_ADAPTIVE");
        assert!(preset("auto").unwrap().exponent.is_none());
        // the auto ramp must be non-decreasing in density and gated at the bottom
        let e = |d: f64| depth_adaptive_exponent(&vec![d; 500]);
        assert!(e(10.0) < 1e-6 && e(50.0) < 0.01, "gated below 100/bin");
        let xs = [100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 10000.0];
        for w in xs.windows(2) {
            assert!(e(w[1]) >= e(w[0]) - 1e-12, "not monotone at {:?}", w);
        }
        assert!(e(10000.0) > 0.9, "saturates near AUTO_MAX_EXPONENT");
        assert_eq!(smooth_window_bins(30_000, 10_000), 3);
        assert_eq!(smooth_window_bins(50_000, 10_000), 5);
        assert_eq!(smooth_window_bins(5_000, 10_000), 1);
        assert_eq!(smooth_window_bins(0, 10_000), 1);
    }

    #[test]
    fn preset_all_is_the_whole_exponent_series() {
        let a = AddNormArgs::parse_from([
            "add-norm", "--hic", "x.hic", "--noise_dir", "n", "--preset", "all",
        ]);
        let s = specs_from_args(&a).unwrap();
        let mut got: Vec<(String, Option<f64>)> =
            s.iter().map(|x| (x.name.clone(), x.exponent)).collect();
        got.sort_by(|p, q| p.0.cmp(&q.0));
        assert_eq!(got, vec![
            ("SONAR_ADAPTIVE".to_string(), None),
            ("SONAR_HIGH".to_string(), Some(1.0)),
            ("SONAR_LOW".to_string(), Some(0.25)),
            ("SONAR_MEDIUM".to_string(), Some(0.5)),
        ]);
        // every one must carry the loop caller's transform
        assert!(s.iter().all(|x| x.scale == "iqr" && x.squash == "tanh"));
    }

    /// No flags at all must give the adaptive vector, and an explicit
    /// --exponent must still reach the fixed path.
    #[test]
    fn adaptive_is_the_default_and_exponent_overrides_it() {
        let bare = AddNormArgs::parse_from(["add-norm", "--hic", "x.hic", "--noise_dir", "n"]);
        let s = specs_from_args(&bare).unwrap();
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].name, "SONAR_ADAPTIVE");
        assert!(s[0].exponent.is_none());

        let fixed = AddNormArgs::parse_from([
            "add-norm", "--hic", "x.hic", "--noise_dir", "n", "--exponent", "0.7",
        ]);
        let f = specs_from_args(&fixed).unwrap();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].exponent, Some(0.7));
        assert_eq!(f[0].name, "SONAR");
    }

    /// --scheme, --name, --scale and --squash used to be dropped silently
    /// whenever --exponent was absent, because the default fell through to the
    /// `auto` preset. Each must now either take effect or be refused.
    #[test]
    fn flags_are_honoured_or_refused_never_dropped() {
        let p = |extra: &[&str]| {
            let mut v = vec!["add-norm", "--hic", "x.hic", "--noise_dir", "n"];
            v.extend_from_slice(extra);
            specs_from_args(&AddNormArgs::parse_from(v))
        };
        let g = p(&["--scheme", "gradient"]).unwrap();
        assert_eq!((g[0].scheme.as_str(), g[0].exponent), ("gradient", Some(1.0)));
        let n = p(&["--name", "MYNORM", "--scale", "none"]).unwrap();
        assert_eq!(n[0].name, "MYNORM");
        assert!(n[0].exponent.is_none(), "still the adaptive preset");
        assert_eq!(n[0].scale, "none");
        assert!(p(&["--preset", "all", "--name", "X"]).is_err());
        assert!(p(&["--preset", "low", "--scheme", "gradient"]).is_err());
        assert!(p(&["--preset", "low", "--exponent", "0.7"]).is_err());
    }

    #[test]
    fn auto_base_norm_is_kr_then_scale_then_vc() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(pick_base_norm(&s(&["VC", "SCALE", "KR"])).as_deref(), Some("KR"));
        assert_eq!(pick_base_norm(&s(&["VC", "SCALE"])).as_deref(), Some("SCALE"));
        assert_eq!(pick_base_norm(&s(&["VC_SQRT", "VC"])).as_deref(), Some("VC"));
        assert_eq!(pick_base_norm(&s(&["VC_SQRT"])), None);
    }

    /// The default must compose on the map's own balancing, and `auto` must
    /// fall through KR -> SCALE -> VC rather than masking when KR is absent.
    #[test]
    fn base_norm_defaults_to_auto_and_falls_through() {
        let a = AddNormArgs::parse_from(["add-norm", "--hic", "x.hic", "--noise_dir", "n"]);
        assert_eq!(a.base_norm.as_deref(), Some("auto"));
        assert_eq!(specs_from_args(&a).unwrap()[0].base_norm.as_deref(), Some("auto"));
        assert_eq!(BASE_NORM_CANDIDATES, ["KR", "SCALE", "VC"]);

        struct OnlyVc;
        impl NormSource for OnlyVc {
            fn base_norm(&self, _c: &str, _r: i32, name: &str) -> Option<Vec<f64>> {
                if name == "VC" { Some(vec![2.0; 8]) } else { None }
            }
        }
        // with only VC present, auto must compose on VC, not mask
        let picked = BASE_NORM_CANDIDATES.iter()
            .find_map(|c| OnlyVc.base_norm("1", 5000, c).map(|v| ((*c).to_string(), v)));
        assert_eq!(picked.unwrap().0, "VC");
    }

    #[test]
    fn power_scheme_is_median_centred_and_clamped() {
        // The RAW power scheme, scale and squash off explicitly -- they are no
        // longer the defaults, so this has to ask for them.
        let raw = Spec { scale: "none".into(), squash: "none".into(), ..Spec::default() };
        let track: Vec<f64> = vec![1.0, 10.0, 100.0, f64::NAN, 0.0, 1000.0, 10.0];
        let b = bias_from_noise(&track, &Spec { exponent: Some(1.0), max_log2_fold: None, ..raw.clone() }).unwrap();
        // median of the good values {1,10,100,1000,10} = 10 → ratio 1 at 10
        assert!((b[1] - 1.0).abs() < 1e-12 && (b[6] - 1.0).abs() < 1e-12);
        assert!((b[2] - 10.0).abs() < 1e-9 && (b[0] - 0.1).abs() < 1e-12);
        assert!(b[3].is_nan() && b[4].is_nan(), "NaN and zero are masked");
        let c = bias_from_noise(&track, &Spec { exponent: Some(1.0), max_log2_fold: Some(3.0), ..raw }).unwrap();
        assert!((c[5] - 8.0).abs() < 1e-9, "clamped to 2^3");
        // tanh squash + iqr scale keep every weight inside 10^±e (medium is
        // e = 0.5; `high` is now e = 1.0, where the 2^3 clamp binds first)
        let d = bias_from_noise(&track, &preset("medium").unwrap()).unwrap();
        assert!(d.iter().filter(|v| v.is_finite()).all(|v| *v <= 10f64.powf(0.5) + 1e-12 && *v >= 10f64.powf(-0.5) - 1e-12));
        let h = bias_from_noise(&track, &preset("high").unwrap()).unwrap();
        assert!(h.iter().filter(|v| v.is_finite()).all(|v| *v <= 8.0 + 1e-9 && *v >= 0.125 - 1e-9));
    }

    /// The defaults must reproduce the transform `sonar loops` applies to the
    /// same noise track, or a .hic written by add-norm carries a different
    /// normalization from the one the filter reasons about.
    #[test]
    fn default_spec_matches_loop_calling_anchor_weights() {
        let d = Spec::default();
        assert_eq!((d.scheme.as_str(), d.scale.as_str(), d.squash.as_str()),
                   ("power", "iqr", "tanh"));
        // anchor_weights needs >= 100 finite positive bins before it will
        // return anything but NaN, so the track has to be a realistic length.
        let track: Vec<f64> = (0..250)
            .map(|i| {
                if i % 37 == 0 { f64::NAN } else if i % 53 == 0 { 0.0 }
                else { 1.0 + ((i * 17) % 97) as f64 * 0.5 }
            })
            .collect();
        // bias_from_noise returns 10^(e * L); anchor_weights returns L itself
        let bias = bias_from_noise(&track, &Spec { exponent: Some(1.0), max_log2_fold: None, ..Spec::default() }).unwrap();
        let l = crate::ensemble::anchor_weights(&track);
        let mut compared = 0;
        for (b, l) in bias.iter().zip(&l) {
            assert_eq!(b.is_finite(), l.is_finite(), "masked the same bins");
            if !b.is_finite() { continue; }
            assert!((b.log10() - l).abs() < 1e-12, "{b} vs 10^{l}");
            compared += 1;
        }
        assert!(compared > 100, "only {compared} bins compared");
    }

    #[test]
    fn gradient_scheme_matches_python_formula() {
        let z = [0.0, 1.349, -1.349, f64::NAN, 100.0];
        let b = bias_from_gradient(&z, 1.0, Some(3.0));
        assert!((b[0] - 1.0).abs() < 1e-12);
        assert!((b[1] - 10f64.powf(1f64.tanh())).abs() < 1e-12);
        assert!((b[1] * b[2] - 1.0).abs() < 1e-12);
        assert!(b[3].is_nan());
        assert!((b[4] - 8.0).abs() < 1e-12, "tanh saturates at 1 → 10^1, then the 2^3 clamp");
        let c = bias_from_gradient(&[100.0], 0.5, Some(3.0));
        assert!((c[0] - 10f64.sqrt()).abs() < 1e-12, "e=0.5 saturates below the clamp");
    }

    #[test]
    fn residual_root_has_unit_geometric_mean_and_preserves_nan() {
        let mut seed = 5u64;
        let mut x = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % 1000) as f64 / 1000.0 };
        let mut track: Vec<f64> = (0..500).map(|_| 10f64.powf(0.5 + 1.5 * x())).collect();
        track[100] = f64::NAN;
        let b = residual_root(&track, 1.0, 0.05, 2.0, 0.5, Some(3.0));
        assert!(b[100].is_nan());
        let logs: Vec<f64> = b.iter().filter(|v| v.is_finite()).map(|v| v.log10()).collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        assert!(mean.abs() < 1e-9, "geometric mean 1 → log mean 0, got {mean}");
        assert!(b.iter().filter(|v| v.is_finite()).all(|v| *v <= 8.0 && *v >= 0.125));
    }

    #[test]
    fn auto_exponent_tracks_depth() {
        assert_eq!(depth_adaptive_exponent(&[]), 0.0);
        assert_eq!(depth_adaptive_exponent(&[f64::NAN, 0.0]), 0.0);
        // half of the maximum at the ramp centre
        let at_centre = depth_adaptive_exponent(&vec![10f64.powf(AUTO_LOG_DENSITY_CENTRE); 100]);
        assert!((at_centre - AUTO_MAX_EXPONENT / 2.0).abs() < 1e-3, "{at_centre}");
        let shallow = depth_adaptive_exponent(&vec![30.0; 100]);
        assert!(shallow < 0.01, "below the 100-contact gate: {shallow}");
        // deep maps are NOT left alone any more: loop contrast keeps improving
        // with e at every depth measured, so the ramp saturates instead of
        // falling back. This is the behaviour the old Gaussian got wrong.
        let deep = depth_adaptive_exponent(&vec![1e5; 100]);
        assert!(deep > 0.95 * AUTO_MAX_EXPONENT, "deep maps saturate: {deep}");
    }

    #[test]
    fn sanitize_masks_what_juicer_cannot_invert() {
        let mut w = [1.0, 0.0, -1.0, 1e-9, f64::INFINITY, f64::NAN, 2.0];
        sanitize_weights(&mut w);
        assert!(w[0] == 1.0 && w[6] == 2.0);
        assert!(w[1..6].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn block_writes_python_repr() {
        let b = Block { name: "SONAR".into(), chrom: "1".into(), res: 10_000, weights: vec![1.0, f64::NAN, 0.5, 1.2345678901234567] };
        let mut s = Vec::new();
        b.write(&mut s, "NaN").unwrap();
        assert_eq!(String::from_utf8(s).unwrap(), "vector SONAR 1 10000 BP\n1.0\nNaN\n0.5\n1.2345678901234567\n");
    }
}
