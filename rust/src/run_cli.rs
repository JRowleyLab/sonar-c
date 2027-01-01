//! `sonar run` — `jukebox-hic default-run`: the whole pipeline on one map.
//!
//!   Phase 1   `sonar norm` at every resolution: noise / density / MAD / up / dn tracks, the
//!             density-conditioned gradient, the Global Noise Score and the sample-noise-style
//!             `{res}_subsample_summary.tsv` (with `--subsample_ratios`, the depth simulation)
//!   Phase 1.5 sequencing advisor (ENCODE tier by total contacts) → sequencing_advisor_summary.tsv
//!   Phase 3   legacy residual-root bias vectors → vectors/{res}.juicervector, and optionally the
//!             SONAR normalization added to a copy of the .hic (`--juicer_tools`)
//!   Phase 4   elbow blacklist → <sample>_<res>_elbow_blacklist.bed / _thresholds.tsv
//!
//! Phase 2 of upstream (noise-bedgraph) is the same computation as Phase 1 here, so it is
//! not repeated; the gradient (upstream Phase 4b) is written by Phase 1 as {res}_gradient.tsv.

use anyhow::{bail, Result};
use clap::Parser;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;

use crate::{blacklist, noise, norm_cli, source, tracks, vectors};

#[derive(Parser, Debug, Clone)]
#[command(about = "Whole pipeline: tracks + GNS, advisor, bias vectors, blacklist (jukebox-hic default-run)")]
pub struct Args {
    /// Input .hic (or .cool/.mcool)
    #[arg(long)]
    pub hic: String,
    /// Comma-separated resolutions in bp
    #[arg(long, value_delimiter = ',')]
    pub res: Vec<i32>,
    /// Root output directory
    #[arg(long = "out_dir")]
    pub out_dir: PathBuf,
    #[arg(long = "chrom_sizes")]
    pub chrom_sizes: Option<String>,
    #[arg(long, value_delimiter = ',')]
    pub chroms: Option<Vec<String>>,
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long = "window_bp")]
    pub window_bp: Option<i64>,
    /// Sample name used in output file names
    #[arg(long = "sample_name", default_value = "sample")]
    pub sample_name: String,
    /// Depth-simulation ratios for the subsample summary, e.g. 0.5,0.25
    #[arg(long = "subsample_ratios", value_delimiter = ',')]
    pub subsample_ratios: Option<Vec<f64>>,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Bias-vector token for unusable bins: nan | 0
    #[arg(long = "nan_fill", default_value = "nan")]
    pub nan_fill: String,
    #[arg(long, default_value_t = 0.5)]
    pub alpha: f64,
    #[arg(long = "p_factor", default_value_t = 2.0)]
    pub p_factor: f64,
    #[arg(long = "max_log2_fold", default_value_t = 3.0)]
    pub max_log2_fold: f64,
    /// Also add a SONAR normalization to a copy of the .hic (needs a juicer_tools jar)
    #[arg(long = "juicer_tools")]
    pub juicer_tools: Option<PathBuf>,
    /// Scheme for that normalization (power | gradient | residual-root)
    #[arg(long, default_value = "power")]
    pub scheme: String,
    /// Fixed exponent. Omit it for the depth-adaptive vector (SONAR_ADAPTIVE),
    /// which is what `sonar add-norm` writes by default.
    #[arg(long, allow_hyphen_values = true)]
    pub exponent: Option<f64>,
    /// Balancing to compose on: `auto` (the first of KR, SCALE, VC present), a name, or NONE.
    #[arg(long = "base_norm", default_value = "auto")]
    pub base_norm: Option<String>,
    #[arg(long = "java_mem", default_value = "32g")]
    pub java_mem: String,
    // blacklist tuning (upstream Phase 4)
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
    #[arg(long = "density_transform", default_value = "none")]
    pub density_transform: String,
    #[arg(long = "noise_transform", default_value = "sqrt")]
    pub noise_transform: String,
    #[arg(long)]
    pub rule: Option<String>,
    #[arg(long = "require_both_metrics", default_value_t = false)]
    pub require_both_metrics: bool,
    #[arg(long = "density_strata", default_value_t = 5)]
    pub density_strata: usize,
    #[arg(long = "density_fit_window", default_value_t = 0)]
    pub density_fit_window: usize,
    #[arg(long = "density_residual_k", default_value_t = 4.0)]
    pub density_residual_k: f64,
    #[arg(long = "density_gate_pct", default_value_t = 0.0)]
    pub density_gate_pct: f64,
}

/// One genome row of `{res}_gns.tsv`.
struct GenomeRow {
    contacts: f64,
    genome_len: i64,
    median_noise: f64,
    ebr: f64,
    window_bp: i64,
}

fn read_genome_row(path: &PathBuf) -> Result<Option<GenomeRow>> {
    let text = fs::read_to_string(path)?;
    let mut window_bp = 0i64;
    let mut header: Vec<String> = Vec::new();
    for l in text.lines() {
        if let Some(rest) = l.strip_prefix("# window_bp=") {
            window_bp = rest.trim().parse().unwrap_or(0);
            continue;
        }
        if l.starts_with('#') {
            continue;
        }
        if header.is_empty() {
            header = l.split('\t').map(|s| s.to_string()).collect();
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        if f.first() == Some(&"genome") {
            let col = |n: &str| header.iter().position(|h| h == n).and_then(|i| f.get(i)).map(|v| tracks::parse_float_coerce(v)).unwrap_or(f64::NAN);
            return Ok(Some(GenomeRow { contacts: col("contacts"), genome_len: col("size_bp") as i64, median_noise: col("median_noise"), ebr: col("mean_empty_bin_ratio"), window_bp }));
        }
    }
    Ok(None)
}

/// `cli._run_sequencing_advisor` + `reference.map_sequencing_advisor`.
fn sequencing_advisor(full_dir: &PathBuf, resolutions: &[i32], finest: i32, out: &PathBuf) -> Result<()> {
    let mut rows: Vec<(i32, GenomeRow)> = Vec::new();
    for &r in resolutions {
        if let Some(g) = read_genome_row(&full_dir.join(format!("{r}_gns.tsv")))? {
            rows.push((r, g));
        }
    }
    if rows.is_empty() {
        bail!("no genome rows in {}/*_gns.tsv", full_dir.display());
    }
    let total = rows[0].1.contacts;
    let selected = noise::gns::advisor_resolution(total, finest);
    let mut f = File::create(out)?;
    writeln!(f, "total_contacts\tgenome_len\tresolution_selected\tresolution_used\twindow_bp\tgns\tquality_status\trecommendation")?;
    match selected {
        None => {
            writeln!(f, "{total:.6}\t{}\t\t\t\tnan\t\tSufficient", rows[0].1.genome_len)?;
            eprintln!("[sonar run] advisor: {total:.3e} contacts >= 2e9 — Sufficient");
        }
        Some(sel) => {
            let (used, g) = match rows.iter().find(|(r, _)| *r == sel) {
                Some((r, g)) => (*r, g),
                None => {
                    let (r, g) = rows.iter().min_by_key(|(r, _)| (*r - sel).abs()).unwrap();
                    eprintln!("[sonar run] [WARN] advisor tier requires {sel} bp but only {:?} bp were run; using nearest {r} bp", resolutions);
                    (*r, g)
                }
            };
            let m = noise::gns::noise_model(g.contacts, g.genome_len, used, g.window_bp, g.median_noise, g.ebr);
            let rec = if m.gns > 0.0 { "Sequence Further" } else { "Sufficient" };
            writeln!(f, "{total:.6}\t{}\t{sel}\t{used}\t{}\t{:.6}\t{}\t{rec}", g.genome_len, g.window_bp, m.gns, m.status)?;
            eprintln!("[sonar run] advisor @ {used} bp: GNS {:+.4} ({}) -> {rec}", m.gns, m.status);
        }
    }
    Ok(())
}

pub fn run(a: Args) -> Result<()> {
    if a.res.is_empty() {
        bail!("--res needs at least one resolution");
    }
    let full_dir = a.out_dir.join("full");
    let vectors_dir = a.out_dir.join("vectors");
    fs::create_dir_all(&full_dir)?;
    fs::create_dir_all(&vectors_dir)?;

    eprintln!("[sonar run] Phase 1: tracks, gradient, GNS and subsample summary at {:?} bp", a.res);
    norm_cli::run(norm_cli::Args {
        hic: a.hic.clone(),
        res: a.res.clone(),
        out_dir: full_dir.clone(),
        chroms: a.chroms.clone(),
        threads: a.threads,
        window_bp: a.window_bp,
        subsample_ratios: a.subsample_ratios.clone(),
        seed: a.seed,
        ..norm_cli::Args::defaults()
    })?;

    eprintln!("[sonar run] Phase 1.5: sequencing advisor");
    let finest = source::open(&a.hic)?.resolutions().iter().cloned().min()
        .unwrap_or_else(|| *a.res.iter().min().unwrap());
    sequencing_advisor(&full_dir, &a.res, finest, &a.out_dir.join("sequencing_advisor_summary.tsv"))?;

    let sizes_path = a.chrom_sizes.clone();
    for &res in &a.res {
        eprintln!("[sonar run] Phase 3: bias vectors at {res} bp");
        let summary = full_dir.join(format!("{res}_subsample_summary.tsv"));
        if summary.is_file() {
            vectors::run_bias_vectors(vectors::BiasVectorsArgs {
                noise_dir: full_dir.clone(),
                res: Some(res),
                out_dir: vectors_dir.clone(),
                zmap_summary: summary,
                chrom_sizes: sizes_path.clone(),
                nan_fill: a.nan_fill.clone(),
                include_decoys: false,
                alpha: a.alpha,
                p_factor: a.p_factor,
                max_log2_fold: a.max_log2_fold,
                name: "SONAR".into(),
            })?;
        } else {
            eprintln!("[sonar run] [WARN] {} missing — skipping bias vectors", summary.display());
        }

        eprintln!("[sonar run] Phase 4: elbow blacklist at {res} bp");
        let density = full_dir.join(format!("{res}_density.bedgraph"));
        let noise_bg = full_dir.join(format!("{res}.bedgraph"));
        if density.is_file() && noise_bg.is_file() {
            blacklist::run(blacklist::Args {
                out_dir: a.out_dir.clone(),
                density_bedgraph: density,
                noise_bedgraph: noise_bg,
                density_transform: a.density_transform.clone(),
                noise_transform: a.noise_transform.clone(),
                density_upper_frac: a.density_upper_frac,
                density_lower_frac: a.density_lower_frac,
                noise_upper_frac: a.noise_upper_frac,
                noise_lower_frac: a.noise_lower_frac,
                elbow_smooth_sigma: a.elbow_smooth_sigma,
                density_strata: a.density_strata,
                density_fit_window: a.density_fit_window,
                density_residual_k: a.density_residual_k,
                density_gate_pct: a.density_gate_pct,
                rule: a.rule.clone(),
                require_both_metrics: a.require_both_metrics,
                prefix: format!("{}_{res}_elbow", a.sample_name),
            })?;
        }
    }

    if let Some(jt) = &a.juicer_tools {
        let out = a.out_dir.join(format!("{}_SONAR.hic", a.sample_name));
        eprintln!("[sonar run] Phase 5: adding the SONAR normalization ({} scheme, {}) -> {}", a.scheme,
                  match a.exponent { Some(e) => format!("e = {e}"), None => "depth-adaptive e".to_string() },
                  out.display());
        let src = source::open(&a.hic)?;
        vectors::run_add_norm(
            vectors::AddNormArgs {
                hic: PathBuf::from(&a.hic),
                out: Some(out),
                juicer_tools: Some(jt.clone()),
                noise_dir: Some(full_dir.clone()),
                noise_out: None,
                threads: a.threads,
                res: Some(a.res.clone()),
                preset: None,
                name: "SONAR".into(),
                scheme: a.scheme.clone(),
                exponent: a.exponent,
                base_norm: a.base_norm.clone(),
                // iqr + tanh, matching ensemble::anchor_weights and the
                // add-norm defaults, so `sonar run` writes the same
                // normalization the loop caller reasons about.
                scale: "iqr".into(),
                squash: "tanh".into(),
                smooth_bp: None,
                smooth: 1,
                max_log2_fold: a.max_log2_fold,
                chrom_sizes: sizes_path,
                include_decoys: false,
                java: "java".into(),
                java_mem: a.java_mem.clone(),
                overwrite: true,
                keep_vector: Some(vectors_dir.join("SONAR.vector")),
                alpha: a.alpha,
                p_factor: a.p_factor,
                ebr: 0.05,
                fit_window: a.density_fit_window,
                gate_k: 4.0,
                gate_pct: a.density_gate_pct,
            },
            &src,
        )?;
    }
    eprintln!("[sonar run] done -> {}", a.out_dir.display());
    Ok(())
}
