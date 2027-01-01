//! `sonar norm` — the per-bin Hi-C noise and density engine.
//!
//! Drop-in replacement for `jukebox-hic noise-bedgraph`: same inputs, same two
//! output files per resolution, same numbers.

use anyhow::{bail, Result};
use clap::Parser;
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use crate::{noise, source};

#[derive(Parser, Debug, Clone)]
#[command(about = "Per-bin Hi-C noise and density tracks")]
pub struct Args {
    /// Input .hic (version 7, 8 or 9), or .cool/.mcool when built with the `cool` feature
    #[arg(long)]
    pub hic: String,

    /// Comma-separated resolutions in bp
    #[arg(long, value_delimiter = ',')]
    pub res: Vec<i32>,

    /// Output directory
    #[arg(long = "out_dir", alias = "out-dir")]
    pub out_dir: PathBuf,

    /// Comma-separated chromosomes (default: all in the file)
    #[arg(long, value_delimiter = ',')]
    pub chroms: Option<Vec<String>>,

    /// Worker threads (default: all cores)
    #[arg(long)]
    pub threads: Option<usize>,

    /// Gradient (jukebox-hic `noise-gradient`): running-median window in bins for the density→noise
    /// trend; 0 = auto (~2% of the chromosome's bins, clamped to 51–2001).
    #[arg(long = "gradient_fit_window", default_value_t = 0)]
    pub gradient_fit_window: usize,
    /// Which neighbourhood column `{res}_gradient.bedgraph` carries: max (default, upstream's), mean, self.
    #[arg(long = "gradient_summary", default_value = "max")]
    pub gradient_summary: String,
    /// Low-tail gate (upstream `density-residual-gated`): flag bins with z <= -k that abut an unmappable
    /// bin. Recorded in the `gated` column of `{res}_gradient.tsv`; the z columns stay ungated. 0 = off.
    #[arg(long = "gradient_gate_k", default_value_t = 4.0)]
    pub gradient_gate_k: f64,
    /// Optional density floor for the gate (upstream `--density_gate_pct`): also gate low-tail bins below
    /// this quantile of the chromosome's density. 0 = off (upstream default).
    #[arg(long = "gradient_gate_pct", default_value_t = 0.0)]
    pub gradient_gate_pct: f64,
    /// GNS row filter (sample-noise's `min_mean_score`): rows whose mean (obs+1)/(exp+1) score is
    /// below this do not enter the chromosome's median noise / EBR.
    #[arg(long = "gns_min_mean_score", default_value_t = 0.2)]
    pub gns_min_mean_score: f64,
    /// GNS row filter (sample-noise's `min_nonzero_frac`): minimum fraction of window positions with a contact.
    #[arg(long = "gns_min_nonzero_frac", default_value_t = 0.01)]
    pub gns_min_nonzero_frac: f64,
    /// Window half-width in bp; overrides the resolution-adaptive default
    /// (10 Mb at >=100 kb, 6 Mb at >=50 kb, 4 Mb at >=25 kb, else 1 Mb).
    #[arg(long = "window_bp", alias = "window-bp")]
    pub window_bp: Option<i64>,
    /// Depth simulation (jukebox-hic sample-noise `--subsample_ratios`): binomially thin every
    /// row to these fractions and report the summary statistics per ratio in
    /// `{res}_subsample_summary.tsv` (ratio 1.0 is always written).
    #[arg(long = "subsample_ratios", value_delimiter = ',')]
    pub subsample_ratios: Option<Vec<f64>>,
    /// Seed for the depth simulation (per chromosome: seed + chromosome index)
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

impl Args {
    /// Every flag at its default; `hic`, `res` and `out_dir` must be overwritten by the caller.
    pub fn defaults() -> Args {
        Args::parse_from(["sonar-norm", "--hic", "unset", "--res", "0", "--out_dir", "."])
    }
}

pub fn run(args: Args) -> Result<()> {
    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global().ok();
    }
    fs::create_dir_all(&args.out_dir)?;

    let file = source::open(&args.hic)?;
    eprintln!(
        "[sonar norm] {} — {}, {} chromosomes, {} resolutions",
        args.hic,
        file.kind(),
        file.chromosomes().len(),
        file.resolutions().len()
    );
    let ratios: Vec<f64> = args.subsample_ratios.clone().unwrap_or_default();

    for &res in &args.res {
        if !file.resolutions().contains(&res) {
            bail!("resolution {res} not stored in {} (have {:?})", args.hic, file.resolutions());
        }
        let window_bp = args.window_bp.unwrap_or_else(|| noise::default_window_bp(res));
        let w = std::cmp::max(1, (window_bp / res as i64) as usize);

        let requested: Option<HashSet<&str>> =
            args.chroms.as_ref().map(|v| v.iter().map(|s| s.as_str()).collect());

        // A chromosome shorter than the noise window cannot carry a 2W window, and
        // these are the entries that crash the reference C++ reader.
        let targets: Vec<_> = file
            .chromosomes()
            .iter()
            .filter(|c| !c.name.eq_ignore_ascii_case("all"))
            .filter(|c| requested.as_ref().map_or(true, |r| r.contains(c.name.as_str())))
            .filter(|c| {
                if c.length < window_bp {
                    eprintln!(
                        "[sonar norm] {res} bp: skipping {} ({:.4} kb < {:.3} Mb window)",
                        c.name,
                        c.length as f64 / 1e3,
                        window_bp as f64 / 1e6
                    );
                    false
                } else {
                    true
                }
            })
            .collect();

        eprintln!(
            "[sonar norm] {res} bp: window {:.3} Mb ({w} bins), {} chromosomes",
            window_bp as f64 / 1e6,
            targets.len()
        );

        let results: Vec<Option<(String, noise::PerBin, i64)>> = targets
            .par_iter()
            .map(|c| {
                let n_bins = ((c.length + res as i64 - 1) / res as i64) as usize;
                let contacts = match file.band_contacts(&c.name, res, w as u32) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("[sonar norm] {}: {e}", c.name);
                        return None;
                    }
                };
                if contacts.is_empty() {
                    eprintln!("[sonar norm] {}: no contacts in band", c.name);
                    return None;
                }
                let band = noise::Band::build(&contacts, n_bins);
                let pb = noise::per_bin(&band, w);
                Some((c.name.clone(), pb, c.length))
            })
            .collect();

        // ---- Global Noise Score (jukebox_hic sample-noise + reference.compute_noise_model), one
        // chromosome per thread: cis contact total from the coarsest zoom level, sample-noise's row
        // filter, median noise and mean EBR, the reference-model residual; then the contact-weighted
        // genome-wide score at this resolution.
        let sub_stats: std::sync::Mutex<Vec<(String, Vec<noise::subsample::RatioStats>)>> = std::sync::Mutex::new(Vec::new());
        let gns_rows: Vec<(String, i64, f64, usize, f64, f64, Option<noise::gns::NoiseModel>)> = results
            .par_iter()
            .flatten()
            .map(|(name, pb, len)| {
                let _ = &ratios;
                // sample-noise convention: contacts and the empty-position default from a
                // whole-chromosome scan, then the per-bin metric recomputed with that default
                let (contacts, sn_default) = match file.chrom_scan(name, res) { Ok(v) => v, Err(_) => (f64::NAN, f64::NAN) };
                let (pb_gns, sub) = if sn_default.is_finite() {
                    match file.band_contacts(name, res, w as u32) {
                        Ok(cs) => {
                            let b = noise::Band::build(&cs, pb.noise.len());
                            let ci = file.chrom(name).map(|c| c.index as u64).unwrap_or(0);
                            let sub = noise::subsample::per_bin_subsampled(&b, w, Some(sn_default), &ratios, args.seed.wrapping_add(ci), args.gns_min_mean_score, args.gns_min_nonzero_frac);
                            (noise::per_bin_with_default(&b, w, Some(sn_default)), sub)
                        }
                        Err(_) => (pb.clone(), Vec::new()),
                    }
                } else { (pb.clone(), Vec::new()) };
                let (n_rows, med, ebr) = noise::gns::chrom_summary(&pb_gns, args.gns_min_mean_score, args.gns_min_nonzero_frac, w);
                let model = if contacts.is_finite() && contacts > 0.0 && med.is_finite() && med > 0.0 && ebr.is_finite() {
                    Some(noise::gns::noise_model(contacts, *len, res, window_bp, med, ebr))
                } else { None };
                sub_stats.lock().unwrap().push((name.clone(), sub));
                (name.clone(), *len, contacts, n_rows, med, ebr, model)
            })
            .collect();
        let sub_stats = sub_stats.into_inner().unwrap();
        {
            let gpath = args.out_dir.join(format!("{res}_gns.tsv"));
            let mut gf = BufWriter::new(File::create(&gpath)?);
            writeln!(gf, "# resolution={res}\n# window_bp={window_bp}\n# row_filter: mean_score>={} nonzero_frac>={}", args.gns_min_mean_score, args.gns_min_nonzero_frac)?;
            writeln!(gf, "chrom\tsize_bp\tcontacts\trows_evaluated\tmedian_noise\tmean_empty_bin_ratio\trho_win\tobs_log_N\tpred_log_N\tpred_log_N_upper\tpred_log_N_lower\tgns\tz_map\tgamma\tquality_status\tquality_percentile")?;
            let f6 = |v: f64| if v.is_finite() { format!("{v:.6}") } else { "nan".to_string() };
            let mut order: Vec<&(String, i64, f64, usize, f64, f64, Option<noise::gns::NoiseModel>)> = gns_rows.iter().collect();
            order.sort_by_key(|r| targets.iter().position(|c| c.name == r.0).unwrap_or(usize::MAX));
            for (name, len, contacts, n_rows, med, ebr, model) in &order {
                match model {
                    Some(m) => writeln!(gf, "{name}\t{len}\t{}\t{n_rows}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", f6(*contacts), f6(*med), f6(*ebr), f6(m.rho_win), f6(m.obs_log_n), f6(m.pred_log_n), f6(m.pred_upper), f6(m.pred_lower), f6(m.gns), f6(m.z_map), f6(m.gamma), m.status, m.percentile)?,
                    None => writeln!(gf, "{name}\t{len}\t{}\t{n_rows}\t{}\t{}\tnan\tnan\tnan\tnan\tnan\tnan\tnan\tnan\t\t", f6(*contacts), f6(*med), f6(*ebr))?,
                }
            }
            // genome-wide row (contact-weighted median noise / EBR, all chromosomes' contacts and lengths)
            let agg = noise::gns::aggregate(&gns_rows.iter().filter(|r| r.6.is_some()).map(|r| (r.2, r.4, r.5)).collect::<Vec<_>>());
            // Contacts and length over the SAME chromosomes the noise and EBR were
            // averaged over. Summing every chromosome here put sequence that
            // contributed no noise into the coverage, which moved rho_win and
            // with it the predicted noise the score is a residual against.
            let total_contacts: f64 = gns_rows.iter().filter(|r| r.6.is_some()).map(|r| r.2).sum();
            let genome_len: i64 = gns_rows.iter().filter(|r| r.6.is_some()).map(|r| r.1).sum();
            if let Some((agg_noise, agg_ebr)) = agg {
                let m = noise::gns::noise_model(total_contacts, genome_len, res, window_bp, agg_noise, agg_ebr);
                let tier = noise::gns::advisor_resolution(total_contacts, *file.resolutions().iter().min().unwrap_or(&res));
                writeln!(gf, "genome\t{genome_len}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", f6(total_contacts), gns_rows.iter().map(|r| r.3).sum::<usize>(), f6(agg_noise), f6(agg_ebr), f6(m.rho_win), f6(m.obs_log_n), f6(m.pred_log_n), f6(m.pred_upper), f6(m.pred_lower), f6(m.gns), f6(m.z_map), f6(m.gamma), m.status, m.percentile)?;
                eprintln!("[sonar norm] {res} bp: GNS {:+.4} (z_map {:+.3}, {}, percentile {}) from {:.3e} cis contacts, median noise {:.4}, EBR {:.4}{}",
                    m.gns, m.z_map, m.status, m.percentile, total_contacts, agg_noise, agg_ebr,
                    match tier { None => "; >=2B contacts: ENCODE-sufficient".to_string(), Some(t) if t == res => "; advisor tier = this resolution".to_string(), Some(t) => format!("; advisor tier resolution {t} bp") });
            }
            gf.flush()?;
        }

        // ---- sample-noise's subsample_summary.tsv (one row per chromosome × ratio), the input of
        // `sonar bias-vectors` and of the depth simulation.
        {
            let spath = args.out_dir.join(format!("{res}_subsample_summary.tsv"));
            let mut sf = BufWriter::new(File::create(&spath)?);
            writeln!(sf, "# resolution={res}\n# window_bp={window_bp}")?;
            let mut chrom_rows: Vec<&(String, i64, f64, usize, f64, f64, Option<noise::gns::NoiseModel>)> = gns_rows.iter().collect();
            chrom_rows.sort_by(|a, b| a.0.cmp(&b.0));
            for r in &chrom_rows {
                if r.2.is_finite() { writeln!(sf, "# chrom_info\t{}\tcontacts={:.6}\tsize_bp={}", r.0, r.2, r.1)?; }
            }
            writeln!(sf, "chrom\tratio\trows_evaluated\tmean_noise\tmedian_noise\tstd_noise\tmean_row_mean\tmean_row_std\tmean_acf\tmean_empty_bin_ratio\testimated_contacts\tz_map\tgamma\tpred_log_N\tpred_log_N_upper\tpred_log_N_lower\tgns\tepsilon\tquality_status\tquality_percentile")?;
            let f = |v: f64| if v.is_finite() { format!("{v}") } else { String::new() };
            let mut n_written = 0usize;
            for r in &chrom_rows {
                let Some((_, stats)) = sub_stats.iter().find(|(n, _)| n == &r.0) else { continue };
                let mut ordered: Vec<&noise::subsample::RatioStats> = stats.iter().collect();
                ordered.sort_by(|a, b| a.ratio.partial_cmp(&b.ratio).unwrap());
                for st in ordered {
                    if st.noise.is_empty() { continue; }
                    let (n_rows, mean, med, sd, mrm, mrs, macf, mebr) = noise::subsample::summarize(st);
                    let est = r.2 * st.ratio;
                    if st.ratio == 1.0 {
                        match &r.6 {
                            Some(m) => writeln!(sf, "{}\t{}\t{n_rows}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", r.0, st.ratio, f(mean), f(med), f(sd), f(mrm), f(mrs), f(macf), f(mebr), f(est), f(m.z_map), f(m.gamma), f(m.pred_log_n), f(m.pred_upper), f(m.pred_lower), f(m.gns), f(m.gns), m.status, m.percentile)?,
                            None => writeln!(sf, "{}\t{}\t{n_rows}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t\t\t\t\t\t\t\t\t-1", r.0, st.ratio, f(mean), f(med), f(sd), f(mrm), f(mrs), f(macf), f(mebr), f(est))?,
                        }
                    } else {
                        writeln!(sf, "{}\t{}\t{n_rows}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t\t\t\t\t\t\t\t\t-1", r.0, st.ratio, f(mean), f(med), f(sd), f(mrm), f(mrs), f(macf), f(mebr), f(est))?;
                    }
                    n_written += 1;
                }
            }
            sf.flush()?;
            if !ratios.is_empty() {
                eprintln!("[sonar norm] {res} bp: depth simulation at ratios {:?}: {n_written} rows -> {}", ratios, spath.display());
            }
        }

        let noise_path = args.out_dir.join(format!("{res}.bedgraph"));
        let dens_path = args.out_dir.join(format!("{res}_density.bedgraph"));
        let mad_path = args.out_dir.join(format!("{res}_mad.bedgraph"));
        // Directional halves of the same window (HANDOFF §11): consumed per loop
        // by the rescue features, never as a .hic normalization vector.
        let up_path = args.out_dir.join(format!("{res}_up.bedgraph"));
        let dn_path = args.out_dir.join(format!("{res}_dn.bedgraph"));
        // Density-conditioned noise gradient (jukebox-hic `noise-gradient`, PR #2/#3): the same
        // gradient.tsv columns upstream writes (+ the gate flag) and a bedgraph of the summary column,
        // so the binary is self-contained for the `gradient` normalization scheme.
        let grad_path = args.out_dir.join(format!("{res}_gradient.bedgraph"));
        let gtsv_path = args.out_dir.join(format!("{res}_gradient.tsv"));
        let mut nf = BufWriter::new(File::create(&noise_path)?);
        let mut df = BufWriter::new(File::create(&dens_path)?);
        let mut mf = BufWriter::new(File::create(&mad_path)?);
        let mut uf = BufWriter::new(File::create(&up_path)?);
        let mut dnf = BufWriter::new(File::create(&dn_path)?);
        let mut gf = BufWriter::new(File::create(&grad_path)?);
        let mut gt = BufWriter::new(File::create(&gtsv_path)?);
        writeln!(gt, "chrom\tstart\tend\tdensity\tnoise\tresidual\tz_minus1\tz_self\tz_plus1\tz_max\tz_mean\tn_finite\tunmappable\tgated")?;

        // Emit in the file's chromosome order so output is deterministic.
        let mut written = 0usize;
        for c in &targets {
            let Some((name, pb, len)) = results
                .iter()
                .flatten()
                .find(|(nm, _, _)| nm == &c.name)
                .cloned()
            else {
                continue;
            };
            write_bedgraph(&mut nf, &name, res, len, &pb.noise)?;
            write_bedgraph(&mut df, &name, res, len, &pb.density)?;
            write_bedgraph(&mut mf, &name, res, len, &pb.mad)?;
            write_bedgraph(&mut uf, &name, res, len, &pb.up)?;
            write_bedgraph(&mut dnf, &name, res, len, &pb.dn)?;
            let g = noise::gradient_table(&pb.density, &pb.noise, args.gradient_fit_window, args.gradient_gate_k, args.gradient_gate_pct);
            write_bedgraph_finite(&mut gf, &name, res, len, g.summary(&args.gradient_summary))?;
            write_gradient_tsv(&mut gt, &name, res, len, &pb, &g)?;
            written += 1;
        }
        nf.flush()?;
        df.flush()?;
        mf.flush()?;
        uf.flush()?;
        dnf.flush()?;
        gf.flush()?;
        gt.flush()?;
        eprintln!(
            "[sonar norm] {res} bp: wrote {written} chromosomes -> {}",
            noise_path.display()
        );
    }
    Ok(())
}

/// bedGraph carrying only finite values (upstream gradient.bedgraph convention: bins without a
/// finite summary are omitted so `bedtools map` returns "." rather than tripping on nan).
fn write_bedgraph_finite<W: Write>(out: &mut W, chrom: &str, res: i32, chrom_len: i64, vals: &[f64]) -> Result<()> {
    for (i, v) in vals.iter().enumerate() {
        if !v.is_finite() { continue; }
        let start = i as i64 * res as i64;
        let stop = std::cmp::min((i as i64 + 1) * res as i64, chrom_len);
        writeln!(out, "{chrom} {start} {stop} {v:?}")?;
    }
    Ok(())
}

/// `gradient.tsv` as upstream writes it (every bin, %.6g-like formatting), plus the `gated` flag.
fn write_gradient_tsv<W: Write>(out: &mut W, chrom: &str, res: i32, chrom_len: i64, pb: &noise::PerBin, g: &noise::Gradient) -> Result<()> {
    let f = |v: f64| if v.is_finite() { format!("{}", (v * 1e6).round() / 1e6) } else if v.is_nan() { String::new() } else { format!("{v}") };
    for i in 0..g.z_self.len() {
        let start = i as i64 * res as i64;
        let stop = std::cmp::min((i as i64 + 1) * res as i64, chrom_len);
        writeln!(out, "{chrom}\t{start}\t{stop}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            f(pb.density[i]), f(pb.noise[i]), f(g.residual[i]), f(g.z_minus1[i]), f(g.z_self[i]), f(g.z_plus1[i]),
            f(g.z_max[i]), f(g.z_mean[i]), g.n_finite[i], g.unmappable[i], g.gated[i] as u8)?;
    }
    Ok(())
}

/// UCSC bedGraph, space separated, half-open intervals, last bin clipped.
/// `{:?}` on f64 round-trips, and prints NaN as `nan` exactly as Python does.
fn write_bedgraph<W: Write>(
    out: &mut W,
    chrom: &str,
    res: i32,
    chrom_len: i64,
    vals: &[f64],
) -> Result<()> {
    for (i, v) in vals.iter().enumerate() {
        let start = i as i64 * res as i64;
        let stop = std::cmp::min((i as i64 + 1) * res as i64, chrom_len);
        if v.is_nan() {
            writeln!(out, "{chrom} {start} {stop} nan")?;
        } else {
            writeln!(out, "{chrom} {start} {stop} {v:?}")?;
        }
    }
    Ok(())
}
