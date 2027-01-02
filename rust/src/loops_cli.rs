//! `sonar loops` — loop calling on a .hic under any named normalization.
//!
//! `--caller all` (the default) runs the HiCCUPS, SIP and Mustache ports and the
//! SONAR donut+maxima detector, merges their calls into representatives, scores
//! every representative with the unified model (ensemble.rs) and keeps those
//! above a per-map threshold. Naming a subset of callers writes their plain
//! union instead.
//!
//! The SONAR detector in this file reproduces SIP's detection stage (contrast
//! stretch, Gaussian, opening, closing, ImageJ maxima, SIP's post-filters) with
//! two deliberate changes:
//!   * tiles OVERLAP and each maximum is owned by exactly one tile's core, so a
//!     candidate never depends on where a tile boundary happened to fall;
//!   * the contrast stretch is computed once per chromosome, not per tile, so
//!     the maxima tolerance means the same thing everywhere.
//! and unions it with a HiCCUPS-style donut scan.
use anyhow::{bail, Result};
use clap::{Parser, ValueEnum};
use rayon::prelude::*;
use std::fs::File;
use std::time::Instant;
use std::io::{BufWriter, Write};

use crate::{donut, hic, hiccups, image, mustache, noise, score, sip};
use crate::image::Img;

/// How `--recenter` moves calls before features are measured (HANDOFF §55).
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Recenter {
    /// never move a call — reproduces every list published before 2026-09-16
    Off,
    /// move single-caller calls onto their reweighted-enrichment peak (±2 bins)
    Singletons,
}

#[derive(Parser, Debug, Clone)]
#[command(name = "loops", about = "Loop calling on a .hic: HiCCUPS, SIP and Mustache ports plus the \
SONAR detector, combined by the unified noise-aware score (--caller all), or any subset as a plain union")]
pub struct Args {
    #[arg(long)] pub hic: String,
    /// Base normalization for every caller. "auto" takes the first of KR, SCALE, VC the
    /// map carries -- the same order `sonar add-norm` composes on.
    #[arg(long, default_value = "auto")] pub norm: String,
    /// SONAR normalization contributing HIGH-CONFIDENCE EXTRAS only. Its calls
    /// are added just where the base pass found nothing, under stricter
    /// thresholds — the full SONAR call set is noisier than the base set, but
    /// its best calls are more precise than the base caller's own.
    #[arg(long = "sonar_norm", alias = "hiq_norm", alias = "jukebox_norm")] pub sonar_norm: Option<String>,
    /// BH q for the extras pass. Looser than it looks: concordance between the
    /// two detectors does the filtering, so the per-path bar need not be strict.
    #[arg(long = "sonar_q", alias = "hiq_q", alias = "jukebox_q", default_value_t = 0.01)] pub sonar_q: f64,
    /// Donut enrichment required of an extra
    #[arg(long = "sonar_enr", alias = "hiq_enr", alias = "jukebox_enr", default_value_t = 1.5)] pub sonar_enr: f32,
    /// Keep only calls the maxima path also found — i.e. require the pixel to be
    /// a local maximum, not merely Poisson-significant against its donut. A
    /// significant pixel that is not focal is usually part of a stripe or a
    /// domain corner. Rescues HCT116 (F1 16.9 -> 27.6, level with HiCCUPS) but
    /// costs 1.4-4.0 F1 on H1 in-situ, H1 Micro-C and GM12878, so it is an
    /// option rather than the default.
    #[arg(long = "focal_only", default_value_t = false)] pub focal_only: bool,
    /// Accept extras found by EITHER detector. Off by default: an extra called
    /// by both the donut test and the corner/maxima test is ~2.6x more likely to
    /// be real (58.7% vs 25.9% donut-only, measured held-out on GM12878), and it
    /// is the only criterion that separated true extras from false ones — every
    /// per-call score sat at AUC 0.52-0.56 because they all read the same matrix.
    #[arg(long = "sonar_any_path", alias = "hiq_any_path", alias = "jukebox_any_path", default_value_t = false)] pub sonar_any_path: bool,
    /// Cap on how many extras to add (0 = uncapped)
    #[arg(long = "extra_max", default_value_t = 0)] pub extra_max: usize,
    #[arg(long, default_value_t = 10000)] pub res: i32,
    /// Max anchor separation to consider, in bins
    #[arg(long, default_value_t = 200)] pub band: u32,
    /// Exclude pairs closer than this many bins to the diagonal (SIP's -d)
    #[arg(long, default_value_t = 6)] pub diag: u32,
    #[arg(long, default_value_t = 1.5)] pub gauss: f64,
    #[arg(long = "min_r", default_value_t = 2.0)] pub min_r: f64,
    #[arg(long = "max_r", default_value_t = 2.0)] pub max_r: f64,
    /// Maxima tolerance, in stretched [0,1] units
    #[arg(long, default_value_t = 0.02)] pub tol: f32,
    /// Reject a candidate with this many zero pixels in its 5x5 neighbourhood
    #[arg(long = "nb_zero", default_value_t = 6)] pub nb_zero: usize,
    #[arg(long, default_value_t = 0.01)] pub sat: f64,
    /// Empirical FDR level against the control-offset null
    #[arg(long, default_value_t = 0.01)] pub fdr: f64,
    /// Minimum apscore, applied before the FDR cutoff (SIP uses 1.2)
    #[arg(long = "min_apscore", default_value_t = 1.2)] pub min_apscore: f32,
    /// maxima | donut | union
    #[arg(long, default_value = "union")] pub mode: String,

    /// Which caller(s) to run:
    ///   all      — every caller below, combined into the SONAR loops list by the
    ///              `--ensemble` filtering, each call tagged with its source (default)
    ///   sonar    — the donut+maxima union with SONAR extras alone (alias: jbloops)
    ///   hiccups  — the donut scan alone (HiCCUPS-style)
    ///   sip      — the faithful SIP port
    ///   mustache — the faithful Mustache port
    /// Comma-separated combinations are accepted, e.g. `--caller sip,mustache`.
    /// `--dump_feats` is written only on the `all` path.
    #[arg(long, default_value = "all")] pub caller: String,

    /// Drop calls whose noisiest anchor exceeds this multiple of the map's
    /// MEDIAN per-bin SONAR noise. 0 (the default) disables; 0.5 was the
    /// cross-validated rule, selected on 8 of 9 benchmark maps. Applies to the
    /// plain-union output only (`--legacy_union`, or a subset of callers).
    #[arg(long = "filter_noise", default_value_t = 0.0)] pub filter_noise: f64,

    /// SIP maxima noise tolerance (its `-t`). Lower = more permissive.
    #[arg(long = "sip_t", default_value_t = 2800.0)] pub sip_t: f64,
    /// Mustache q-value threshold (its `-pt`). Higher = more permissive.
    #[arg(long = "mustache_pt", default_value_t = 0.1)] pub mustache_pt: f64,
    /// HiCCUPS per-stratum FDR (its `-f`). Higher = more permissive.
    #[arg(long = "hiccups_fdr", default_value_t = 0.10)] pub hiccups_fdr: f64,
    /// HiCCUPS: the four per-stratum FDRs must sum below this (stock 0.02).
    /// Raising it loosens far more than --hiccups_fdr does, which saturates:
    /// fdr 0.10 -> 0.40 moved call count only +11.8% on Rao 5 kb.
    #[arg(long = "hiccups_fdrsum", default_value_t = 0.02)] pub hiccups_fdrsum: f64,
    /// HiCCUPS enrichment over h and v (stock 1.5)
    #[arg(long = "hiccups_t1", default_value_t = 1.5)] pub hiccups_t1: f64,
    /// HiCCUPS enrichment over bl and donut (stock 1.75)
    #[arg(long = "hiccups_t2", default_value_t = 1.75)] pub hiccups_t2: f64,
    /// HiCCUPS enrichment over bl OR donut (stock 2.0)
    #[arg(long = "hiccups_t3", default_value_t = 2.0)] pub hiccups_t3: f64,
    /// With --caller all the default output is the SONAR loops list: one unified score over every
    /// call (HANDOFF §45p/q); `--ensemble rescue` gives the §45k vote+rescue list instead, and
    /// --legacy_union restores the plain union of all callers.
    #[arg(long = "legacy_union", default_value_t = false)] pub legacy_union: bool,
    /// Rescue model spec (feature=coef lines); the default is compiled into the binary.
    /// `builtin` is the model compiled into the binary. Read only by `--ensemble rescue`.
    #[arg(long = "rescue_model", default_value = "builtin")] pub rescue_model: String,
    /// How `--caller all` builds the SONAR loops list: `unified` (default; HANDOFF §45p — one score for
    /// every call, weak vote members dropped and strong singletons admitted at the model's threshold)
    /// or `rescue` (§45k — the >=2-of-4 vote kept whole, plus noise-filtered rescued singletons).
    #[arg(long = "ensemble", default_value = "unified")] pub ensemble: String,
    /// Unified model file (`threshold=`, `intercept=`, `feature=coef` lines). `builtin` (the
    /// default) is v3, compiled into the binary, so no file has to travel with it.
    #[arg(long = "unified_model", default_value = "builtin")] pub unified_model: String,
    /// Override the unified model's threshold.
    #[arg(long = "unified_t")] pub unified_t: Option<f64>,

    /// Set the unified threshold PER MAP so that this fraction of vote members (>=2 callers)
    /// is retained, instead of using the model's fixed `threshold=` line. 0 = off.
    ///
    /// Why this is the default (HANDOFF §68): the fixed thresholds were calibrated by the §51
    /// 50 %-rule, whose wrong-partner null shifts the anchor separation and is therefore not a
    /// valid control — the "null" outscores the real calls at larger shifts. Vote retention needs
    /// no validator at all: it is read off this map's own agreement structure. On the Rao-2017
    /// HCT116 RAD21-degron the marginal calls admitted down to 90 % retention are ~78 % cohesin
    /// dependent against a 13.8 % control, so the fixed 0.48 was leaving real loops behind.
    ///
    /// `--unified_t` still wins if given, and 0 restores the model's own threshold.
    #[arg(long = "vote_retention", default_value_t = 0.90)] pub vote_retention: f64,
    /// Extra external caller lists to add as voters, `name:path` (repeatable). bedpe-like TSV:
    /// chrom start1 end1 chrom2 start2 end2 ...; `#` comments; bins = start / res; `chr` prefix optional.
    #[arg(long = "extra_calls")] pub extra_calls: Vec<String>,
    /// Write every external-caller representative (kept or not) with its raw pixel features,
    /// composition and posterior to this TSV — the evaluation can then be run on the binary's own features.
    #[arg(long = "dump_feats")] pub dump_feats: Option<String>,
    /// Posterior cut for rescuing a single-caller call.
    #[arg(long = "rescue_p", default_value_t = 0.5)] pub rescue_p: f64,
    /// Label-free standardization reference for the rescue features: singletons | called.
    #[arg(long = "std_ref", default_value = "singletons")] pub std_ref: String,
    /// Noise-filter strength applied to RESCUED calls (max anchor noise > k*median drops it).
    #[arg(long = "rescue_noise_k", default_value_t = 0.5)] pub rescue_noise_k: f64,

    /// Move single-caller calls onto the pixel that maximises the noise-reweighted donut
    /// enrichment, within 2 bins (HANDOFF §55). 87-88 % of single-caller calls sit off their
    /// own enrichment peak on both GM12878 and HFFc6; re-centring them raises independently
    /// validated precision (16.8 → 41.4 % on Rao, 16.5 → 28.3 % on HFFc6) while VOTE members
    /// are flat to slightly worse, so only singletons are moved. `off` reproduces every list
    /// published before 2026-09-16.
    ///
    /// Only the REPORTED coordinate moves: features, posteriors and the threshold calibration
    /// are all computed at the caller's original pixel, so a list produced with `singletons`
    /// and one produced with `off` contain the same calls with the same scores and differ only
    /// in where each single-caller loop is placed. In `--dump_feats` this means the coordinates
    /// are the re-centred ones while the feature columns describe the original pixel.
    #[arg(long, value_enum, default_value_t = Recenter::Singletons)]
    pub recenter: Recenter,
    /// Arm D: covariate-grouped thresholds (HANDOFF §4 noise-weighted FDR) from a
    /// text spec with `boundaries=...` and `weights=...` lines.
    /// The covariate is the loop-facing directional anchor noise, computed from the
    /// map on the fly. Off by default: byte-identical to the validated port.
    #[arg(long = "hiccups_ihw")] pub hiccups_ihw: Option<String>,
    /// Arm D fitting: dump every scanned HiCCUPS pixel with its covariate to this
    /// binary file (see hiccups::run_chrom_ihw for the record layout).
    #[arg(long = "hiccups_emit_pixels")] pub hiccups_emit_pixels: Option<String>,
    /// Donut peak half-width and window half-width, in bins.
    ///
    /// A wider donut (p=4, w=12) measured better on BOTH H1 assays
    /// (in-situ F1 24.8 -> 29.5) but WORSE on held-out HFFc6 (53.2 -> 51.3).
    /// Kept at HiCCUPS's published p=2, w=5: within ~2 F1 of the H1 optimum and
    /// better on the map that took no part in the tuning. Widening is a
    /// two-map optimum, not a real one.
    #[arg(long = "donut_p", default_value_t = 2)] pub donut_p: isize,
    #[arg(long = "donut_w", default_value_t = 5)] pub donut_w: isize,
    /// BH q-value for the donut path
    #[arg(long = "donut_q", default_value_t = 0.01)] pub donut_q: f64,
    /// Enrichment a pixel must clear against donut / lower-left / horizontal /
    /// vertical. HiCCUPS applies these ON TOP of the FDR; without them the FDR
    /// alone calls two orders of magnitude too many pixels.
    ///
    /// On a deep map the FDR is NOT the binding constraint — sweeping q over six
    /// orders of magnitude moved the call count only 2x, while enrichment moved
    /// it 3x. Effect size is what limits when power is high, so this threshold
    /// is the one that matters, and the right value differs by ASSAY (measured
    /// optimum 2.0 on in-situ Hi-C, 3.0 on Micro-C). Left at 0 it is calibrated
    /// per map from control offsets rather than fixed.
    #[arg(long = "enr_donut", default_value_t = 0.0)] pub enr_donut: f32,
    /// Target false-positive rate for the auto-calibrated enrichment threshold
    #[arg(long = "enr_fdr", default_value_t = 0.01)] pub enr_fdr: f64,
    /// Minimum expected RAW COUNTS in the donut neighbourhood. Below this the
    /// enrichment ratio is dominated by sampling noise — measured, the most
    /// enriched donut calls are ~0% true because they are all low-lambda. This
    /// is the constraint that makes the Poisson meaningful; the enrichment
    /// floor alone selects against real loops.
    /// Default 10 chosen on the GM12878 depth ladder: best or near-best at
    /// 250M/500M/1B/2B, and the curve is flat between 10 and 15, so one value
    /// transfers across an 8x depth range.
    #[arg(long = "min_lambda", default_value_t = 10.0)] pub min_lambda: f32,
    /// Floor for the calibrated enrichment cut. HiCCUPS's published donut and
    /// lower-left threshold; calibration may raise it but never go below.
    #[arg(long = "enr_floor", default_value_t = 2.0)] pub enr_floor: f32,
    /// Use (o+1)/(e+1) instead of a plain o/e for the image and corner scores.
    ///
    /// OFF by default because it was measured not to help here: expected never
    /// falls below ~3.9 inside a 1 Mb band on a deep map, so the +1 mostly damps
    /// real contrast — H1 in-situ F1 27.93 -> 26.62, Micro-C 28.02 -> 27.96.
    /// Turn it ON where expected does get small: a shallow map, a finer
    /// resolution, or a --band well beyond 1 Mb. The donut path is unaffected
    /// either way; it sums observed and expected separately rather than
    /// averaging ratios.
    #[arg(long = "pseudocount", default_value_t = false)] pub pseudocount: bool,
    #[arg(long = "enr_ll", default_value_t = 2.0)] pub enr_ll: f32,
    #[arg(long = "enr_hv", default_value_t = 1.5)] pub enr_hv: f32,
    /// Merge donut calls within this many bins into one loop
    #[arg(long = "merge_radius", default_value_t = 2)] pub merge_radius: usize,
    #[arg(long, value_delimiter = ',')] pub chroms: Option<Vec<String>>,
    #[arg(long)] pub out: String,
    #[arg(long)] pub threads: Option<usize>,
    #[arg(long, default_value_t = false)] pub verbose: bool,
}

struct Cand {
    chrom: String,
    i: usize,
    j: usize,
    raw: f32,
    s: Option<score::Scores>,
    /// donut-path statistics, when this pixel was scanned
    d: Option<donut::DonutScore>,
    /// bit 1 = proposed by maxima detection, bit 2 = by the donut scan
    src: u8,
}

const TOL: usize = 2;
const STORE_FLOOR: f32 = 1.5;
const MINSEP_BINS: usize = 2;
const TILE: usize = 1024;
/// Smallest stride worth scanning. The tile loop does O(tile * band) work but only ADVANCES
/// `core = tile - 2*MARGIN - band` bins, so a fixed tile collapses as the band grows: at
/// 5 kb with --band 900 the core was 12 bins, i.e. ~99 % of every tile was re-scanned by the
/// next one, and the base caller took 91 min where HiCCUPS took 112 s. Growing the tile
/// restores the stride. 256 is chosen so every band that fitted comfortably before keeps its
/// EXACT previous tiling (core stays >= 256 up to band 656 at TILE 1024), which matters
/// because the empirical-null sampler below keys off tile-LOCAL coordinates: re-tiling
/// changes which pixels sample the null, so it is not a free no-op.
const CORE_MIN: usize = 256;
// The widest FDR control sits at +-40, its corner blocks at a further +-10, and
// each block spans +-2 — so a scored candidate needs 52 px of context. The
// margin covers that, which is why it is not simply the filter footprint.
const MARGIN: usize = 56;

pub fn run(a: Args) -> Result<()> {
    if let Some(t) = a.threads {
        rayon::ThreadPoolBuilder::new().num_threads(t).build_global().ok();
    }
    let f = hic::HicFile::open(&a.hic)?;
    if !f.resolutions.contains(&a.res) {
        bail!("resolution {} bp not in {} (available: {:?})", a.res, a.hic, f.resolutions);
    }
    // NOTE: no eager check on a.norm here — it may be the sentinel "auto",
    // which is resolved below. Validating before resolution rejected "auto"
    // outright, and explicit --norm hid it.
    let avail = f.norm_names(a.res)?;
    let chroms: Vec<String> = match &a.chroms {
        Some(c) => c.clone(),
        None => f.chromosomes.iter()
            .filter(|c| !matches!(c.name.as_str(), "ALL"|"All"|"M"|"MT"|"Y"|"chrM"|"chrY"))
            .map(|c| c.name.clone()).collect(),
    };
    let band = a.band;
    let res = a.res;
    let base_norm = if a.norm == "auto" {
        crate::vectors::pick_base_norm(&avail).ok_or_else(|| anyhow::anyhow!(
            "--norm auto: {} carries none of {:?} at {} bp (available: {:?}); name one, or NONE for raw",
            a.hic, crate::vectors::BASE_NORM_CANDIDATES, a.res, avail))?
    } else { a.norm.clone() };
    // NONE = raw counts; valid everywhere and never listed in a .hic norm index. Anything
    // else only has to exist in the file.
    if base_norm != "NONE" && !avail.iter().any(|n| *n == base_norm) {
        bail!("normalization '{base_norm}' not in {} at {} bp; available: {:?} (plus NONE = raw)",
              a.hic, a.res, avail);
    }
    eprintln!("[sonar loops] base normalization: {base_norm}");

    // legacy spelling: "hiq" (the tool's previous name) means the SONAR caller
    let want: Vec<String> = if a.caller == "all" {
        vec!["hiccups".into(), "sip".into(), "mustache".into(), "sonar".into()]
    } else {
        a.caller
            .split(',')
            .map(|s| match s.trim().to_lowercase().as_str() {
                "jbloops" | "hiq" => "sonar".to_string(), // pre-rename spellings
                other => other.to_string(),
            })
            .collect()
    };
    for c in &want {
        if !matches!(c.as_str(), "sonar" | "hiq" | "hiccups" | "sip" | "mustache") {
            bail!("unknown --caller '{c}'; expected sonar, hiccups, sip, mustache or all");
        }
    }

    // Callers that are complete reimplementations run on their own terms: SIP
    // and Mustache each define their own normalisation, tiling and statistics,
    // so they are NOT routed through the donut/maxima pass.
    let mut external: Vec<(String, Call)> = Vec::new();

    // SIP, Mustache and HiCCUPS are independent of each other and of one another's
    // chromosomes, so all (caller, chromosome) pairs are one flat work list. Previously each
    // caller looped its chromosomes serially and the callers ran one after another: measured
    // on GM12878 at 5 kb, the per-chromosome times summed to 191.9s against a 192.8s wall, so
    // there was no chromosome-level parallelism at all, and a small chromosome left most of
    // the pool idle (mustache parallelises BLOCKS, and chr22 has only ~9 of them).
    //
    // Results are reassembled in the original order -- every sip call in chromosome order,
    // then mustache, then hiccups -- so the downstream dedup sees exactly the sequence it saw
    // before and the output is unchanged.
    let sip_on = want.iter().any(|c| c == "sip");
    let mus_on = want.iter().any(|c| c == "mustache");
    let hic_on = want.iter().any(|c| c == "hiccups");

    let sip_p = sip::Params { res, thresh: a.sip_t, ..Default::default() };
    let mus_p = mustache::Params { distance_px: band as usize, pt: a.mustache_pt, ..Default::default() };
    let ihw = match &a.hiccups_ihw { Some(path) => Some(read_ihw_spec(path)?), None => None };
    let hp = hiccups::Params { band: band as usize, fdr: a.hiccups_fdr,
                               fdrsum: a.hiccups_fdrsum, t1: a.hiccups_t1,
                               t2: a.hiccups_t2, t3: a.hiccups_t3, ihw,
                               ..hiccups::Params::for_resolution(res) };
    let need_dir = hp.ihw.is_some() || a.hiccups_emit_pixels.is_some();
    // --hiccups_emit_pixels streams to one shared writer, which cannot be shared across
    // threads; that path stays serial.
    let hic_parallel = hic_on && a.hiccups_emit_pixels.is_none();

    let mut jobs: Vec<(u8, usize)> = Vec::new();
    for (ci, _) in chroms.iter().enumerate() {
        if sip_on { jobs.push((0, ci)); }
        if mus_on { jobs.push((1, ci)); }
        if hic_parallel { jobs.push((2, ci)); }
    }
    // biggest chromosomes first: with a flat list the long poles must start early or they
    // become the tail
    let clen: Vec<i64> = chroms.iter()
        .map(|ch| f.chromosomes.iter().find(|x| &x.name == ch).map(|c| c.length).unwrap_or(0))
        .collect();
    jobs.sort_by_key(|&(k, ci)| (std::cmp::Reverse(clen[ci]), k));

    // A caller that fails on a chromosome used to leave only a line in the log,
    // and the run finished looking complete. Collect them and say so at the end.
    let failures: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let t_all = Instant::now();
    let done: Vec<(u8, usize, Vec<(String, Call)>)> = jobs
        .par_iter()
        .map(|&(kind, ci)| {
            let ch = &chroms[ci];
            let mut out: Vec<(String, Call)> = Vec::new();
            match kind {
                0 => match sip::run_chrom(&f, ch, res, &base_norm, &sip_p, 0) {
                    Ok(ls) => for l in ls {
                        let (i, j) = (l.x.min(l.y), l.x.max(l.y));
                        out.push(("sip".into(), Call { chrom: ch.clone(), i, j, src: 0,
                            p_donut: f64::NAN, enr_min: f32::NAN, lambda: f32::NAN,
                            apscore: l.apscore as f32, regional: l.regional as f32 }));
                    },
                    Err(e) => { eprintln!("[sip] {ch}: {e}"); failures.lock().unwrap().push(format!("sip:{ch}")); }
                },
                1 => match mustache::run_chrom(&f, ch, res, &base_norm, &mus_p) {
                    Ok(ls) => for l in ls {
                        let (i, j) = (l.bin1.min(l.bin2), l.bin1.max(l.bin2));
                        out.push(("mustache".into(), Call { chrom: ch.clone(), i, j, src: 0,
                            p_donut: l.q, enr_min: f32::NAN, lambda: f32::NAN,
                            apscore: f32::NAN, regional: l.scale as f32 }));
                    },
                    Err(e) => { eprintln!("[mustache] {ch}: {e}"); failures.lock().unwrap().push(format!("mustache:{ch}")); }
                },
                _ => {
                    let dir = if need_dir {
                        f.chromosomes.iter().find(|x| &x.name == ch)
                            .and_then(|c| dir_tracks(&f, ch, res, c.length))
                    } else { None };
                    if need_dir && dir.is_none() {
                        eprintln!("[hiccups] {ch}: no directional track (chromosome shorter than the window?) -- stock thresholds");
                    }
                    let dref = dir.as_ref().map(|(u, d)| (u.as_slice(), d.as_slice()));
                    match hiccups::run_chrom_ihw(&f, ch, res, &base_norm, &hp, dref, None) {
                        Ok(ls) => for l in ls {
                            out.push(("hiccups".into(), Call { chrom: ch.clone(), i: l.i, j: l.j, src: 0,
                                p_donut: l.fdr_sum, enr_min: (l.observed as f64 / l.e_donut) as f32,
                                lambda: l.e_donut as f32,
                                apscore: f32::NAN, regional: l.num_collapsed as f32 }));
                        },
                        Err(e) => { eprintln!("[hiccups] {ch}: {e}"); failures.lock().unwrap().push(format!("hiccups:{ch}")); }
                    }
                }
            }
            (kind, ci, out)
        })
        .collect();

    let mut n_by = [0usize; 3];
    for kind in 0..3u8 {
        for ci in 0..chroms.len() {
            if let Some((_, _, v)) = done.iter().find(|(k, c, _)| *k == kind && *c == ci) {
                n_by[kind as usize] += v.len();
                external.extend(v.iter().cloned());
            }
        }
    }
    if sip_on { eprintln!("[sip] {} calls", n_by[0]); }
    if mus_on { eprintln!("[mustache] {} calls", n_by[1]); }
    if hic_parallel { eprintln!("[hiccups] {} calls", n_by[2]); }
    eprintln!("[sonar loops] external callers finished in {:.1}s", t_all.elapsed().as_secs_f32());

    if hic_on && !hic_parallel {
        let mut emit: Option<BufWriter<File>> = match &a.hiccups_emit_pixels {
            Some(p) => Some(BufWriter::new(File::create(p)?)),
            None => None,
        };
        let t = Instant::now();
        let mut n = 0usize;
        for ch in &chroms {
            let dir = if need_dir {
                f.chromosomes.iter().find(|x| &x.name == ch)
                    .and_then(|c| dir_tracks(&f, ch, res, c.length))
            } else { None };
            let dref = dir.as_ref().map(|(u, d)| (u.as_slice(), d.as_slice()));
            let eref: Option<&mut dyn Write> = emit.as_mut().map(|w| w as &mut dyn Write);
            match hiccups::run_chrom_ihw(&f, ch, res, &base_norm, &hp, dref, eref) {
                Ok(ls) => { n += ls.len(); for l in ls {
                    external.push(("hiccups".into(), Call { chrom: ch.clone(), i: l.i, j: l.j, src: 0,
                        p_donut: l.fdr_sum, enr_min: (l.observed as f64 / l.e_donut) as f32,
                        lambda: l.e_donut as f32,
                        apscore: f32::NAN, regional: l.num_collapsed as f32 })); } }
                Err(e) => { eprintln!("[hiccups] {ch}: {e}"); failures.lock().unwrap().push(format!("hiccups:{ch}")); }
            }
        }
        eprintln!("[hiccups] {} calls in {:.1}s", n, t.elapsed().as_secs_f32());
    }

    {
        let mut fl = failures.lock().unwrap().clone();
        fl.sort();
        if !fl.is_empty() {
            eprintln!("[sonar loops] WARNING: {} caller/chromosome job(s) FAILED and contribute no calls: {}",
                      fl.len(), fl.join(", "));
        }
    }
    for spec in &a.extra_calls {
        let (name, path) = spec.split_once(':').ok_or_else(|| anyhow::anyhow!("--extra_calls expects name:path, got {spec}"))?;
        let has_chr = chroms.iter().any(|c| c.starts_with("chr"));
        let mut n = 0usize;
        for line in std::fs::read_to_string(path)?.lines() {
            if line.starts_with('#') || line.trim().is_empty() { continue; }
            let t: Vec<&str> = line.split('\t').collect();
            if t.len() < 6 || t[0] != t[3] { continue; }
            let (Ok(s1), Ok(s2)) = (t[1].parse::<i64>(), t[4].parse::<i64>()) else { continue };
            let mut ch = t[0].to_string();
            if has_chr && !ch.starts_with("chr") { ch = format!("chr{ch}"); }
            if !has_chr { ch = ch.trim_start_matches("chr").to_string(); }
            if !chroms.contains(&ch) { continue; }
            let (i, j) = ((s1 / res as i64) as usize, (s2 / res as i64) as usize);
            let (i, j) = (i.min(j), i.max(j));
            if j - i < 2 || j - i > band as usize { continue; }
            external.push((name.to_string(), Call { chrom: ch, i, j, src: 0, p_donut: f64::NAN, enr_min: f32::NAN, lambda: f32::NAN, apscore: f32::NAN, regional: f32::NAN }));
            n += 1;
        }
        eprintln!("[{name}] {n} calls read from {path}");
    }

    let run_donut_pass = want.iter().any(|c| c == "sonar");
    let mut base: Vec<Call> = if run_donut_pass {
        call_pass(&a, &chroms, &base_norm, a.donut_q, a.enr_donut, res, band)?
    } else {
        Vec::new()
    };
    if a.focal_only {
        let before = base.len();
        base.retain(|c| c.src & 1 != 0);
        eprintln!("[sonar loops] --focal_only: {} -> {} calls", before, base.len());
    }
    eprintln!("[sonar loops] base: {} calls ({} both, {} maxima-only, {} donut-only)",
        base.len(),
        base.iter().filter(|c| c.src == 3).count(),
        base.iter().filter(|c| c.src == 1).count(),
        base.iter().filter(|c| c.src == 2).count());

    // extras: SONAR-normalized calls where the base pass found nothing, stricter bar
    let mut extras: Vec<Call> = Vec::new();
    if want.iter().any(|c| c == "sonar") {
    if let Some(jn) = &a.sonar_norm {
        if !avail.iter().any(|n| n == jn) {
            bail!("SONAR normalization '{jn}' not in {}; available: {:?}", a.hic, avail);
        }
        let jb = call_pass(&a, &chroms, jn, a.sonar_q, a.sonar_enr, res, band)?;
        let mut occupied: std::collections::HashSet<(String, usize, usize)> =
            std::collections::HashSet::new();
        for c in &base {
            for dx in 0..=(2 * TOL) {
                for dy in 0..=(2 * TOL) {
                    occupied.insert((c.chrom.clone(), (c.i + dx).saturating_sub(TOL),
                                                      (c.j + dy).saturating_sub(TOL)));
                }
            }
        }
        let n_before = jb.len();
        let mut novel: Vec<Call> = jb.into_iter()
            .filter(|c| !occupied.contains(&(c.chrom.clone(), c.i, c.j)))
            // concordance: both background models must independently call it
            .filter(|c| a.sonar_any_path || c.src == 3)
            .collect();
        let _ = n_before;
        // best first, so a cap keeps the most confident
        novel.sort_by(|x, y| x.p_donut.partial_cmp(&y.p_donut).unwrap_or(std::cmp::Ordering::Equal));
        if a.extra_max > 0 { novel.truncate(a.extra_max); }
        eprintln!("[sonar loops] {jn}: {} extras added (q<={}, enrichment>={}, {})",
            novel.len(), a.sonar_q, a.sonar_enr,
            if a.sonar_any_path { "either path" } else { "BOTH paths required" });
        extras = novel;
    }
    }

    // ---- SONAR loops (default for --caller all): vote ∪ filtered rescue -------------
    if !a.legacy_union && (a.caller == "all" || !a.extra_calls.is_empty()) {   // ensemble path also when extra voters are supplied
        // the SONAR voter is the base pass PLUS any --sonar_norm extras (they were only reaching the union path)
        let mut sonar_calls = base.clone();
        sonar_calls.extend(extras.iter().cloned());
        return sonar_loops_output(&a, &f, &chroms, res, &base_norm, &sonar_calls, &external);
    }

    // One list, so the noise filter sees every call regardless of which caller
    // produced it.
    let mut all: Vec<(String, Call)> = Vec::new();
    for c in &base {
        let lbl = match c.src { 3 => "base_both", 1 => "base_maxima", _ => "base_donut" };
        all.push((lbl.to_string(), c.clone()));
    }
    for c in &extras { all.push(("sonar_extra".to_string(), c.clone())); }
    for (t, c) in &external { all.push((t.clone(), c.clone())); }
    let before = all.len();

    let mut dropped = 0usize;
    if a.filter_noise > 0.0 {
        let t0 = Instant::now();
        let mut tracks: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
        for ch in &chroms {
            if let Some(c) = f.chromosomes.iter().find(|x| &x.name == ch) {
                if let Some(tr) = noise_track(&f, ch, res, c.length) {
                    tracks.insert(ch.clone(), tr);
                }
            }
        }
        dropped = filter_by_noise(&mut all, &tracks, a.filter_noise);
        eprintln!(
            "[sonar loops] noise filter k={:.2}: {} -> {} calls ({} dropped) in {:.1}s",
            a.filter_noise, before, all.len(), dropped, t0.elapsed().as_secs_f32()
        );
    }

    // The callers run in parallel, so arrival order differs from run to run.
    // Order by chromosome (as requested), position, then source.
    let chrom_rank = |c: &str| chroms.iter().position(|x| x == c).unwrap_or(usize::MAX);
    all.sort_by(|(ta, ca), (tb, cb)| {
        (chrom_rank(&ca.chrom), ca.i, ca.j, ta.as_str()).cmp(&(chrom_rank(&cb.chrom), cb.i, cb.j, tb.as_str()))
    });
    let mut w = BufWriter::new(File::create(&a.out)?);
    writeln!(w, "#chrom\tstart1\tend1\tchrom2\tstart2\tend2\tsource\tp_donut\tenr_min\tlambda\tapscore\tregional\tpaths")?;
    for (tag, c) in &all {
        writeln!(w, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3e}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}",
            c.chrom, c.i as i64 * res as i64, (c.i as i64 + 1) * res as i64,
            c.chrom, c.j as i64 * res as i64, (c.j as i64 + 1) * res as i64, tag,
            c.p_donut, c.enr_min, c.lambda, c.apscore, c.regional, c.src)?;
    }
    eprintln!("[sonar loops] wrote {} calls from {:?}{}",
        all.len(), want,
        if dropped > 0 { format!(" (noise filter removed {dropped})") } else { String::new() });
    Ok(())
}

/// (p-values of every tested pixel, their lambda strata, and the binding
/// enrichment measured at CONTROL offsets — the empirical null for effect size)
type Tested = (Vec<f32>, Vec<u8>, Vec<f32>);
/// One reported loop, with the statistics that justified it.
#[derive(Clone, Debug)]
pub struct Call {
    pub chrom: String,
    pub i: usize,
    pub j: usize,
    /// bit 1 = maxima path, bit 2 = donut path
    pub src: u8,
    pub p_donut: f64,
    /// the BINDING enrichment: the weakest of the four neighbourhood ratios
    pub enr_min: f32,
    pub apscore: f32,
    pub regional: f32,
    pub lambda: f32,
}

/// One complete calling pass over a single normalization: maxima detection with
/// SIP's corner FDR, plus the donut scan with stratified BH, unioned.
fn call_pass(a: &Args, chroms: &[String], norm: &str, q: f64, enr_donut: f32,
             res: i32, band: u32) -> Result<Vec<Call>> {
    let parts: Vec<(Vec<Cand>, Tested)> = chroms.par_iter().filter_map(|ch| {
        match detect(&a.hic, ch, res, band, a, norm, enr_donut) {
            Ok(v) => Some(v),
            Err(e) => { eprintln!("[sonar loops] {ch} ({norm}): {e}"); None }
        }
    }).collect();
    let mut cands: Vec<Cand> = Vec::new();
    let (mut all_p, mut all_s, mut all_c): (Vec<f32>, Vec<u8>, Vec<f32>) =
        (Vec::new(), Vec::new(), Vec::new());
    for (c, (p, st, ct)) in parts {
        cands.extend(c); all_p.extend(p); all_s.extend(st); all_c.extend(ct);
    }
    // Effect-size cut from the control null, unless the user fixed it.
    //
    // Calibration may only TIGHTEN. Letting it go below HiCCUPS's published
    // thresholds is what produced the over-calling: on HCT116 the null put the
    // cut at 1.85, under the established 2.0, and precision fell to 12% against
    // HiCCUPS's 37%. The null measures a false-positive RATE per pixel, which
    // says nothing about whether the resulting effect size is biologically
    // meaningful — so the published value is the floor and the null can only
    // raise it.
    let enr_cut = if enr_donut > 0.0 { enr_donut } else {
        let mut v = all_c.clone();
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let calibrated = if v.is_empty() { a.enr_floor } else {
            let k = (((v.len() as f64) * (1.0 - a.enr_fdr)) as usize).min(v.len() - 1);
            v[k]
        };
        calibrated.max(a.enr_floor).max(STORE_FLOOR)
    };
    eprintln!("[sonar loops] {norm}: enrichment cut {:.2} ({}), null n={}", enr_cut,
        if enr_donut > 0.0 { "fixed" } else if enr_cut <= a.enr_floor { "floored" }
        else { "calibrated" }, all_c.len());
    cands.retain(|c| c.d.map_or(true, |d| {
        let e = donut::enrichment(&d);
        e.iter().cloned().fold(f32::INFINITY, f32::min) >= enr_cut
    }));

    let ctrl: Vec<f32> = cands.iter().filter_map(|c| c.s.as_ref()).flat_map(|s| s.controls).collect();
    let ctrl_reg: Vec<f32> = cands.iter().filter_map(|c| c.s.as_ref()).flat_map(|s| s.controls_reg).collect();
    let cut = score::fdr_cutoff(&ctrl, a.fdr);
    let cut_reg = score::fdr_cutoff(&ctrl_reg, a.fdr);

    let thr = donut::bh_thresholds(&all_p, &all_s, q);
    let mut keep_donut = vec![false; cands.len()];
    for i in 0..cands.len() {
        if let Some(d) = cands[i].d {
            let st = donut::lambda_stratum(d.lambda) as u8;
            if d.p_value <= *thr.get(&st).unwrap_or(&0.0) { keep_donut[i] = true; }
        }
    }
    let mut bychrom: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
    for i in 0..cands.len() { if keep_donut[i] { bychrom.entry(cands[i].chrom.as_str()).or_default().push(i); } }
    let mut merged = vec![false; cands.len()];
    for (_, idxs) in bychrom {
        let pts: Vec<(usize, usize, f64)> =
            idxs.iter().map(|i| (cands[*i].i, cands[*i].j, cands[*i].d.unwrap().p_value)).collect();
        for k in donut::merge_peaks(&pts, a.merge_radius) { merged[idxs[k]] = true; }
    }
    let mut best: std::collections::HashMap<(String, usize, usize), Call> =
        std::collections::HashMap::new();
    for (idx, c) in cands.iter().enumerate() {
        let pm = c.s.as_ref().map_or(false, |s|
            s.apscore > a.min_apscore && s.apscore > cut && s.regional > cut_reg);
        let pd = merged[idx];
        if !(pm || pd) { continue; }
        let src = (if pm { 1 } else { 0 }) | (if pd { 2 } else { 0 });
        let (pv, lam, enr) = c.d.map(|d| {
            let e = donut::enrichment(&d);
            (d.p_value, d.lambda, e.iter().cloned().fold(f32::INFINITY, f32::min))
        }).unwrap_or((f64::NAN, f32::NAN, f32::NAN));
        let e = best.entry((c.chrom.clone(), c.i, c.j)).or_insert(Call {
            chrom: c.chrom.clone(), i: c.i, j: c.j, src: 0,
            p_donut: f64::NAN, enr_min: f32::NAN, apscore: f32::NAN,
            regional: f32::NAN, lambda: f32::NAN });
        e.src |= src;
        if pv.is_finite() && !(e.p_donut < pv) { e.p_donut = pv; e.lambda = lam; e.enr_min = enr; }
        if let Some(sr) = c.s.as_ref() {
            if !(e.apscore > sr.apscore) { e.apscore = sr.apscore; e.regional = sr.regional; }
        }
    }
    Ok(best.into_values().collect())
}

fn detect(path: &str, chrom: &str, res: i32, band: u32, a: &Args, norm: &str,
          enr_donut: f32) -> Result<(Vec<Cand>, Tested)> {
    let t0 = Instant::now();
    let f = hic::HicFile::open(path)?;
    let nv = f.norm_vector(chrom, res, norm)?;
    let contacts = f.band_contacts(chrom, res, band)?;
    let nbins = nv.len();
    if nbins == 0 { return Ok((Vec::new(), (Vec::new(), Vec::new(), Vec::new()))); }

    // normalized counts, then observed/expected against this map's own decay
    let mut sum = vec![0f64; band as usize + 1];
    let mut cnt = vec![0f64; band as usize + 1];
    let mut norm_c: Vec<(u32, u32, f32)> = Vec::with_capacity(contacts.len());
    for c in &contacts {
        let (i, j) = (c.bin1 as usize, c.bin2 as usize);
        if i >= nbins || j >= nbins { continue; }
        let (vi, vj) = (nv[i], nv[j]);
        if !(vi.is_finite() && vj.is_finite() && vi > 0.0 && vj > 0.0) { continue; }
        let d = (j as i64 - i as i64).unsigned_abs() as usize;
        if d > band as usize { continue; }
        let v = c.count as f64 / (vi * vj);
        sum[d] += v; cnt[d] += 1.0;
        norm_c.push((c.bin1, c.bin2, v as f32));
    }
    // expected uses every bin pair at that distance, not just the non-zero ones,
    // so empty pixels pull the expectation down as they should
    let usable: Vec<bool> = nv.iter().map(|v| v.is_finite() && *v > 0.0).collect();
    let mut npairs = vec![0f64; band as usize + 1];
    for d in 0..=band as usize {
        let mut n = 0f64;
        for i in 0..nbins.saturating_sub(d) {
            if usable[i] && usable[i + d] { n += 1.0; }
        }
        npairs[d] = n;
    }
    let expected: Vec<f64> = (0..=band as usize)
        .map(|d| if npairs[d] > 0.0 { sum[d] / npairs[d] } else { 0.0 }).collect();

    // global stretch bounds from the whole band, so tiles are comparable
    let oe_of = |v: f64, e: f64| -> f64 {
        if a.pseudocount { (v + 1.0) / (e + 1.0) } else if e > 0.0 { v / e } else { 0.0 }
    };
    let mut oe_all: Vec<f32> = Vec::with_capacity(norm_c.len());
    for (i, j, v) in &norm_c {
        let d = (*j as i64 - *i as i64).unsigned_abs() as usize;
        if expected[d] > 0.0 { oe_all.push(oe_of(*v as f64, expected[d]) as f32); }
    }
    if oe_all.is_empty() { return Ok((Vec::new(), (Vec::new(), Vec::new(), Vec::new()))); }
    oe_all.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let frac = (a.sat / 200.0).clamp(0.0, 0.49);
    let lo = oe_all[((oe_all.len() - 1) as f64 * frac) as usize];
    let hi = oe_all[((oe_all.len() - 1) as f64 * (1.0 - frac)) as usize];
    let span = (hi - lo).max(1e-6);

    // sparse lookup for tile assembly
    // store NORMALIZED OBSERVED, not a ratio: the donut path needs the raw
    // scale, and the image path needs a ratio. Deriving both from one stored
    // value keeps them consistent and removes a multiply-back.
    let mut by_bin: std::collections::HashMap<(u32, u32), f32> =
        std::collections::HashMap::with_capacity(norm_c.len() * 2);
    for (i, j, v) in &norm_c {
        let d = (*j as i64 - *i as i64).unsigned_abs() as usize;
        if expected[d] <= 0.0 { continue; }
        by_bin.insert((*i, *j), *v);
    }

    let mut tile = TILE;
    while tile.saturating_sub(2 * MARGIN + band as usize) < CORE_MIN && tile < (1 << 16) {
        tile *= 2;
    }
    let core = tile.saturating_sub(2 * MARGIN + band as usize);
    if core == 0 { bail!("band {band} too large for tile {tile}"); }
    let mut out = Vec::new();
    let mut tp: Vec<f32> = Vec::new();
    let mut ts: Vec<u8> = Vec::new();
    let mut tc: Vec<f32> = Vec::new();
    let mut s = 0usize;
    while s < nbins {
        let end = (s + tile).min(nbins);
        let tw = end - s;
        if tw < 2 * MARGIN { break; }
        let own_lo = if s == 0 { 0 } else { MARGIN };
        let own_hi = if end == nbins { tw } else { (MARGIN + core).min(tw) };
        let mut raw = Img::new(tw, tw);      // ratio, for the image + corner scores
        let mut nobs = Img::new(tw, tw);     // normalized observed, for the donut
        for y in 0..tw {
            for x in 0..tw {
                let (bi, bj) = (s + x.min(y), s + x.max(y));
                let d = bj - bi;
                if d > band as usize || d < MINSEP_BINS { continue; }
                let v = by_bin.get(&(bi as u32, bj as u32)).copied().unwrap_or(0.0);
                nobs.set(x, y, v);
                raw.set(x, y, oe_of(v as f64, expected[d]) as f32);
            }
        }
        // integral images for the donut path: sums are taken over normalized
        // observed and expected separately, not over O/E (see donut.rs)
        let (mut obs_t, mut exp_t) = (Img::new(tw, tw), Img::new(tw, tw));
        if a.mode != "maxima" {
            for y in 0..tw {
                for x in 0..tw {
                    let d = (x as i64 - y as i64).unsigned_abs() as usize;
                    // exp_t must be populated ONLY where obs is defined. Filling
                    // the near-diagonal band with its (large) expectation while
                    // obs is zero there deflates every lambda and makes almost
                    // every pixel significant.
                    if d < MINSEP_BINS || d > band as usize { continue; }
                    exp_t.set(x, y, expected[d] as f32);
                    obs_t.set(x, y, nobs.at(x, y));
                }
            }
            let oi = donut::Integral::new(&obs_t.v, tw, tw);
            let ei = donut::Integral::new(&exp_t.v, tw, tw);
            let pr = donut::DonutParams { p: a.donut_p, w: a.donut_w };
            // Each tile owns its core rows. The first tile also owns the rows
            // before its core and the last tile the rows after it: those bins
            // belong to no other tile, and leaving them out meant the first
            // MARGIN bins of every chromosome (and whatever the last tile held
            // past its core) were never tested. Neighbourhood sums are clipped
            // at the tile edge there, observed and expected alike.
            let lo = own_lo;
            let hi = own_hi;
            for x in lo..hi {
                let ymax = (x + band as usize).min(tw.saturating_sub(1));
                for y in (x + a.diag as usize)..=ymax {
                    if y >= tw { break; }
                    let ov = obs_t.at(x, y);
                    if ov <= 0.0 { continue; }
                    let (bi, bj) = (s + x, s + y);
                    let nf = if bi < nbins && bj < nbins { nv[bi] * nv[bj] } else { 1.0 };
                    let sc = donut::score_pixel(&oi, &ei, ov, exp_t.at(x, y), nf, x, y, &pr);
                    if !(sc.lambda > 0.0) { continue; }
                    // EVERY tested pixel counts toward the multiple-testing burden
                    tp.push(sc.p_value as f32);
                    ts.push(donut::lambda_stratum(sc.lambda) as u8);
                    if sc.lambda_raw < a.min_lambda { continue; }
                    let e = donut::enrichment(&sc);
                    let emin = e.iter().cloned().fold(f32::INFINITY, f32::min);
                    // empirical null for EFFECT SIZE: the same statistic at a
                    // displaced position, sampled sparsely. Self-calibrating
                    // across assays, where a fixed constant is not.
                    // Key the sample off the GENOMIC bins, not the tile-local ones. `x` is
                    // already restricted to this tile's core, so each genomic pixel is
                    // considered exactly once across tiles and the sampled set no longer
                    // depends on where tile boundaries fall. With the tile-local `(x + y)`
                    // form, changing TILE silently re-calibrated the enrichment cut and moved
                    // borderline calls (152/161 shared on chr21+22 when the tile grew).
                    if (bi + bj) % 32 == 0 {
                        let (cx, cy) = (x + 25, y + 25);
                        if cx + 12 < tw && cy + 12 < tw {
                            let cs = donut::score_pixel(&oi, &ei, obs_t.at(cx, cy),
                                        exp_t.at(cx, cy), nf, cx, cy, &pr);
                            let ce = donut::enrichment(&cs);
                            let cm = ce.iter().cloned().fold(f32::INFINITY, f32::min);
                            if cm.is_finite() { tc.push(cm); }
                        }
                    }
                    // low storage floor; the calibrated cut is applied later
                    if !(emin >= STORE_FLOOR) { continue; }
                    if enr_donut > 0.0 && !(e[0] >= enr_donut && e[1] >= a.enr_ll
                         && e[2] >= a.enr_hv && e[3] >= a.enr_hv) { continue; }
                    out.push(Cand { chrom: chrom.to_string(), i: s + x, j: s + y,
                                    raw: raw.at(x, y), s: None, d: Some(sc), src: 2 });
                }
            }
        }
        if a.mode == "donut" {
            if end == nbins { break; }
            s += core;
            continue;
        }
        let mut im = raw.clone();
        for p in im.v.iter_mut() { *p = ((*p - lo) / span).clamp(0.0, 1.0); }
        image::sip_filter(&mut im, a.gauss, a.min_r, a.max_r);
        for (mx, my) in image::find_maxima_above(&im, a.tol, 1e-6) {
            // own only the core, so overlap does not double-report
            let (lx, hy) = (mx.min(my), mx.max(my));
            if lx < own_lo || lx >= own_hi { continue; }
            let d = hy - lx;
            if d < a.diag as usize || d > band as usize { continue; }
            // re-centre on the RAW image within 5x5, as SIP does
            let (mut bx, mut by, mut bv) = (lx, hy, raw.at(lx, hy));
            for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    let nx = lx as isize + dx; let ny = hy as isize + dy;
                    if nx < 0 || ny < 0 || nx as usize >= tw || ny as usize >= tw { continue; }
                    let v = raw.at(nx as usize, ny as usize);
                    if v > bv { bv = v; bx = nx as usize; by = ny as usize; }
                }
            }
            // reject candidates sitting in mostly-empty neighbourhoods
            let mut zeros = 0usize;
            for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    let nx = bx as isize + dx; let ny = by as isize + dy;
                    if nx < 0 || ny < 0 || nx as usize >= tw || ny as usize >= tw { zeros += 1; continue; }
                    if raw.at(nx as usize, ny as usize) <= 0.0 { zeros += 1; }
                }
            }
            if zeros >= a.nb_zero { continue; }
            let (gi, gj) = (s + bx.min(by), s + bx.max(by));
            if gj - gi < a.diag as usize { continue; }
            // score on the RAW O/E tile, not the enhanced one: the filters exist
            // to find peaks, not to be measured
            let Some(sc) = score::score(&raw, bx, by) else { continue };
            out.push(Cand { chrom: chrom.to_string(), i: gi, j: gj, raw: bv,
                            s: Some(sc), d: None, src: 1 });
        }
        if end == nbins { break; }
        s += core;
    }
    if a.verbose {
        eprintln!("[sonar loops] {chrom}: {} candidates in {:.1}s", out.len(), t0.elapsed().as_secs_f64());
    }
    Ok((out, (tp, ts, tc)))
}

/// Per-bin SONAR noise for one chromosome, at the loop-calling resolution.
///
/// This is the same statistic `sonar norm` writes; computing it here keeps the
/// filter self-contained rather than requiring a separate track file.
/// The SONAR loops list (HANDOFF §45j). Per chromosome: dedup all four callers' calls
/// into representatives, vote, collect single-caller representatives with their
/// features; then standardize the features on THIS map (label-free), score with the
/// frozen model, rescue at p >= rescue_p, and drop rescued calls at noisy anchors.
fn sonar_loops_output(
    a: &Args, f: &hic::HicFile, chroms: &[String], res: i32, base_norm: &str,
    base: &[Call], external: &[(String, Call)],
) -> Result<()> {
    use crate::ensemble;
    let std_ref = match a.std_ref.as_str() {
        "singletons" => ensemble::StdRef::Singletons,
        "called" => ensemble::StdRef::AllCalled,
        other => bail!("--std_ref {other}: expected singletons or called"),
    };
    let t0 = Instant::now();
    // group calls per chromosome per caller (the SONAR caller = base calls, tag "sonar")
    let mut per: std::collections::HashMap<String, std::collections::HashMap<String, Vec<Call>>> = Default::default();
    for c in base { per.entry(c.chrom.clone()).or_default().entry("sonar".into()).or_default().push(c.clone()); }
    for (t, c) in external { per.entry(c.chrom.clone()).or_default().entry(t.clone()).or_default().push(c.clone()); }
    let mut vote_out: Vec<(String, Call, f64)> = Vec::new();
    let mut sing: Vec<((String, usize, usize), [f64; ensemble::NF], String, Call)> = Vec::new();
    // last element is r0, the caller's pre-re-centring pixel (see the push below)
    let mut allf: Vec<([f64; ensemble::NF], ensemble::Composition, String, Call, bool, (usize, usize))> = Vec::new();
    let mut n_vote = 0usize;
    let mut n_recentered = 0usize;
    let mut n_blocked = 0usize;
    for ch in chroms {
        let Some(callers) = per.get(ch) else { continue };
        let Some(cinfo) = f.chromosomes.iter().find(|x| &x.name == ch) else { continue };
        let n_bins = ((cinfo.length + res as i64 - 1) / res as i64) as usize;
        let rb = match ensemble::RowBand::build(f, ch, res, base_norm, n_bins) {
            Ok(rb) => rb,
            Err(e) => { eprintln!("[sonar loops] {ch}: {e}"); continue; }
        };
        // anchor weights for the reweighted enrichment features (HANDOFF §53), from this map's own noise track
        let l = noise_track(f, ch, res, cinfo.length).map(|n| ensemble::anchor_weights(&n));
        let r = ensemble::chrom_pass(&rb, callers, l.as_deref(), a.recenter == Recenter::Singletons, a.diag as usize);
        n_vote += r.n_vote;
        n_recentered += r.n_recentered;
        n_blocked += r.n_recenter_blocked;
        vote_out.extend(r.loops);
        for (q, feats, tag, call) in r.singleton_feats { sing.push(((ch.clone(), q.0, q.1), feats, tag, call)); }
        // keep r0, the caller's ORIGINAL pixel: `call` carries the re-centred coordinate, and
        // without r0 the move is unrecoverable from the dump, forcing a second --recenter off
        // run to diff against (which cannot be paired reliably -- `tag` is only the caller
        // combination, not an identifier).
        for (r0, feats, comp, tag, call, is_single) in r.all_feats { allf.push((feats, comp, tag, call, is_single, r0)); }
    }
    if a.recenter == Recenter::Singletons {
        eprintln!("[sonar loops] re-centred {n_recentered} single-caller calls onto their \
                   reweighted-enrichment peak (±{} bins; --recenter off to disable); \
                   {n_blocked} left in place because the peak was another call or inside --diag",
                  ensemble::RECENTER_R);
    }
    if a.ensemble == "unified" {
        return unified_output(a, res, &allf, n_vote, t0);
    } else if a.ensemble != "rescue" {
        bail!("--ensemble {}: expected unified or rescue", a.ensemble);
    }
    // reference set for standardization
    let feats: Vec<[f64; ensemble::NF]> = sing.iter().map(|s| s.1).collect();
    let reference: Vec<bool> = match std_ref {
        ensemble::StdRef::Singletons => vec![true; feats.len()],
        ensemble::StdRef::AllCalled => bail!("--std_ref called is not implemented in the binary yet; use singletons"),
    };
    let model = ensemble::Model::load(&a.rescue_model, ensemble::BUILTIN_RESCUE_MODEL)?;
    let post = ensemble::score(&model, &feats, &reference);
    // noise tracks for the rescued-tier filter
    let mut tracks: std::collections::HashMap<String, Vec<f64>> = Default::default();
    let mut allnoise: Vec<f64> = Vec::new();
    for ch in chroms {
        if let Some(c) = f.chromosomes.iter().find(|x| &x.name == ch) {
            if let Some(tr) = noise_track(f, ch, res, c.length) {
                allnoise.extend(tr.iter().cloned().filter(|v| v.is_finite()));
                tracks.insert(ch.clone(), tr);
            }
        }
    }
    allnoise.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = if allnoise.is_empty() { f64::INFINITY } else { allnoise[allnoise.len() / 2] };
    let mut rescued: Vec<(String, Call, f64)> = Vec::new();
    let (mut n_resc, mut n_filt) = (0usize, 0usize);
    for (((ch, x, y), _, tag, call), p) in sing.iter().zip(&post) {
        if *p < a.rescue_p { continue; }
        n_resc += 1;
        let keep = match tracks.get(ch) {
            Some(tr) if *x < tr.len() && *y < tr.len() && tr[*x].is_finite() && tr[*y].is_finite() =>
                tr[*x].max(tr[*y]) <= a.rescue_noise_k * med,
            _ => false,
        };
        if !keep { n_filt += 1; continue; }
        rescued.push((tag.clone(), call.clone(), *p));
    }
    eprintln!("[sonar loops] SONAR loops: {} vote members + {} rescued of {} single-caller calls \
({} rescued then removed by the noise filter, k={:.2}) in {:.1}s",
        n_vote, rescued.len(), sing.len(), n_filt, a.rescue_noise_k, t0.elapsed().as_secs_f32());
    let _ = n_resc;
    let mut w = BufWriter::new(File::create(&a.out)?);
    writeln!(w, "#chrom\tstart1\tend1\tchrom2\tstart2\tend2\tsource\tp_donut\tenr_min\tlambda\tapscore\tregional\tpaths\tp_rescue")?;
    for (tag, c, p) in vote_out.iter().chain(rescued.iter()) {
        writeln!(w, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3e}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}",
            c.chrom, c.i as i64 * res as i64, (c.i as i64 + 1) * res as i64,
            c.chrom, c.j as i64 * res as i64, (c.j as i64 + 1) * res as i64, tag,
            c.p_donut, c.enr_min, c.lambda, c.apscore, c.regional, c.src,
            if p.is_finite() { format!("{p:.3}") } else { "NA".to_string() })?;
    }
    eprintln!("[sonar loops] wrote {} SONAR loops", vote_out.len() + rescued.len());
    Ok(())
}

/// Unified SONAR loops (HANDOFF §45p): score every external-caller representative with one model
/// (pixel features standardized on this map's singletons + caller composition) and keep those at or
/// above the model's threshold. Vote members can be dropped; singletons can be admitted.
fn unified_output(
    a: &Args, res: i32, allf: &[([f64; crate::ensemble::NF], crate::ensemble::Composition, String, Call, bool, (usize, usize))], n_vote: usize, t0: Instant,
) -> Result<()> {
    use crate::ensemble;
    let model = ensemble::Model::load(&a.unified_model, ensemble::BUILTIN_UNIFIED_MODEL)?;
    // the 50 %-rule threshold is calibrated per resolution (HANDOFF §51, §54)
    let feats: Vec<[f64; ensemble::NF]> = allf.iter().map(|r| r.0).collect();
    let comps: Vec<ensemble::Composition> = allf.iter().map(|r| r.1.clone()).collect();
    let reference: Vec<bool> = allf.iter().map(|r| r.4).collect();   // standardize on singletons
    let post = ensemble::score_unified(&model, &feats, &comps, &reference);
    // Threshold: explicit override, else per-map vote retention, else the model's fixed line.
    let t = if let Some(v) = a.unified_t {
        eprintln!("[sonar loops] unified threshold {v:.2} (--unified_t)");
        v
    } else if a.vote_retention > 0.0 {
        let mut vp: Vec<f64> = allf.iter().zip(&post).filter(|((_, _, _, _, s, _), _)| !*s)
            .map(|(_, p)| *p).filter(|p| p.is_finite()).collect();
        if vp.is_empty() {
            // A map too sparse to produce any >=2-caller agreement cannot support the rule.
            // Fall back to the model's fixed threshold rather than failing the run, so a depth
            // series degrades to "few/no calls" instead of erroring out at its bottom rungs.
            let v = model.threshold_for(res).unwrap_or(0.5);
            eprintln!("[sonar loops] WARNING: no vote members (>=2 callers) on this map — \
                       --vote_retention cannot be applied; falling back to {v:.2}");
            v
        } else {
            vp.sort_by(|x, y| x.partial_cmp(y).unwrap());
            // keep the top `vote_retention` of vote members -> cut at the (1-r) quantile
            let q = ((1.0 - a.vote_retention) * vp.len() as f64).floor() as usize;
            let v = vp[q.min(vp.len() - 1)];
            eprintln!("[sonar loops] unified threshold {v:.3} (per-map, retains {:.0}% of {} vote members)",
                      100.0 * a.vote_retention, vp.len());
            v
        }
    } else {
        let v = model.threshold_for(res).ok_or_else(|| anyhow::anyhow!(
            "unified model {} has no threshold= line and neither --unified_t nor --vote_retention given",
            a.unified_model))?;
        let src = if model.threshold_by_res.iter().any(|(r, _)| *r == res) {
            format!("calibrated at {} bp", res)
        } else {
            format!("model default — NOT calibrated at {} bp; --unified_t to override", res)
        };
        eprintln!("[sonar loops] unified threshold {v:.2} ({src})");
        v
    };
    if let Some(path) = &a.dump_feats {
        let mut d = BufWriter::new(File::create(path)?);
        // Genomic coordinates, not bin indices: the first six columns are a valid bedpe
        // record, identical in convention to the emitted loop list, so the dump can be fed
        // straight to bedtools/juicer. start1_orig / start2_orig are the caller's pixel
        // BEFORE re-centring (they equal start1 / start2 unless a single-caller call moved);
        // they sit at the end so the bedpe prefix stays clean. NOTE the feature columns are
        // computed at the ORIGINAL pixel, not the reported one -- re-centring moves only the
        // reported coordinate (ensemble.rs, §55).
        writeln!(d, "#chrom\tstart1\tend1\tchrom2\tstart2\tend2\ttag\tis_single\tS1_donut\tS1_ll\tS1_h\tS1_v\tS5_asym\tS5_term\tn_ext\tis_sonar\tis_hiccups\tis_sip\tis_mustache\tp_unified\tcallers\t{}\tstart1_orig\tstart2_orig", ensemble::FEATURE_NAMES[6..].join("\t"))?;
        let bp = |b: usize| b as i64 * res as i64;
        for ((f, c, tag, call, is_single, r0), p) in allf.iter().zip(&post) {
            writeln!(d, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}\t{}\t{}",
                call.chrom, bp(call.i), bp(call.i) + res as i64,
                call.chrom, bp(call.j), bp(call.j) + res as i64,
                tag, *is_single as u8, f[0], f[1], f[2], f[3], f[4], f[5],
                c.n_ext, c.has("sonar") as u8, c.has("hiccups") as u8, c.has("sip") as u8, c.has("mustache") as u8, p, c.callers.join("+"),
                f[6..].iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join("\t"),
                bp(r0.0), bp(r0.1))?;
        }
        eprintln!("[sonar loops] wrote features of {} representatives to {path}", allf.len());
    }
    let (mut kept_vote, mut dropped, mut added, mut n_single) = (0usize, 0usize, 0usize, 0usize);
    let mut w = BufWriter::new(File::create(&a.out)?);
    writeln!(w, "#chrom\tstart1\tend1\tchrom2\tstart2\tend2\tsource\tp_donut\tenr_min\tlambda\tapscore\tregional\tpaths\tp_unified")?;
    for ((_, _, tag, c, is_single, _), p) in allf.iter().zip(&post) {
        if *is_single { n_single += 1; }
        if *p < t { if !*is_single { dropped += 1; } continue; }
        if *is_single { added += 1; } else { kept_vote += 1; }
        writeln!(w, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3e}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:.3}",
            c.chrom, c.i as i64 * res as i64, (c.i as i64 + 1) * res as i64,
            c.chrom, c.j as i64 * res as i64, (c.j as i64 + 1) * res as i64, tag,
            c.p_donut, c.enr_min, c.lambda, c.apscore, c.regional, c.src, p)?;
    }
    eprintln!("[sonar loops] SONAR loops (unified, t={t:.2}): {kept_vote} of {n_vote} vote members kept ({dropped} dropped) + {added} of {n_single} single-caller calls admitted, in {:.1}s",
        t0.elapsed().as_secs_f32());
    eprintln!("[sonar loops] wrote {} SONAR loops", kept_vote + added);
    Ok(())
}

/// Up/down halves of the noise window for one chromosome (Arm D covariate).
fn dir_tracks(f: &hic::HicFile, chrom: &str, res: i32, len: i64) -> Option<(Vec<f64>, Vec<f64>)> {
    let window_bp = noise::default_window_bp(res);
    if len < window_bp {
        return None;
    }
    let w = std::cmp::max(1, (window_bp / res as i64) as usize);
    let n_bins = ((len + res as i64 - 1) / res as i64) as usize;
    let contacts = f.band_contacts(chrom, res, w as u32).ok()?;
    if contacts.is_empty() {
        return None;
    }
    let band = noise::Band::build(&contacts, n_bins);
    let pb = noise::per_bin(&band, w);
    Some((pb.up, pb.dn))
}

/// `boundaries=b1,b2,...` and `weights=w0,w1,...` lines, as fit_ihw.py writes them.
fn read_ihw_spec(path: &str) -> Result<hiccups::Ihw> {
    let text = std::fs::read_to_string(path)?;
    let (mut b, mut w) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("boundaries=") {
            b = v.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse::<f64>()).collect::<std::result::Result<Vec<_>, _>>()?;
        } else if let Some(v) = line.strip_prefix("weights=") {
            w = v.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse::<f64>()).collect::<std::result::Result<Vec<_>, _>>()?;
        }
    }
    if w.is_empty() || b.len() + 1 != w.len() {
        bail!("ihw spec {path}: need len(weights) == len(boundaries)+1, got {} and {}", w.len(), b.len());
    }
    Ok(hiccups::Ihw { boundaries: b, weights: w })
}

pub(crate) fn noise_track(f: &hic::HicFile, chrom: &str, res: i32, len: i64) -> Option<Vec<f64>> {
    let window_bp = noise::default_window_bp(res);
    if len < window_bp {
        return None;
    }
    let w = std::cmp::max(1, (window_bp / res as i64) as usize);
    let n_bins = ((len + res as i64 - 1) / res as i64) as usize;
    let contacts = f.band_contacts(chrom, res, w as u32).ok()?;
    if contacts.is_empty() {
        return None;
    }
    let band = noise::Band::build(&contacts, n_bins);
    let n = noise::per_bin(&band, w).noise;
    Some(n)
}

/// Master-list filter: drop a call when its NOISIEST anchor exceeds
/// `k * median(finite bin noise)` for that chromosome's map.
///
/// Validated leave-one-map-out across nine maps: +4.03 F1 over the unfiltered
/// union, against +0.41 for the same rule on bin density and +0.00 for dropping
/// calls at random. The noise metric is heavy-tailed, so the median (not the
/// mean) sets the scale.
pub fn filter_by_noise(
    calls: &mut Vec<(String, Call)>,
    tracks: &std::collections::HashMap<String, Vec<f64>>,
    k: f64,
) -> usize {
    let mut all: Vec<f64> = Vec::new();
    for v in tracks.values() {
        all.extend(v.iter().filter(|x| x.is_finite()).copied());
    }
    if all.is_empty() {
        return 0;
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = all[all.len() / 2];
    let cut = k * median;
    let before = calls.len();
    calls.retain(|(_, c)| match tracks.get(&c.chrom) {
        Some(t) => {
            let a = t.get(c.i as usize).copied().unwrap_or(f64::INFINITY);
            let b = t.get(c.j as usize).copied().unwrap_or(f64::INFINITY);
            // a non-finite anchor means the window could not be estimated there
            a.is_finite() && b.is_finite() && a.max(b) <= cut
        }
        None => true, // no track for this chromosome: leave its calls alone
    });
    before - calls.len()
}
