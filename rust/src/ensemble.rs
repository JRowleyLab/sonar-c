//! SONAR loops: the ensemble list (HANDOFF §45j).
//!
//! ```text
//!   SONAR loops = (>=2-of-4 vote among HiCCUPS, SIP, Mustache, SONAR)          §40
//!              ∪ (single-caller calls rescued by the frozen arm-B model:
//!                 KR directional enrichment + pair-directional connectivity)  §45h–i
//!                with the anchor-noise filter applied to the RESCUED tier     §41
//! ```
//!
//! Every statistic here reproduces the validated Python exactly
//! (`analysis/loop_features.py`, `analysis/pair_directional.py`,
//! `analysis/build_strategies.py`, `analysis/sonar_loops_eval.py`):
//!
//! * calls are deduplicated ONCE (greedy, sorted order, ±TOL bins) into
//!   representatives; agreement is counted on representatives;
//! * S1 = log10(centre / mean background) over the four HiCCUPS-style
//!   directions in a 15×15 window of KR observed values, present pixels only;
//! * S5 = the Fig. 2c directional signature evaluated between the two anchors:
//!   each anchor's O/E excess toward the partner vs the mirror segment away
//!   (`asym`), and up to the partner vs past it (`term`); O/E from the
//!   chromosome's own distance expectation, missing pixels counting as zero,
//!   band-limited exactly as the Python was;
//! * features are standardized label-free by the median/IQR of a reference set
//!   computed on THIS map, then scored by frozen logistic coefficients;
//! * the noise filter drops a rescued call when max(anchor noise) exceeds
//!   k × the map's median bin noise.

use std::collections::{HashMap, HashSet};

use anyhow::{bail, Result};

use crate::hic::HicFile;
use crate::loops_cli::Call;

pub const TOL: usize = 2;
/// The models the binary ships with (`--unified_model builtin`, `--rescue_model builtin`).
pub const BUILTIN_UNIFIED_MODEL: &str = include_str!("../models/sonar_unified_v3.txt");
pub const BUILTIN_RESCUE_MODEL: &str = include_str!("../models/sonar_loops_model.txt");
/// Pixel features per representative (HANDOFF §53): 0–3 S1 at e=0 over every present background
/// pixel (the v1 definition), 4–5 S5, 6–9 S1 at e=0 over anchor-weighted background pixels only,
/// 10–13 S1 at e=+0.5, 14–17 S1 at e=+1.0 (the SONAR reweighting, analytic from the noise track —
/// `analysis/loop_features.py`).
pub const NF: usize = 18;
/// `ll` is the LOWER-LEFT quadrant: dx > 0, dy < 0 — larger first anchor, smaller second, the
/// quadrant NEAREST the diagonal, matching `donut.rs::nb` kind 1 and HiCCUPS. It is kept as a
/// distinct feature precisely because that is where domain/stripe signal sits, so a pixel riding
/// on a domain corner looks different there than in the rest of the background.
///
/// FIXED 2026-09-16: this was `dx < 0 && dy > 0`, the quadrant on the OPPOSITE side, away from
/// the diagonal. Because the four categories partition the background, that error moved two
/// features at once — the mislabelled quadrant AND the `donut` mean that excluded it — so every
/// model fitted before this date was fitted on different quantities. `ref/sonar_unified_v2.txt`
/// and its 0.53 / 0.50 thresholds predate the fix and must be refitted before the binary's
/// posteriors mean what they claim; `analysis/cross_map_validate.py` carries the same rule and
/// is a separate decision, since changing it moves the yardstick for every published number.
pub const FEATURE_NAMES: [&str; NF] = ["S1_donut_e+0.0", "S1_ll_e+0.0", "S1_h_e+0.0", "S1_v_e+0.0", "S5_asym_e0.0_real", "S5_term_e0.0_real",
    "S1L_donut_e+0.0", "S1L_ll_e+0.0", "S1L_h_e+0.0", "S1L_v_e+0.0",
    "S1_donut_e+0.5", "S1_ll_e+0.5", "S1_h_e+0.5", "S1_v_e+0.5",
    "S1_donut_e+1.0", "S1_ll_e+1.0", "S1_h_e+1.0", "S1_v_e+1.0"];
/// clamp of the per-pixel log10 reweighting: 2 anchors × 3 log2 units (hic_norm max_log2_fold)
pub const MAXL2: f64 = 3.0 * std::f64::consts::LOG10_2;
const W: isize = 7;
const BAND: usize = 500;
const SHIFT_MIN_BG: usize = 5;

/// A rescue model: frozen logistic coefficients on named features.
#[derive(Debug, Clone)]
pub struct Model {
    pub intercept: f64,
    pub features: Vec<String>,
    pub coef: Vec<f64>,
    /// decision threshold on the posterior (unified model files carry `threshold=`)
    pub threshold: Option<f64>,
    /// per-resolution overrides from `threshold_res<BP>=` lines. The 50 %-rule
    /// threshold is a property of the resolution the score was calibrated at
    /// (HANDOFF §51): 0.53 at 10 kb, 0.50 at 5 kb. Empty = use `threshold`.
    pub threshold_by_res: Vec<(i32, f64)>,
}

impl Model {
    /// `intercept=…` then one `feature=coef` line per feature; `#` comments.
    pub fn read(path: &str) -> Result<Model> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("reading model {path}: {e}"))?;
        Model::parse(&text, path)
    }

    /// `builtin` resolves to the model compiled into the binary, so a default
    /// run needs no file on disk; anything else is a path.
    pub fn load(spec: &str, builtin: &str) -> Result<Model> {
        if spec.eq_ignore_ascii_case("builtin") {
            Model::parse(builtin, "builtin")
        } else {
            Model::read(spec)
        }
    }

    pub fn parse(text: &str, path: &str) -> Result<Model> {
        let mut m = Model { intercept: 0.0, features: Vec::new(), coef: Vec::new(),
                            threshold: None, threshold_by_res: Vec::new() };
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let (k, v) = line.split_once('=').ok_or_else(|| anyhow::anyhow!("bad model line: {line}"))?;
            let v: f64 = v.trim().parse()?;
            match k.trim() {
                "intercept" => m.intercept = v,
                "threshold" => m.threshold = Some(v),
                name if name.starts_with("threshold_res") => {
                    let res: i32 = name["threshold_res".len()..].parse()
                        .map_err(|_| anyhow::anyhow!("bad resolution in model line: {line}"))?;
                    m.threshold_by_res.push((res, v));
                }
                name => { m.features.push(name.to_string()); m.coef.push(v); }
            }
        }
        if m.features.is_empty() { bail!("model {path}: no features"); }
        Ok(m)
    }

    /// Decision threshold for this resolution: the `threshold_res<BP>=` entry when the
    /// model carries one, else the resolution-independent `threshold=`. A model with no
    /// entry for `res` falls back rather than failing, so an older model file still works.
    pub fn threshold_for(&self, res: i32) -> Option<f64> {
        self.threshold_by_res.iter().find(|(r, _)| *r == res).map(|(_, v)| *v)
            .or(self.threshold)
    }
}

/// Which pixels define the label-free standardization on this map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StdRef {
    /// single-caller calls only (bed-free; the CLI default)
    Singletons,
    /// every caller's calls
    AllCalled,
}

/// KR-normalized band of one chromosome with row-wise sorted access.
pub struct RowBand {
    pub n: usize,
    rows: Vec<Vec<(u32, f32)>>,
    /// mean KR value per lag over PRESENT records (the Python `bincount` expectation)
    expected: Vec<f64>,
}

impl RowBand {
    pub fn build(f: &HicFile, chrom: &str, res: i32, norm: &str, n_bins: usize) -> Result<RowBand> {
        let nv = f.norm_vector(chrom, res, norm)?;
        let contacts = f.band_contacts(chrom, res, BAND as u32)?;
        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_bins];
        let mut sum = vec![0f64; BAND + 1];
        let mut cnt = vec![0u64; BAND + 1];
        for c in &contacts {
            let (a, b) = (c.bin1 as usize, c.bin2 as usize);
            if a >= n_bins || b >= n_bins || a >= nv.len() || b >= nv.len() { continue; }
            let d = nv[a] * nv[b];
            if !d.is_finite() || d == 0.0 { continue; }
            let v = c.count as f64 / d;
            if !v.is_finite() || v <= 0.0 { continue; }
            let (i, j) = if a <= b { (a, b) } else { (b, a) };
            let lag = j - i;
            if lag > BAND { continue; }
            rows[i].push((j as u32, v as f32));
            if i != j { rows[j].push((i as u32, v as f32)); }
            sum[lag] += v;
            cnt[lag] += 1;
        }
        for r in rows.iter_mut() { r.sort_unstable_by_key(|x| x.0); }
        let expected = (0..=BAND).map(|k| if cnt[k] > 0 { sum[k] / cnt[k] as f64 } else { 0.0 }).collect();
        Ok(RowBand { n: n_bins, rows, expected })
    }

    #[inline]
    fn get(&self, i: usize, j: usize) -> Option<f64> {
        if i >= self.n || j >= self.n { return None; }
        let r = &self.rows[i];
        r.binary_search_by_key(&(j as u32), |x| x.0).ok().map(|k| r[k].1 as f64)
    }

    /// mean O/E over columns [lo, hi) of row r, missing == 0 (the Python `seg`)
    fn seg(&self, r: usize, lo: isize, hi: isize) -> f64 {
        let lo = lo.max(0) as usize;
        let hi = (hi.max(0) as usize).min(self.n);
        if hi <= lo || r >= self.n { return f64::NAN; }
        let row = &self.rows[r];
        let start = row.partition_point(|x| (x.0 as usize) < lo);
        let mut s = 0f64;
        for &(c, v) in &row[start..] {
            let c = c as usize;
            if c >= hi { break; }
            let lag = if c > r { c - r } else { r - c };
            if lag > BAND { continue; }
            let e = self.expected[lag];
            if e > 0.0 { s += v as f64 / e; }
        }
        s / (hi - lo) as f64
    }
}

/// Per-bin anchor weight L = tanh(log10(N / median N) / IQR) from a chromosome's noise track — the
/// `power` scheme's log-weight per unit exponent (hic_norm.bias_from_noise with scale=iqr, squash=tanh;
/// `loop_features.py`). NaN where the noise is not finite/positive; all NaN when < 100 usable bins.
pub fn anchor_weights(noise: &[f64]) -> Vec<f64> {
    let mut good: Vec<f64> = noise.iter().cloned().filter(|v| v.is_finite() && *v > 0.0).collect();
    if good.len() < 100 { return vec![f64::NAN; noise.len()]; }
    let med = percentile(&mut good.clone(), 50.0);
    let mut lr: Vec<f64> = good.iter().map(|v| (v / med).log10()).collect();
    let iqr = percentile(&mut lr.clone(), 75.0) - percentile(&mut lr, 25.0);
    let scale = if iqr.is_finite() && iqr > 0.0 { iqr } else { 1.0 };
    noise.iter().map(|v| if v.is_finite() && *v > 0.0 { ((v / med).log10() / scale).tanh() } else { f64::NAN }).collect()
}

/// The pixel features for (x, y), x < y (see `FEATURE_NAMES`). `l` = anchor weights of this
/// chromosome (None → the reweighted columns stay NaN). NaN where undefined.
pub fn features(rb: &RowBand, x: usize, y: usize, l: Option<&[f64]>) -> [f64; NF] {
    let mut out = [f64::NAN; NF];
    // --- S1 at e = 0: log10(centre) - log10(mean background), present pixels only
    if let Some(cv) = rb.get(x, y) {
        let mut bg: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for dx in -W..=W {
            for dy in -W..=W {
                if dx.abs().max(dy.abs()) < 2 { continue; }
                let (p, q) = (x as isize + dx, y as isize + dy);
                if p < 0 || q < 0 { continue; }
                if let Some(v) = rb.get(p as usize, q as usize) {
                    let k = if dx.abs() <= 1 { 3 } else if dy.abs() <= 1 { 2 } else if dx > 0 && dy < 0 { 1 } else { 0 };
                    bg[k].push(v);
                }
            }
        }
        if bg.iter().all(|b| b.len() >= SHIFT_MIN_BG) {
            for k in 0..4 {
                let m = bg[k].iter().sum::<f64>() / bg[k].len() as f64;
                out[k] = cv.log10() - m.log10();
            }
        }
        // --- S1 at e in {0, +0.5, +1}: SONAR reweighting applied analytically. Background pixels whose
        // anchors lack a weight are skipped (the centre needs both); >= SHIFT_MIN_BG per ring as above.
        if let Some(l) = l {
            let (lx, ly) = (l.get(x).cloned().unwrap_or(f64::NAN), l.get(y).cloned().unwrap_or(f64::NAN));
            if lx.is_finite() && ly.is_finite() {
                let sc = lx + ly;
                let mut bo: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                let mut bs: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for dx in -W..=W {
                    for dy in -W..=W {
                        if dx.abs().max(dy.abs()) < 2 { continue; }
                        let (p, q) = (x as isize + dx, y as isize + dy);
                        if p < 0 || q < 0 { continue; }
                        let (p, q) = (p as usize, q as usize);
                        let (lp, lq) = (l.get(p).cloned().unwrap_or(f64::NAN), l.get(q).cloned().unwrap_or(f64::NAN));
                        if !(lp.is_finite() && lq.is_finite()) { continue; }
                        if let Some(v) = rb.get(p, q) {
                            let k = if dx.abs() <= 1 { 3 } else if dy.abs() <= 1 { 2 } else if dx > 0 && dy < 0 { 1 } else { 0 };
                            bo[k].push(v); bs[k].push(lp + lq);
                        }
                    }
                }
                if bo.iter().all(|b| b.len() >= SHIFT_MIN_BG) {
                    for (ei, e) in [0.0f64, 0.5, 1.0].iter().enumerate() {
                        let num = cv.log10() - (e * sc).clamp(-2.0 * MAXL2, 2.0 * MAXL2);
                        for k in 0..4 {
                            let den = bo[k].iter().zip(&bs[k]).map(|(o, s)| o * 10f64.powf(-(e * s).clamp(-2.0 * MAXL2, 2.0 * MAXL2))).sum::<f64>() / bo[k].len() as f64;
                            out[6 + 4 * ei + k] = num - den.log10();
                        }
                    }
                }
            }
        }
    }
    // --- S5: directional connectivity between the anchors
    let s = y as isize - x as isize;
    let (xi, yi) = (x as isize, y as isize);
    if s >= 2 && yi + s < rb.n as isize && xi - s >= 0 {
        let f = |a: f64, b: f64| ((a + 1e-3) / (b + 1e-3)).ln();
        let tw_x = rb.seg(x, xi + 1, yi + 1);
        let aw_x = rb.seg(x, xi - s, xi);
        let beyond_x = rb.seg(x, yi + 1, yi + 1 + s);
        let tw_y = rb.seg(y, xi, yi);
        let aw_y = rb.seg(y, yi + 1, yi + 1 + s);
        let beyond_y = rb.seg(y, xi - s, xi);
        out[4] = f(tw_x, aw_x) + f(tw_y, aw_y);
        out[5] = f(tw_x, beyond_x) + f(tw_y, beyond_y);
    }
    out
}

/// numpy's default (linear-interpolated) percentile of finite values.
fn percentile(v: &mut Vec<f64>, q: f64) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() { return f64::NAN; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// Greedy dedup of pixels within ±TOL, in sorted order, with a representative map.
/// Identical to `analysis/rao_rescue.py:dedup` / `truth_multi_pool.py`.
/// Caller focality used to pick a cluster's representative pixel: HiCCUPS and SIP place the
/// pixel on the focal maximum, SONAR's caller next, Mustache (scale-space) lands +-1 bin around
/// it in a random direction. Unknown callers rank last.
pub fn caller_priority(name: &str) -> u8 {
    match name { "hiccups" => 0, "sip" => 1, "sonar" => 2, "mustache" => 3, "chromosight" => 3, "peakachu" => 3, _ => 4 }
}

/// Greedy +-TOL dedup of caller pixels into clusters; returns pixel -> representative.
///
/// pass 1: greedy clustering over sorted pixels (seed = first sorted member, as before);
/// pass 2: the representative is the member called by the MOST FOCAL caller (`priority`,
/// lower = better), ties broken by distance to the cluster's median (x, y), then smallest.
/// Taking the seed (smallest coordinates) put every representative ~half a bin upstream on
/// both axes and skewed the APA (down/up 1.20); the medoid alone left the two-member ties
/// (1.13); this rule is symmetric (1.00) and centres on the peak.
pub fn dedup_reps(pixels: &HashSet<(usize, usize)>, priority: &HashMap<(usize, usize), u8>) -> HashMap<(usize, usize), (usize, usize)> {
    let mut sorted: Vec<(usize, usize)> = pixels.iter().cloned().collect();
    sorted.sort();
    let mut kept: Vec<(usize, usize)> = Vec::new();
    let mut seed_of = HashMap::with_capacity(sorted.len());
    let mut members: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
    for q in sorted {
        let start = kept.len().saturating_sub(64);
        let r = kept[start..].iter().find(|k| (q.0 as isize - k.0 as isize).abs() <= TOL as isize
                                              && (q.1 as isize - k.1 as isize).abs() <= TOL as isize).cloned();
        let r = match r { Some(r) => r, None => { kept.push(q); q } };
        seed_of.insert(q, r);
        members.entry(r).or_default().push(q);
    }
    let pick = |m: &Vec<(usize, usize)>| -> (usize, usize) {
        let mut xs: Vec<usize> = m.iter().map(|q| q.0).collect(); xs.sort();
        let mut ys: Vec<usize> = m.iter().map(|q| q.1).collect(); ys.sort();
        let med = |v: &Vec<usize>| if v.len() % 2 == 1 { v[v.len() / 2] as f64 } else { 0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2]) as f64 };
        let (mx, my) = (med(&xs), med(&ys));
        let mut best = m[0]; let mut bk = (u8::MAX, f64::INFINITY);
        for &q in m {   // m is in sorted order, so ties keep the smallest
            let k = (*priority.get(&q).unwrap_or(&4), (q.0 as f64 - mx).abs() + (q.1 as f64 - my).abs());
            if k.0 < bk.0 || (k.0 == bk.0 && k.1 < bk.1) { bk = k; best = q; }
        }
        best
    };
    let rep_of_seed: HashMap<(usize, usize), (usize, usize)> = members.iter().map(|(s, m)| (*s, pick(m))).collect();
    seed_of.into_iter().map(|(q, s)| (q, rep_of_seed[&s])).collect()
}

/// One chromosome's SONAR loops.
///
/// `callers`: name -> calls on this chromosome (any number of callers; the three
/// external ones decide "singleton", the SONAR caller votes but does not).
/// Returns (tag, representative Call, posterior or NaN for vote members).
pub struct ChromResult {
    pub loops: Vec<(String, Call, f64)>,
    pub n_vote: usize,
    pub n_singletons: usize,
    /// how many singleton representatives `recenter_singleton` moved
    pub n_recentered: usize,
    /// moves refused because the target was another call or too near the diagonal
    pub n_recenter_blocked: usize,
    pub n_rescued: usize,
    pub n_filtered: usize,
    /// standardized features of the reference set are computed per map, so the
    /// chromosome pass returns raw features; the caller scores after pooling.
    pub singleton_feats: Vec<((usize, usize), [f64; NF], String, Call)>,
    /// every representative with >=1 external caller (vote members AND singletons), for the
    /// unified score: (pixel, S1/S5 features, composition, tag, exemplar call, is_singleton)
    pub all_feats: Vec<((usize, usize), [f64; NF], Composition, String, Call, bool)>,
}

/// Caller composition of one representative, used raw (unstandardized) by the unified model.
/// `is_<name>` works for any caller name, so extra voters (`--extra_calls`) need no code change.
#[derive(Debug, Clone)]
pub struct Composition {
    pub n_ext: u8,
    pub callers: Vec<String>,
}
impl Composition {
    pub fn has(&self, name: &str) -> bool { self.callers.iter().any(|c| c == name) }
    pub fn feature(&self, name: &str) -> Option<f64> {
        if name == "n_ext" { return Some(self.n_ext as f64); }
        name.strip_prefix("is_").map(|c| self.has(c) as u8 as f64)
    }
}

/// Search radius, in bins, for `recenter_singletons`.
pub const RECENTER_R: isize = 2;

/// Move a single-caller representative onto the pixel that maximises the NOISE-REWEIGHTED
/// donut enrichment (S1_donut at e = +1.0) within `RECENTER_R` bins.
///
/// Why only singletons, and why the reweighted enrichment (HANDOFF §55): 87-88 % of
/// single-caller representatives sit off their own enrichment peak (mean 1.3 bins) on both
/// GM12878 and HFFc6, against 35-37 % of vote members (0.47 bins). Re-centring them raises
/// independent validation — null-corrected singleton precision 16.8 → 41.4 % on Rao
/// (validated on CTCF HiChIP) and 16.5 → 28.3 % on HFFc6 (validated on its Micro-C sister) —
/// while VOTE members are flat to slightly worse (85.5 → 83.9, 77.8 → 76.7), so they are
/// never moved. Singletons already on their peak are unchanged by construction.
///
/// Returns the original pixel when nothing in the neighbourhood scores finitely.
pub fn recenter_singleton(rb: &RowBand, x: usize, y: usize, l: &[f64]) -> (usize, usize) {
    let mut best = (x, y);
    let mut best_s = f64::NEG_INFINITY;
    for dx in -RECENTER_R..=RECENTER_R {
        for dy in -RECENTER_R..=RECENTER_R {
            let (p, q) = (x as isize + dx, y as isize + dy);
            if p < 0 || q < 0 || p >= q { continue; }
            let (p, q) = (p as usize, q as usize);
            let f = features(rb, p, q, Some(l));
            // index 14 = S1_donut at e = +1.0 (see FEATURE_NAMES)
            let s = f[14];
            if s.is_finite() && s > best_s { best_s = s; best = (p, q); }
        }
    }
    best
}

pub fn chrom_pass(
    rb: &RowBand,
    callers: &HashMap<String, Vec<Call>>,
    l: Option<&[f64]>,
    recenter: bool,
    min_sep: usize,
) -> ChromResult {
    let mut all: HashSet<(usize, usize)> = HashSet::new();
    let mut priority: HashMap<(usize, usize), u8> = HashMap::new();
    for (name, calls) in callers {
        let p = caller_priority(name);
        for c in calls {
            let q = (c.i.min(c.j), c.i.max(c.j)); all.insert(q);
            let e = priority.entry(q).or_insert(p); if p < *e { *e = p; }
        }
    }
    let rep = dedup_reps(&all, &priority);
    // who called each representative
    let mut who: HashMap<(usize, usize), Vec<String>> = HashMap::new();
    let mut exemplar: HashMap<(usize, usize), Call> = HashMap::new();
    let mut order: Vec<&String> = callers.keys().collect();
    order.sort();
    for name in order {
        for c in &callers[name] {
            let r = rep[&(c.i.min(c.j), c.i.max(c.j))];
            let w = who.entry(r).or_default();
            if !w.contains(name) { w.push(name.clone()); }
            exemplar.entry(r).or_insert_with(|| { let mut e = c.clone(); e.i = r.0; e.j = r.1; e });
        }
    }
    let external = |n: &String| n != "sonar";
    let mut res = ChromResult { loops: Vec::new(), n_vote: 0, n_singletons: 0, n_recentered: 0, n_recenter_blocked: 0, n_rescued: 0, n_filtered: 0, singleton_feats: Vec::new(), all_feats: Vec::new() };
    let mut reps: Vec<_> = who.keys().cloned().collect();
    reps.sort();
    // A re-centred singleton must stay a DISTINCT call: it may not land within
    // TOL of another representative (that is the same loop by the dedup's own
    // rule, and it used to be written twice), nor of a singleton moved earlier,
    // nor closer to the diagonal than the callers were allowed to look.
    let rep_set: HashSet<(usize, usize)> = reps.iter().cloned().collect();
    let mut moved_to: HashSet<(usize, usize)> = HashSet::new();
    let near = |set: &HashSet<(usize, usize)>, m: (usize, usize), own: (usize, usize)| -> bool {
        let t = TOL as isize;
        for dx in -t..=t {
            for dy in -t..=t {
                let (p, q) = (m.0 as isize + dx, m.1 as isize + dy);
                if p < 0 || q < 0 { continue; }
                let k = (p as usize, q as usize);
                if k != own && set.contains(&k) { return true; }
            }
        }
        false
    };
    for r0 in reps {
        let w = &who[&r0];
        let n_ext = w.iter().filter(|n| external(n)).count();
        let comp = Composition { n_ext: n_ext as u8, callers: w.clone() };
        let is_single = w.len() == 1;
        // §55: only single-caller representatives are moved, and only on the reweighted
        // enrichment; vote members keep the dedup representative.
        // §55: re-centring moves the REPORTED coordinate only. Features — and therefore the
        // posterior and the label-free standardization — stay on the caller's own pixel, so the
        // v2 model and its 0.53 / 0.50 thresholds keep the exact calibration they were fitted
        // and validated with. Scoring the moved pixel instead shifts the singleton reference
        // that every feature is standardized against, which drags vote members down (measured:
        // vote kept 831 -> 711 on chr18-22) without helping singletons; that is why the moved
        // position is not re-measured here.
        let r = match (recenter && is_single, l) {
            (true, Some(lw)) => {
                let m = recenter_singleton(rb, r0.0, r0.1, lw);
                let floor = min_sep.min(r0.1 - r0.0);
                if m == r0 {
                    r0
                } else if m.1 - m.0 < floor
                    || near(&rep_set, m, r0)
                    || near(&moved_to, m, (usize::MAX, usize::MAX))
                {
                    res.n_recenter_blocked += 1;
                    r0
                } else {
                    moved_to.insert(m);
                    m
                }
            }
            _ => r0,
        };
        if r != r0 { res.n_recentered += 1; }
        let mut ex = exemplar[&r0].clone();
        if r != r0 { ex.i = r.0; ex.j = r.1; }
        let feats = features(rb, r0.0, r0.1, l);
        if n_ext >= 1 {
            let tag = if is_single { format!("single:{}", w[0]) } else { format!("vote:{}", w.join("+")) };
            res.all_feats.push((r0, feats, comp.clone(), tag, ex.clone(), is_single));
        }
        if w.len() >= 2 {
            res.n_vote += 1;
            res.loops.push((format!("vote:{}", w.join("+")), ex.clone(), f64::NAN));
        } else if n_ext == 1 {
            res.n_singletons += 1;
            res.singleton_feats.push((r0, feats, format!("rescued:{}", w[0]), ex));
        }
    }
    res
}

/// Unified score (HANDOFF §45p): pixel features standardized by median/IQR of the reference rows
/// (the map's singletons), composition features raw; returns posteriors for every row.
pub fn score_unified(model: &Model, feats: &[[f64; NF]], comps: &[Composition], reference: &[bool]) -> Vec<f64> {
    let names = FEATURE_NAMES;
    let mut med = [0f64; NF];
    let mut iqr = [1f64; NF];
    for k in 0..NF {
        let mut v: Vec<f64> = feats.iter().zip(reference).filter(|(_, &r)| r).map(|(f, _)| f[k]).collect();
        let m = percentile(&mut v.clone(), 50.0);
        let q75 = percentile(&mut v.clone(), 75.0);
        let q25 = percentile(&mut v, 25.0);
        med[k] = if m.is_finite() { m } else { 0.0 };
        let i = q75 - q25;
        iqr[k] = if i.is_finite() && i > 0.0 { i } else { 1.0 };
    }
    // each model feature is either a pixel feature (index into names) or a composition feature
    let kinds: Vec<Result<usize, String>> = model.features.iter()
        .map(|f| names.iter().position(|n| n == f).ok_or_else(|| f.clone())).collect();
    feats.iter().zip(comps).map(|(f, c)| {
        let mut z = model.intercept;
        for (coef, kind) in model.coef.iter().zip(&kinds) {
            let v = match kind {
                Ok(k) => { let s = (f[*k] - med[*k]) / iqr[*k]; if s.is_finite() { s } else { 0.0 } }
                Err(name) => c.feature(name).unwrap_or_else(|| panic!("unknown unified model feature {name}")),
            };
            z += coef * v;
        }
        1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
    }).collect()
}

/// Standardize (median/IQR of the reference rows), score with the model, return posteriors.
pub fn score(model: &Model, feats: &[[f64; NF]], reference: &[bool]) -> Vec<f64> {
    let names = FEATURE_NAMES;
    let mut med = [0f64; NF];
    let mut iqr = [1f64; NF];
    for k in 0..NF {
        let mut v: Vec<f64> = feats.iter().zip(reference).filter(|(_, &r)| r).map(|(f, _)| f[k]).collect();
        let m = percentile(&mut v.clone(), 50.0);
        let q75 = percentile(&mut v.clone(), 75.0);
        let q25 = percentile(&mut v, 25.0);
        med[k] = if m.is_finite() { m } else { 0.0 };
        let i = q75 - q25;
        iqr[k] = if i.is_finite() && i > 0.0 { i } else { 1.0 };
    }
    let idx: Vec<usize> = model.features.iter().map(|f| names.iter().position(|n| n == f).expect("unknown model feature")).collect();
    feats.iter().map(|f| {
        let mut z = model.intercept;
        for (c, &k) in model.coef.iter().zip(&idx) {
            let s = (f[k] - med[k]) / iqr[k];
            z += c * if s.is_finite() { s } else { 0.0 };
        }
        1.0 / (1.0 + (-z.clamp(-30.0, 30.0)).exp())
    }).collect()
}


#[cfg(test)]
mod model_threshold_tests {
    use super::*;
    use std::io::Write;

    fn write(body: &str) -> String {
        let p = std::env::temp_dir().join(format!("sonar_model_{}.txt", body.len()));
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        p.to_string_lossy().into_owned()
    }

    /// The 50 %-rule cut is a property of the resolution the score was calibrated at
    /// (0.53 at 10 kb, 0.50 at 5 kb); picking the wrong one silently changes every list.
    #[test]
    fn per_resolution_threshold_is_selected_by_res() {
        let p = write("threshold=0.53\nthreshold_res10000=0.53\nthreshold_res5000=0.50\nintercept=0.0\nn_ext=1.0\n");
        let m = Model::read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(m.threshold_for(10000), Some(0.53));
        assert_eq!(m.threshold_for(5000), Some(0.50));
        assert_eq!(m.features, vec!["n_ext".to_string()], "threshold_res lines must not become features");
    }

    /// An older model file with only `threshold=` must keep working at every resolution.
    #[test]
    fn falls_back_to_the_plain_threshold() {
        let p = write("threshold=0.45\nintercept=0.0\nn_ext=1.0\n");
        let m = Model::read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(m.threshold_for(5000), Some(0.45));
        assert_eq!(m.threshold_for(25000), Some(0.45));
    }

    /// A resolution the model does not name falls back rather than failing.
    #[test]
    fn unknown_resolution_falls_back_not_panics() {
        let p = write("threshold=0.53\nthreshold_res5000=0.50\nintercept=0.0\nn_ext=1.0\n");
        let m = Model::read(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(m.threshold_for(25000), Some(0.53));
    }
}


#[cfg(test)]
mod recenter_tests {
    use super::*;

    /// A flat band with one hot pixel, built directly (RowBand::build needs a .hic).
    fn band_with_peak(n: usize, px: usize, py: usize, peak: f64) -> RowBand {
        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 2)..n.min(i + BAND) {
                let v = if (i, j) == (px, py) { peak } else { 1.0 };
                rows[i].push((j as u32, v as f32));
            }
        }
        RowBand { n, rows, expected: vec![1.0; BAND + 1] }
    }

    /// The whole point of §55: a single-caller call placed 2 bins off its own peak is moved
    /// onto it. Vote members never reach this function.
    #[test]
    fn moves_a_call_onto_its_enrichment_peak() {
        let n = 40;
        let rb = band_with_peak(n, 10, 22, 200.0);
        let l = vec![0.0f64; n];               // flat noise -> reweighting is a no-op
        assert_eq!(recenter_singleton(&rb, 10, 22, &l), (10, 22), "already centred: no move");
        assert_eq!(recenter_singleton(&rb, 11, 23, &l), (10, 22), "off by (1,1): moved onto the peak");
        assert_eq!(recenter_singleton(&rb, 12, 24, &l), (10, 22), "off by (2,2): moved onto the peak");
    }

    /// Nothing outside the search radius is reachable, so a distant peak cannot capture a call.
    #[test]
    fn never_moves_further_than_the_search_radius() {
        let n = 40;
        let rb = band_with_peak(n, 10, 22, 200.0);
        let l = vec![0.0f64; n];
        let (x, y) = recenter_singleton(&rb, 16, 28, &l);
        assert!((x as isize - 16).abs() <= RECENTER_R && (y as isize - 28).abs() <= RECENTER_R,
                "moved outside the radius: {x},{y}");
    }

    fn call(i: usize, j: usize) -> Call {
        Call { chrom: "1".into(), i, j, src: 0, p_donut: f64::NAN, enr_min: f32::NAN,
               apscore: f32::NAN, regional: f32::NAN, lambda: f32::NAN }
    }

    /// A singleton whose enrichment peak IS an existing call must not be moved
    /// onto it: that wrote the same loop twice (measured on GM12878 chr21+22:
    /// 2 exact duplicates and a loop 1 bin off the diagonal in 345 calls).
    #[test]
    fn a_singleton_is_not_moved_onto_another_call() {
        let n = 60;
        let rb = band_with_peak(n, 10, 22, 200.0);
        let l = vec![0.0f64; n];
        let mut callers: HashMap<String, Vec<Call>> = HashMap::new();
        callers.insert("hiccups".into(), vec![call(10, 22)]);
        callers.insert("sip".into(), vec![call(10, 22), call(13, 25)]);
        // on its own the singleton at (13,25) is drawn to the peak's neighbourhood
        let free = recenter_singleton(&rb, 13, 25, &l);
        assert!(free != (13, 25) && (free.0 as isize - 10).abs() <= 2, "test premise: it wants to move, got {free:?}");
        let r = chrom_pass(&rb, &callers, Some(&l), true, 6);
        assert_eq!(r.n_recenter_blocked, 1);
        assert_eq!(r.n_recentered, 0);
        let pos: Vec<(usize, usize)> = r.all_feats.iter().map(|x| (x.4.i, x.4.j)).collect();
        assert!(pos.contains(&(10, 22)) && pos.contains(&(13, 25)), "{pos:?}");
    }

    /// Nor may a move take a call closer to the diagonal than the callers may look.
    #[test]
    fn a_move_inside_the_diagonal_exclusion_is_refused() {
        let n = 60;
        let rb = band_with_peak(n, 20, 32, 200.0);
        let l = vec![0.0f64; n];
        let mut callers: HashMap<String, Vec<Call>> = HashMap::new();
        callers.insert("sip".into(), vec![call(19, 34)]);   // 15 apart, allowed at a floor of 14
        let m = recenter_singleton(&rb, 19, 34, &l);
        assert!(m != (19, 34) && m.1 - m.0 < 14, "test premise: the peak is inside the floor, got {m:?}");
        let r = chrom_pass(&rb, &callers, Some(&l), true, 14);
        assert_eq!((r.n_recentered, r.n_recenter_blocked), (0, 1));
        assert_eq!((r.all_feats[0].4.i, r.all_feats[0].4.j), (19, 34));
        // with a floor the move respects, it goes through
        let r = chrom_pass(&rb, &callers, Some(&l), true, 6);
        assert_eq!((r.n_recentered, r.n_recenter_blocked), (1, 0));
    }

    /// A flat band has no peak to find; the call must stay where the caller put it.
    #[test]
    fn flat_band_leaves_the_call_alone() {
        let n = 40;
        let rb = band_with_peak(n, 0, 0, 1.0);   // no peak at all
        let l = vec![0.0f64; n];
        let (x, y) = recenter_singleton(&rb, 15, 27, &l);
        assert!((x as isize - 15).abs() <= RECENTER_R && (y as isize - 27).abs() <= RECENTER_R);
    }
}


#[cfg(test)]
mod quadrant_tests {
    /// `ll` must be the quadrant nearest the diagonal (larger first anchor, smaller second),
    /// the one carrying domain/stripe signal — the same quadrant donut.rs::nb kind 1 uses.
    /// It was the opposite quadrant until 2026-09-16.
    fn classify(dx: isize, dy: isize) -> &'static str {
        if dx.abs() <= 1 { "v" } else if dy.abs() <= 1 { "h" }
        else if dx > 0 && dy < 0 { "ll" } else { "donut" }
    }

    #[test]
    fn ll_is_the_quadrant_nearest_the_diagonal() {
        assert_eq!(classify(4, -4), "ll", "toward the diagonal: larger x, smaller y");
        assert_eq!(classify(-4, 4), "donut", "away from the diagonal is NOT ll");
        assert_eq!(classify(-4, -4), "donut");
        assert_eq!(classify(4, 4), "donut");
    }

    #[test]
    fn bands_take_precedence_and_partition_the_background() {
        assert_eq!(classify(0, 5), "v");
        assert_eq!(classify(1, -5), "v", "|dx| <= 1 is the vertical band even toward the diagonal");
        assert_eq!(classify(5, 0), "h");
        let mut n = [0usize; 4];
        for dx in -7isize..=7 {
            for dy in -7isize..=7 {
                if dx.abs().max(dy.abs()) < 2 { continue; }
                n[["donut", "ll", "h", "v"].iter().position(|&k| k == classify(dx, dy)).unwrap()] += 1;
            }
        }
        assert_eq!(n.iter().sum::<usize>(), 15 * 15 - 9, "every non-excluded pixel classified once");
        assert!(n.iter().all(|&c| c > 0));
    }
}
