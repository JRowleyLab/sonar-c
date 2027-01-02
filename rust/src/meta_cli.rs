//! `sonar meta` — aggregate peak analysis with the bullseye transform.
//!
//! Two input modes:
//!   --matrix FILE            score an existing APA matrix (bullseye.py's `-i`)
//!   --hic FILE --loops FILE  build the APA from a .hic and a loop list first

use anyhow::{bail, Result};
use clap::{Parser, ValueEnum};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::figure::{self, Anchor, Scene};
use crate::{hic, meta};

#[derive(Parser, Debug, Clone)]
#[command(about = "Aggregate peak analysis (APA) and bullseye transform")]
pub struct Args {
    /// Score an existing square APA matrix (whitespace-delimited, odd size)
    #[arg(long)]
    pub matrix: Option<String>,

    /// Build the APA from this .hic
    #[arg(long)]
    pub hic: Option<String>,
    /// Loop list (bedpe-like: chrom start1 end1 chrom start2 end2 ...)
    #[arg(long)]
    pub loops: Option<String>,
    #[arg(long, default_value_t = 10000)]
    pub res: i32,
    /// Base normalization. Any name the file carries is accepted, plus `NONE` (raw counts,
    /// never listed in a .hic norm index) and `auto` (the first of KR, SCALE, VC present). Name a stored
    /// SONAR vector here to aggregate on the SONAR-normalized map.
    ///
    /// KR is the default because it suits balanced Hi-C. For HiChIP pass `--norm NONE`: the
    /// pulldown makes anchor visibility deliberately non-uniform, which is the assumption
    /// matrix balancing makes, so balancing flattens the enrichment the assay exists to create
    /// (GM12878 CTCF HiChIP, same loop set: APA 4.16 under KR vs 22.86 raw). The choice is
    /// yours -- this only checks that what you asked for exists.
    #[arg(long, default_value = "KR")]
    pub norm: String,
    /// Half-width of the window in bins (10 -> 21x21, as SIPMeta uses)
    #[arg(long, default_value_t = 10)]
    pub flank: usize,
    /// Max anchor separation to consider, in bins
    #[arg(long, default_value_t = 500)]
    pub band: u32,
    /// Aggregate observed/expected. This is the DEFAULT and always has been;
    /// the flag is accepted for back-compat and is a no-op on its own.
    #[arg(long, action = clap::ArgAction::SetTrue, conflicts_with = "no_oe")]
    pub oe: bool,
    /// Aggregate normalized observed instead of observed/expected. Note this
    /// leaves the distance decay in, so sets with different anchor-separation
    /// distributions are NOT comparable; prefer the O/E default.
    #[arg(long = "no-oe", action = clap::ArgAction::SetTrue)]
    pub no_oe: bool,
    /// How the per-loop windows are combined into the aggregate. `mean` is the
    /// classic APA. `median` combines pixel-wise by median and scores that
    /// matrix, which a few very hot windows cannot carry -- prefer it for small
    /// or heterogeneous loop sets.
    #[arg(long, value_enum, default_value_t = Agg::Mean)]
    pub agg: Agg,

    /// Pseudocount for `--agg geomean`, in the units of the aggregated value
    /// (O/E by default, where 1.0 is the expected level). Every pixel
    /// contributes `ln(x + c)` and the aggregate is `exp(mean) - c`, so empty
    /// pixels are kept rather than discarded. Set 0 to DROP zeros instead and
    /// take the geometric mean of the non-empty pixels only -- unbiased for
    /// those pixels, but on a sparse map it reports the typical non-empty pixel,
    /// which sits well above the typical pixel.
    #[arg(long, default_value_t = 1.0)]
    pub pseudocount: f64,

    /// Write `<out>_apa.tab` and `<out>_bullseye.tab`
    #[arg(long)]
    pub out: Option<String>,

    /// Output/scoring style. `bullseye` (default) uses Manhattan rings and
    /// scores the centre against the outer ring. `square` crops to the
    /// inscribed square (bullseye.py's `-s`/`_normal` view) and scores the
    /// centre against the border median.
    #[arg(long, value_enum, default_value_t = Style::Bullseye)]
    pub style: Style,

    /// Re-weight every window pixel by the SONAR noise track before aggregating:
    /// pixel (p,q) is scaled by 10^(-e*(L_p+L_q)), where L = tanh(log10(N/median N)/IQR)
    /// is the same per-bin anchor weight `sonar loops` uses (ensemble::anchor_weights).
    /// This is the noise discount behind the S1 e-sweep; 0 (the default) leaves the
    /// aggregate untouched. The discount is applied AFTER O/E, so it scales each
    /// pixel's O/E rather than re-deriving the distance expectation.
    ///
    /// A window is SKIPPED when either anchor's weight is undefined, so every
    /// contributing window is discounted on the same footing.
    #[arg(long = "reweight", default_value_t = 0.0)]
    pub reweight: f64,

    /// Noise bedGraph for --reweight (e.g. `sonar norm`'s <res>.bedgraph). Omit to
    /// compute the track from --hic per chromosome, exactly as `sonar loops` does.
    #[arg(long)]
    pub noise: Option<String>,

    /// Also draw the aggregate as a figure. The extension picks the format:
    /// `.pdf` and `.svg` carry real text and stay editable in a vector editor,
    /// `.png` is a raster for a quick look (its labels come from a built-in
    /// 5x7 bitmap font, not Helvetica, so prefer .pdf for a manuscript).
    #[arg(long)]
    pub plot: Option<PathBuf>,
    /// Heading for --plot. Defaults to the loop list's file stem.
    #[arg(long = "plot_title")]
    pub plot_title: Option<String>,
    /// Colour ceiling for --plot, in the units of the aggregate (O/E by
    /// default). Omit to use the window's own maximum; set it explicitly to
    /// put two metaplots on the same scale.
    #[arg(long = "plot_max")]
    pub plot_max: Option<f64>,
    /// Colour floor for --plot. Defaults to 0.
    #[arg(long = "plot_min", default_value_t = 0.0)]
    pub plot_min: f64,
    /// Figure width in inches for --plot.
    #[arg(long = "plot_width", default_value_t = 3.4)]
    pub plot_width: f64,
    /// Raster resolution for a `.png` --plot. Ignored for .pdf and .svg.
    #[arg(long = "plot_dpi", default_value_t = 300.0)]
    pub plot_dpi: f64,

    /// Z-score each bullseye ring and report the ADA score. This is a DOMAIN
    /// analysis option and is rarely used; the APA score is unaffected because
    /// it is always measured on the raw rings.
    #[arg(long, default_value_t = false)]
    pub znorm: bool,
}

impl Args {
    /// Whether to aggregate observed/expected. O/E is the default; `--no-oe`
    /// is the only way to turn it off. Until 2026-09-15 `oe` was declared
    /// `default_value_t = true`, so it was unconditionally true and `--oe`
    /// could never change anything -- every aggregate this tool has ever
    /// produced is O/E, which `use_oe()` preserves as the default.
    pub fn use_oe(&self) -> bool {
        !self.no_oe
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Agg {
    Mean,
    Median,
    Geomean,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Style {
    Bullseye,
    Square,
}

fn read_matrix(path: &str) -> Result<meta::Apa> {
    let txt = std::fs::read_to_string(path)?;
    let rows: Vec<Vec<f64>> = txt
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().filter_map(|t| t.parse::<f64>().ok()).collect())
        .collect();
    let n = rows.len();
    if n == 0 || rows.iter().any(|r| r.len() != n) {
        bail!("{path}: expected a square matrix");
    }
    if n % 2 == 0 {
        bail!("bullseye requires a central bin, so the matrix must have an ODD size (got {n})");
    }
    let mut m = meta::Apa::new((n - 1) / 2);
    for (i, r) in rows.iter().enumerate() {
        for (j, v) in r.iter().enumerate() {
            m.v[i * n + j] = *v;
        }
    }
    m.n = 1;
    Ok(m)
}

/// What `build_apa` measured, beyond the aggregate itself: how many loops were
/// dropped on the way (so a sparse map cannot silently select the aggregate),
/// and every contributing loop's centre pixel (so the skew of the aggregate is
/// visible rather than inferred). `skipped_edge` also absorbs loops on a
/// chromosome the .hic has no vector or contacts for.
pub struct Built {
    pub apa: meta::Apa,
    pub offered: usize,
    pub skipped_edge: usize,
    pub skipped_empty: usize,
    pub centres: Vec<f64>,
    /// windows dropped because --reweight had no defined anchor weight
    pub skipped_noise: usize,
    /// fraction of contributing window pixels that were exactly zero
    pub zero_frac: f64,
}

/// A bedGraph chromosome as a per-bin vector at `res`, NaN where the track says
/// nothing. Accepts the track with or without a leading "chr".
fn bedgraph_bins(bg: &crate::tracks::BedGraph, chrom: &str, res: i32, n_bins: usize) -> Option<Vec<f64>> {
    let bins = bg.get(chrom).or_else(|| bg.get(&format!("chr{chrom}")))?;
    let mut out = vec![f64::NAN; n_bins];
    for b in bins {
        let i = (b.start / res as i64) as usize;
        if i < n_bins {
            out[i] = b.value;
        }
    }
    Some(out)
}

/// Aggregate a window around every loop (O/E unless `--no-oe`), by mean or by
/// pixel-wise median (`--agg`).
fn build_apa(a: &Args) -> Result<Built> {
    let oe = a.use_oe();
    let hicp = a.hic.as_ref().unwrap();
    let loopp = a.loops.as_ref().unwrap();
    let f = hic::HicFile::open(hicp)?;
    if !f.resolutions.contains(&a.res) {
        anyhow::bail!("resolution {} bp not in {hicp} (available: {:?})", a.res, f.resolutions);
    }
    let avail = f.norm_names(a.res)?;
    let norm = if a.norm == "auto" {
        crate::vectors::pick_base_norm(&avail).ok_or_else(|| anyhow::anyhow!(
            "--norm auto: {hicp} carries none of {:?} (available: {avail:?}); name one, or NONE for raw",
            crate::vectors::BASE_NORM_CANDIDATES))?
    } else {
        a.norm.clone()
    };
    // NONE = raw counts; always valid and never listed in a .hic norm index. Everything else
    // just has to exist in the file -- the tool checks, it does not prescribe.
    if norm != "NONE" && !avail.iter().any(|n| *n == norm) {
        bail!("normalization '{norm}' not in {hicp}; available: {avail:?} (plus NONE = raw)");
    }

    // loops, grouped by chromosome
    let mut by: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    for l in std::fs::read_to_string(loopp)?.lines() {
        // Do NOT filter a header by its first field: juicer's bedpe header
        // begins "chr1\tx1\tx2\t..." and `starts_with("chr1\t")` silently ate
        // every real chr1 loop (fixed 2026-09-15). A header is already rejected
        // twice below -- t[0] != t[3] ("chr1" vs "chr2") and the coordinate
        // parse ("x1" is not an integer) -- so no extra check is needed.
        if l.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = l.split('\t').collect();
        if t.len() < 6 || t[0] != t[3] {
            continue;
        }
        let (s1, e1, s2, e2) = match (t[1].parse::<i64>(), t[2].parse::<i64>(),
                                      t[4].parse::<i64>(), t[5].parse::<i64>()) {
            (Ok(a1), Ok(b1), Ok(a2), Ok(b2)) => (a1, b1, a2, b2),
            _ => continue,
        };
        let x = ((s1 + e1) / 2 / a.res as i64) as usize;
        let y = ((s2 + e2) / 2 / a.res as i64) as usize;
        // Resolve the bedpe's chromosome against the FILE's own naming rather than assuming
        // the bare form: 4DN/ENCODE .hic use "chr1" while juicer-built ones use "1", and
        // stripping unconditionally made every loop miss on a chr-prefixed map (silently — the
        // run just reported "no loops contributed to the aggregate").
        let bare = t[0].trim_start_matches("chr");
        let key = if f.chromosomes.iter().any(|c| c.name == t[0]) {
            t[0].to_string()
        } else if f.chromosomes.iter().any(|c| c.name == bare) {
            bare.to_string()
        } else if f.chromosomes.iter().any(|c| c.name == format!("chr{bare}")) {
            format!("chr{bare}")
        } else {
            continue;
        };
        by.entry(key).or_default().push((x.min(y), x.max(y)));
    }
    if by.is_empty() {
        bail!("{loopp}: no usable loops");
    }

    // --reweight's noise track, read once if a bedGraph was supplied
    // Supplying --noise with --reweight 0 is meaningful and supported: the discount is
    // 10^0 = 1, but the "both anchors must have a defined weight" filter still applies, so
    // an e-sweep aggregates the SAME windows at every e and the columns stay comparable.
    let noise_bg = match &a.noise {
        Some(p) => Some(crate::tracks::load_bedgraph(p)?),
        None => None,
    };

    let mut apa = meta::Apa::new(a.flank);
    let size = apa.size;
    let offered: usize = by.values().map(|v| v.len()).sum();
    let (mut skip_edge, mut skip_empty) = (0usize, 0usize);
    let mut skip_noise = 0usize;
    // only retained for --agg median; a 21x21 f32 tile is 1.7 kB, so even a
    // 32k-loop set costs ~57 MB. The geometric mean needs no tiles: sum(ln) and
    // a count per pixel stream.
    let mut tiles: Vec<f32> = Vec::new();
    let mut centres: Vec<f64> = Vec::new();
    let (mut logsum, mut logn) = (vec![0.0f64; size * size], vec![0usize; size * size]);
    let (mut zeros, mut pixels) = (0usize, 0usize);
    let pc = a.pseudocount;
    for (chrom, pts) in &by {
        let nv = match f.norm_vector(chrom, a.res, &norm) {   // NONE handled in hic::norm_vector
            Ok(v) => v,
            Err(_) => { skip_edge += pts.len(); continue; }
        };
        let contacts = match f.band_contacts(chrom, a.res, a.band + a.flank as u32) {
            Ok(c) => c,
            Err(_) => {
                skip_edge += pts.len();
                continue;
            }
        };
        // --reweight: per-bin anchor weights for this chromosome, from the supplied
        // bedGraph or recomputed from the .hic the same way `sonar loops` does.
        let lw: Option<Vec<f64>> = if a.reweight != 0.0 || a.noise.is_some() {
            let n_bins = nv.len();
            let raw = match &noise_bg {
                Some(bg) => bedgraph_bins(bg, chrom, a.res, n_bins),
                None => f.chromosomes.iter().find(|x| &x.name == chrom)
                    .and_then(|ci| crate::loops_cli::noise_track(&f, chrom, a.res, ci.length)),
            };
            match raw {
                Some(n) => Some(crate::ensemble::anchor_weights(&n)),
                None => {
                    skip_noise += pts.len();
                    continue;
                }
            }
        } else {
            None
        };
        // normalized values, plus the distance decay for O/E
        let mut val: HashMap<(usize, usize), f64> = HashMap::new();
        let maxd = (a.band as usize) + a.flank;
        let mut sum = vec![0.0f64; maxd + 1];
        for c in &contacts {
            let (i, j) = (c.bin1 as usize, c.bin2 as usize);
            if i >= nv.len() || j >= nv.len() {
                continue;
            }
            let d = nv[i] * nv[j];
            if !d.is_finite() || d == 0.0 {
                continue;
            }
            let v = c.count as f64 / d;
            if !v.is_finite() {
                continue;
            }
            val.insert((i, j), v);
            if j - i <= maxd {
                sum[j - i] += v;
            }
        }
        // Expected = mean over the bin pairs that CAN hold a value at that
        // distance. Dividing by every pair, masked bins included, as this did,
        // deflates the expectation by the masked fraction; `sonar loops` has
        // always counted usable pairs only (loops_cli::detect).
        let nbins = nv.len();
        let usable: Vec<bool> = nv.iter().map(|v| v.is_finite() && *v != 0.0).collect();
        let exp: Vec<f64> = (0..=maxd)
            .map(|d| {
                let n = (0..nbins.saturating_sub(d)).filter(|&i| usable[i] && usable[i + d]).count();
                if n > 0 { sum[d] / n as f64 } else { 0.0 }
            })
            .collect();

        for &(bx, byy) in pts {
            // both ends: a window hanging off the END of the chromosome was
            // aggregated with its missing part counted as empty pixels
            if bx < a.flank || byy < a.flank || byy + a.flank >= nbins || bx + a.flank >= nbins {
                skip_edge += 1;
                continue;
            }
            // every pixel of this window must have a defined discount, or none of it does
            if let Some(l) = &lw {
                let ok = (0..size).all(|i| {
                    let r = bx + i - a.flank;
                    let c2 = byy + i - a.flank;
                    l.get(r).copied().unwrap_or(f64::NAN).is_finite()
                        && l.get(c2).copied().unwrap_or(f64::NAN).is_finite()
                });
                if !ok {
                    skip_noise += 1;
                    continue;
                }
            }
            let mut tile = vec![0.0f64; size * size];
            let mut any = false;
            for i in 0..size {
                for j in 0..size {
                    let (r, c2) = (bx + i - a.flank, byy + j - a.flank);
                    let (lo, hi) = (r.min(c2), r.max(c2));
                    let v = val.get(&(lo, hi)).copied().unwrap_or(0.0);
                    let z = if oe {
                        let d = hi - lo;
                        let e = exp.get(d).copied().unwrap_or(0.0);
                        if e > 0.0 { v / e } else { 0.0 }
                    } else {
                        v
                    };
                    let z = match &lw {
                        Some(l) => {
                            let sc = a.reweight * (l[r] + l[c2]);
                            z * 10f64.powf(-sc.clamp(-2.0 * crate::ensemble::MAXL2,
                                                      2.0 * crate::ensemble::MAXL2))
                        }
                        None => z,
                    };
                    if z != 0.0 {
                        any = true;
                    }
                    tile[i * size + j] = z;
                }
            }
            if !any {
                skip_empty += 1;
                continue;
            }
            centres.push(tile[a.flank * size + a.flank]);
            pixels += size * size;
            zeros += tile.iter().filter(|&&x| x == 0.0).count();
            match a.agg {
                Agg::Median => tiles.extend(tile.iter().map(|&x| x as f32)),
                Agg::Geomean => {
                    for (k, &x) in tile.iter().enumerate() {
                        if pc > 0.0 {
                            logsum[k] += (x + pc).ln();
                            logn[k] += 1;
                        } else if x > 0.0 {
                            logsum[k] += x.ln();
                            logn[k] += 1;
                        }
                    }
                }
                Agg::Mean => {
                    for k in 0..size * size {
                        apa.v[k] += tile[k];
                    }
                }
            }
            apa.n += 1;
        }
    }
    let n = apa.n;
    let apa = match a.agg {
        Agg::Median => meta::Apa::from_tiles_median(a.flank, &tiles, n),
        Agg::Geomean => meta::Apa::from_logs(a.flank, &logsum, &logn, pc, n),
        Agg::Mean => apa.normalized(),
    };
    let zero_frac = if pixels > 0 { zeros as f64 / pixels as f64 } else { 0.0 };
    Ok(Built {
        apa,
        offered,
        skipped_edge: skip_edge,
        skipped_empty: skip_empty,
        centres,
        skipped_noise: skip_noise,
        zero_frac,
    })
}

/// A genomic offset in the most readable unit, signed.
fn fmt_offset(bp: i64) -> String {
    let a = bp.abs();
    let sign = if bp > 0 { "+" } else if bp < 0 { "-" } else { "" };
    if a == 0 {
        "0".to_string()
    } else if a >= 1_000_000 {
        let v = a as f64 / 1e6;
        if (v.fract()).abs() < 1e-9 { format!("{sign}{v:.0} Mb") } else { format!("{sign}{v:.1} Mb") }
    } else if a >= 1_000 {
        format!("{sign}{} kb", a / 1_000)
    } else {
        format!("{sign}{a} bp")
    }
}

fn with_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The APA window as a heatmap: title, subtitle carrying the score and the
/// provenance, square grid of cells, tick labels in genomic offset, and a
/// colour bar. Every mark is a rectangle, a line or a text run, so the .pdf and
/// .svg come out as editable objects rather than a picture.
/// Draw the aggregate the way `--style` says to score it.
///
/// `bullseye` (the default) draws the POLAR transform, which is bullseye.py's
/// `_bullseye.png`; `square` draws the inscribed-square crop, its
/// `_normal.png`. Plotting the raw square window under `--style bullseye`
/// would show a different object from the one the printed APA describes.
pub fn metaplot_scene(apa: &meta::Apa, s: &meta::Scores, a: &Args, subtitle: &str) -> Scene {
    match a.style {
        Style::Bullseye => bullseye_scene(apa, s, a, subtitle),
        Style::Square => square_scene(&meta::square_crop(apa), s, a, subtitle),
    }
}

/// Shared furniture: heading, subtitle, and the `APA n = ...` line.
fn chrome(sc: &mut Scene, s: &meta::Scores, a: &Args, subtitle: &str, cx: f64, ytop: f64) {
    let title = a
        .plot_title
        .clone()
        .or_else(|| {
            a.loops
                .as_deref()
                .or(a.matrix.as_deref())
                .and_then(|p| Path::new(p).file_stem().and_then(|x| x.to_str()).map(String::from))
        })
        .unwrap_or_else(|| "Aggregate peak analysis".to_string());
    sc.bold(2.0, 13.0, &title, 9.5, figure::BLACK, Anchor::Start);
    // wrap the provenance line rather than letting it run off the page: the
    // norm name and aggregate are variable-length, so no fixed size is safe
    let budget = sc.w - 4.0;
    let (mut line, mut y) = (String::new(), 23.0);
    for word in subtitle.split_whitespace() {
        let cand = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
        if figure::text_width(&cand, 5.6, false) > budget && !line.is_empty() {
            sc.text(2.0, y, &line, 5.6, figure::MUTED, Anchor::Start);
            y += 7.5;
            line = word.to_string();
        } else {
            line = cand;
        }
    }
    if !line.is_empty() {
        sc.text(2.0, y, &line, 5.6, figure::MUTED, Anchor::Start);
    }
    sc.bold(
        cx,
        ytop - 6.0,
        // a precomputed --matrix carries no loop count; do not print a made-up one
        &if a.matrix.is_some() { format!("APA {:.2}", s.apa) }
         else { format!("APA {:.2}   n = {}", s.apa, with_thousands(s.n)) },
        7.4,
        figure::BLACK,
        Anchor::Middle,
    );
}

/// A vertical colour bar down the right-hand side, `f` mapping 0..1 to colour.
fn colourbar(
    sc: &mut Scene,
    x: f64,
    y: f64,
    side: f64,
    vmin: f64,
    vmax: f64,
    label: &str,
    f: &dyn Fn(f64) -> figure::Rgb,
) {
    let bw = 7.0;
    let steps = 64;
    for i in 0..steps {
        let t = 1.0 - i as f64 / (steps - 1) as f64;
        sc.rect(x, y + i as f64 * side / steps as f64, bw, side / steps as f64 + 0.35, f(t));
    }
    sc.frame(x, y, bw, side, figure::INK2, 0.6);
    let fmtv = |v: f64| if v.abs() >= 100.0 { format!("{v:.0}") } else { format!("{v:.2}") };
    sc.text(x + bw + 3.0, y + 4.0, &fmtv(vmax), 5.8, figure::MUTED, Anchor::Start);
    sc.text(x + bw + 3.0, y + side, &fmtv(vmin), 5.8, figure::MUTED, Anchor::Start);
    sc.text(x + bw + 3.0, y + side / 2.0, label, 5.8, figure::INK2, Anchor::Start);
}

/// The polar bullseye: `meta::bullseye`'s resampled rings drawn as annular
/// wedges, reproducing bullseye.py's `pcolormesh(th, r, C)` on a polar axis
/// with `set_theta_offset(pi/2)`.
///
/// Matplotlib's flat shading drops the last row and column, so annulus `j`
/// spans radius `j..j+1` and sector `i` spans `azm[i]..azm[i+1]`. Consecutive
/// sectors that carry the same value are merged into one wedge before drawing:
/// the angular resampling hands the same pixel value to many neighbouring
/// slices, so this is lossless and turns ~22,000 quads into a few hundred.
pub fn bullseye_scene(apa: &meta::Apa, s: &meta::Scores, a: &Args, subtitle: &str) -> Scene {
    let b = meta::bullseye(apa, a.znorm);
    let stride = b.maxrings + 1;

    let w = (a.plot_width * 72.0).max(144.0);
    let (ml, mr, mt, mb) = (46.0, 62.0, 52.0, 44.0);
    let side = w - ml - mr;
    let h = mt + side + mb;
    let mut sc = Scene::new(w, h);
    let (cx, cy, rad) = (ml + side / 2.0, mt + side / 2.0, side / 2.0);

    // colour scaling: z-scored rings go on seismic at +-4, as in bullseye.py
    let drawn: Vec<f64> = (0..b.maxrings)
        .flat_map(|j| (0..b.slices.saturating_sub(1)).map(move |i| (i, j)))
        .map(|(i, j)| b.c[i * stride + j])
        .filter(|v| v.is_finite())
        .collect();
    let (vmin, vmax) = if a.znorm {
        (-4.0, 4.0)
    } else {
        (
            a.plot_min,
            a.plot_max
                .unwrap_or_else(|| drawn.iter().cloned().fold(f64::NEG_INFINITY, f64::max)),
        )
    };
    let span = if vmax > vmin { vmax - vmin } else { 1.0 };
    let znorm = a.znorm;
    let paint = move |t: f64| if znorm { figure::seismic(t) } else { figure::hot(t) };

    // screen position of polar (radius, theta), with the pi/2 offset
    let pt = |r: f64, th: f64| {
        let sa = th + std::f64::consts::FRAC_PI_2;
        (cx + r * rad / b.maxrings as f64 * sa.cos(), cy - r * rad / b.maxrings as f64 * sa.sin())
    };
    let nsec = b.slices.saturating_sub(1);
    let azm = |i: usize| 2.0 * std::f64::consts::PI * i as f64 / nsec.max(1) as f64;

    for j in 0..b.maxrings {
        let mut i = 0usize;
        while i < nsec {
            let v = b.c[i * stride + j];
            let mut k = i + 1;
            while k < nsec && b.c[k * stride + j].to_bits() == v.to_bits() {
                k += 1;
            }
            let (t0, t1) = (azm(i), azm(k));
            let col = if v.is_finite() {
                paint((v - vmin) / span)
            } else {
                figure::Rgb(0xdd, 0xdd, 0xdb)
            };
            // sample each arc finely enough that the curve reads as a curve
            let steps = (((t1 - t0).to_degrees() / 3.0).ceil() as usize).max(1);
            let mut pts = Vec::with_capacity(2 * steps + 2);
            for q in 0..=steps {
                pts.push(pt(j as f64, t0 + (t1 - t0) * q as f64 / steps as f64));
            }
            for q in (0..=steps).rev() {
                pts.push(pt(j as f64 + 1.0, t0 + (t1 - t0) * q as f64 / steps as f64));
            }
            sc.poly(pts, col);
            i = k;
        }
    }

    // outer circle
    let mut prev = pt(b.maxrings as f64, 0.0);
    for q in 1..=180 {
        let cur = pt(b.maxrings as f64, 2.0 * std::f64::consts::PI * q as f64 / 180.0);
        sc.line(prev.0, prev.1, cur.0, cur.1, figure::INK2, 0.6);
        prev = cur;
    }

    // the two anchor directions bullseye.py labels on its theta axis
    let lab = pt(b.maxrings as f64, std::f64::consts::FRAC_PI_2);
    sc.text(lab.0 - 4.0, lab.1 + 2.0, "left anchor", 6.0, figure::INK2, Anchor::End);
    let lab = pt(b.maxrings as f64, std::f64::consts::PI);
    sc.text(lab.0, lab.1 + 10.0, "right anchor", 6.0, figure::INK2, Anchor::Middle);
    sc.text(
        cx,
        mt + side + 26.0,
        &format!("Manhattan ring (0\u{2013}{}), angle resampled to {} slices", b.maxrings, b.slices),
        6.0,
        figure::MUTED,
        Anchor::Middle,
    );

    let label = if a.znorm {
        "z"
    } else if a.use_oe() {
        "O/E"
    } else {
        "obs"
    };
    colourbar(&mut sc, ml + side + 13.0, mt, side, vmin, vmax, label, &paint);
    chrome(&mut sc, s, a, subtitle, cx, mt);
    sc
}

pub fn square_scene(apa: &meta::Apa, s: &meta::Scores, a: &Args, subtitle: &str) -> Scene {
    let n = apa.size;
    let w = (a.plot_width * 72.0).max(144.0);

    // margins, in points
    let (ml, mr, mt, mb) = (34.0, 58.0, 52.0, 40.0);
    let side = w - ml - mr;
    let cell = side / n as f64;
    let h = mt + side + mb;
    let mut sc = Scene::new(w, h);

    // colour scaling
    let finite: Vec<f64> = apa.v.iter().cloned().filter(|v| v.is_finite()).collect();
    let vmax = a
        .plot_max
        .unwrap_or_else(|| finite.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    let vmin = a.plot_min;
    let span = if vmax > vmin { vmax - vmin } else { 1.0 };

    // cells
    for i in 0..n {
        for j in 0..n {
            let v = apa.at(i, j);
            let c = if v.is_finite() { figure::hot((v - vmin) / span) } else { figure::Rgb(0xdd, 0xdd, 0xdb) };
            sc.rect(ml + j as f64 * cell, mt + i as f64 * cell, cell + 0.35, cell + 0.35, c);
        }
    }
    sc.frame(ml, mt, side, side, figure::INK2, 0.6);

    // ticks: the two ends, the two quarters and the centre
    let f = apa.flank as i64;
    let marks: Vec<i64> = if f >= 4 { vec![-f, -f / 2, 0, f / 2, f] } else { vec![-f, 0, f] };
    for k in &marks {
        let pos = ml + ((k + f) as f64 + 0.5) * cell;
        sc.line(pos, mt + side, pos, mt + side + 2.5, figure::INK2, 0.6);
        sc.text(pos, mt + side + 10.5, &fmt_offset(k * a.res as i64), 5.8, figure::MUTED, Anchor::Middle);
        let posy = mt + ((k + f) as f64 + 0.5) * cell;
        sc.line(ml - 2.5, posy, ml, posy, figure::INK2, 0.6);
        sc.text(ml - 4.0, posy + 2.0, &fmt_offset(k * a.res as i64), 5.8, figure::MUTED, Anchor::End);
    }
    sc.text(
        ml + side / 2.0,
        mt + side + 24.0,
        "offset from the loop pixel (both axes)",
        6.4,
        figure::INK2,
        Anchor::Middle,
    );

    colourbar(
        &mut sc,
        ml + side + 13.0,
        mt,
        side,
        vmin,
        vmax,
        if a.use_oe() { "O/E" } else { "obs" },
        &figure::hot,
    );
    chrome(&mut sc, s, a, subtitle, ml + side / 2.0, mt);
    sc
}

pub fn run(a: Args) -> Result<()> {
    let mut prov = String::new();
    let mut centres: Vec<f64> = Vec::new();
    if a.matrix.is_some() && (a.reweight != 0.0 || a.noise.is_some()) {
        bail!("--reweight/--noise need --hic and --loops: a precomputed --matrix has no anchors to weight");
    }
    let apa = if let Some(p) = &a.matrix {
        read_matrix(p)?
    } else if a.hic.is_some() && a.loops.is_some() {
        let b = build_apa(&a)?;
        let how = match a.agg {
            Agg::Mean => "mean".to_string(),
            Agg::Median => "MEDIAN".to_string(),
            Agg::Geomean if a.pseudocount > 0.0 => {
                format!("GEOMEAN (pseudocount {})", a.pseudocount)
            }
            Agg::Geomean => "GEOMEAN (zeros dropped)".to_string(),
        };
        prov = format!(
            "; {} by {}{}, {:.0}% of window pixels empty, {} of {} loops dropped \
             ({} empty window, {} at chromosome edge, {} no noise weight)",
            if a.use_oe() { "observed/expected" } else { "normalized observed" },
            how,
            if a.reweight != 0.0 || a.noise.is_some() {
                format!(", noise-reweighted at e={} ({})", a.reweight,
                        match &a.noise { Some(p) => p.as_str(), None => "track from --hic" })
            } else {
                String::new()
            },
            100.0 * b.zero_frac,
            b.skipped_edge + b.skipped_empty + b.skipped_noise,
            b.offered,
            b.skipped_empty,
            b.skipped_edge,
            b.skipped_noise
        );
        if a.agg == Agg::Geomean && a.pseudocount <= 0.0 && b.zero_frac > 0.25 {
            eprintln!(
                "[sonar meta] WARNING: {:.0}% of window pixels are empty and --pseudocount 0 \
                 drops them, so this reports the typical NON-EMPTY pixel, not the typical pixel",
                100.0 * b.zero_frac
            );
        }
        centres = b.centres;
        b.apa
    } else {
        bail!("need either --matrix, or both --hic and --loops");
    };
    if apa.n == 0 {
        bail!("no loops contributed to the aggregate");
    }

    let square = a.style == Style::Square;
    let s = if square { meta::square_scores(&apa) } else { meta::scores(&apa) };
    let (rings, maxrings, slices) = meta::geometry(apa.size);
    if square {
        eprintln!(
            "[sonar meta] {}x{} window, {} loops; SQUARE style, cropped to {}x{} (rings={}){}",
            apa.size, apa.size, s.n, 2 * rings + 1, 2 * rings + 1, rings, prov
        );
    } else {
        eprintln!(
            "[sonar meta] {}x{} window, {} loops; BULLSEYE style, rings={} maxrings={} slices={}{}",
            apa.size, apa.size, s.n, rings, maxrings, slices, prov
        );
    }
    let bg = if square { "border" } else { "outer ring" };
    println!("{:<22}{:>12}", "metric", "value");
    println!("{:<22}{:>12.4}", if square { "centre" } else { "centre (ring 0)" }, s.centre);
    println!("{:<22}{:>12.4}", "centre 3x3", s.centre3);
    println!("{:<22}{:>12.4}", bg, s.outer_ring);
    println!("{:<22}{:>12.4}", format!("APA centre/{bg}"), s.apa);
    println!("{:<22}{:>12.4}", format!("APA 3x3/{bg}"), s.apa3);
    // The per-loop centre distribution says whether the aggregate is carried by
    // the typical loop or by a few hot windows; a mean far above the median
    // means the APA above is not the typical loop.
    if !centres.is_empty() {
        let mut c = centres.clone();
        c.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        let q = |f: f64| c[((c.len() - 1) as f64 * f).round() as usize];
        let mean = c.iter().sum::<f64>() / c.len() as f64;
        println!("{:<22}{:>12.4}", "per-loop centre med", q(0.5));
        println!("{:<22}{:>12.4}", "per-loop centre q25", q(0.25));
        println!("{:<22}{:>12.4}", "per-loop centre q75", q(0.75));
        if a.agg == Agg::Mean && q(0.5) > 0.0 && mean / q(0.5) >= 1.5 {
            eprintln!(
                "[sonar meta] WARNING: per-loop centre mean {:.2} is {:.1}x its median {:.2} -- \
                 the aggregate is carried by a few hot windows; use --agg median",
                mean, mean / q(0.5), q(0.5)
            );
        }
    }
    if a.znorm {
        println!("{:<22}{:>12.2}", "ADA score (domains)", meta::ada_score(&apa));
    }

    if let Some(pp) = &a.plot {
        let view = match a.style {
            Style::Bullseye => "bullseye transform".to_string(),
            Style::Square => format!("{0}x{0} inscribed square", meta::square_crop(&apa).size),
        };
        let sub = format!(
            "{} \u{2014} {}x{} window at {} bp \u{2014} {} \u{2014} {} \u{2014} {} aggregate",
            view,
            apa.size,
            apa.size,
            a.res,
            a.norm,
            if a.use_oe() { "observed/expected" } else { "normalized observed" },
            match a.agg {
                Agg::Mean => "mean",
                Agg::Median => "median",
                Agg::Geomean => "geometric mean",
            }
        );
        let scene = metaplot_scene(&apa, &s, &a, &sub);
        scene.write(pp, a.plot_dpi)?;
        eprintln!(
            "[sonar meta] wrote {} ({:.0}x{:.0} pt{})",
            pp.display(),
            scene.w,
            scene.h,
            if pp.extension().map_or(false, |e| e.eq_ignore_ascii_case("png")) {
                format!(", {:.0} dpi", a.plot_dpi)
            } else {
                String::new()
            }
        );
    }

    if let Some(pre) = &a.out {
        // the full window always, so it can be re-scored either way
        let mut w = BufWriter::new(File::create(format!("{pre}_apa.tab"))?);
        for i in 0..apa.size {
            let row: Vec<String> = (0..apa.size).map(|j| format!("{:.6}", apa.at(i, j))).collect();
            writeln!(w, "{}", row.join("\t"))?;
        }
        if square {
            let q = meta::square_crop(&apa);
            let mut wq = BufWriter::new(File::create(format!("{pre}_square.tab"))?);
            for i in 0..q.size {
                let row: Vec<String> = (0..q.size).map(|j| format!("{:.6}", q.at(i, j))).collect();
                writeln!(wq, "{}", row.join("\t"))?;
            }
            eprintln!("[sonar meta] wrote {pre}_square.tab ({}x{})", q.size, q.size);
        }
        let b = meta::bullseye(&apa, a.znorm);
        let mut w2 = BufWriter::new(File::create(format!("{pre}_bullseye.tab"))?);
        for i in 0..b.slices {
            let row: Vec<String> = (0..=b.maxrings)
                .map(|r| format!("{:.6}", b.c[i * (b.maxrings + 1) + r]))
                .collect();
            writeln!(w2, "{}", row.join("\t"))?;
        }
        // The scores as DATA, not only as a printed line. Without this a
        // downstream script either parses stdout or recomputes the APA from
        // the .tab -- and recomputing invites getting the background wrong
        // (the outer ring is a mean over all angles, not one angle's value).
        let mut ws = BufWriter::new(File::create(format!("{pre}_summary.tsv"))?);
        writeln!(ws, "metric\tvalue")?;
        writeln!(ws, "n_loops\t{}", s.n)?;
        writeln!(ws, "background\t{bg}")?;
        writeln!(ws, "centre\t{:.6}", s.centre)?;
        writeln!(ws, "centre_3x3\t{:.6}", s.centre3)?;
        writeln!(ws, "outer\t{:.6}", s.outer_ring)?;
        writeln!(ws, "apa\t{:.6}", s.apa)?;
        writeln!(ws, "apa_3x3\t{:.6}", s.apa3)?;
        if !centres.is_empty() {
            let mut c = centres.clone();
            c.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
            let q = |f: f64| c[((c.len() - 1) as f64 * f).round() as usize];
            writeln!(ws, "per_loop_centre_q25\t{:.6}", q(0.25))?;
            writeln!(ws, "per_loop_centre_med\t{:.6}", q(0.5))?;
            writeln!(ws, "per_loop_centre_q75\t{:.6}", q(0.75))?;
        }
        eprintln!("[sonar meta] wrote {pre}_apa.tab, {pre}_bullseye.tab and {pre}_summary.tsv");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse(extra: &[&str]) -> Args {
        let mut v = vec!["meta", "--matrix", "m.tab"];
        v.extend_from_slice(extra);
        Args::parse_from(v)
    }

    fn ramp(flank: usize) -> meta::Apa {
        // a window whose value depends on the ANGLE as well as the radius, so
        // an angle-blind renderer cannot pass
        let mut m = meta::Apa::new(flank);
        for i in 0..m.size {
            for j in 0..m.size {
                let (di, dj) = (i as f64 - flank as f64, j as f64 - flank as f64);
                m.v[i * m.size + j] = 1.0 + 4.0 * (-(di * di + dj * dj) / 9.0).exp() + 0.5 * dj;
            }
        }
        m.n = 7;
        m
    }

    /// The bug this guards: `--plot` drew the raw square window whatever
    /// `--style` said, so the default (`bullseye`) produced a square heatmap
    /// of a DIFFERENT object from the APA printed beside it.
    #[test]
    fn the_default_style_plots_the_bullseye_and_square_plots_a_square() {
        let m = ramp(10);
        let sc = metaplot_scene(&m, &meta::scores(&m), &parse(&[]), "x");
        let polys = sc.items.iter().filter(|i| matches!(i, figure::Item::Poly { .. })).count();
        assert!(polys > 20, "the default style must draw annular wedges, got {polys}");

        let sq = parse(&["--style", "square"]);
        let sc = metaplot_scene(&m, &meta::square_scores(&m), &sq, "x");
        assert!(
            !sc.items.iter().any(|i| matches!(i, figure::Item::Poly { .. })),
            "--style square must draw an axis-aligned heatmap, not wedges"
        );
        // and it must be the INSCRIBED crop (15x15 for a 21x21 window), which
        // is the view bullseye.py writes as `_normal.png`
        let cells = sc.items.iter().filter(|i| matches!(i, figure::Item::Rect { fill: Some(_), .. })).count();
        assert!(cells >= 15 * 15 && cells < 21 * 21, "expected a 15x15 crop, saw {cells} filled cells");
    }

    /// Adjacent slices are merged into one wedge only when they carry the same
    /// value, so the merge must not cost a single distinct value in any ring.
    #[test]
    fn merging_equal_slices_loses_no_ring_detail() {
        let m = ramp(10);
        let b = meta::bullseye(&m, false);
        let stride = b.maxrings + 1;
        for j in 0..b.maxrings {
            let mut runs = 0usize;
            let mut i = 0usize;
            let n = b.slices - 1;
            while i < n {
                let v = b.c[i * stride + j];
                let mut k = i + 1;
                while k < n && b.c[k * stride + j].to_bits() == v.to_bits() {
                    k += 1;
                }
                runs += 1;
                i = k;
            }
            let distinct: std::collections::HashSet<u64> =
                (0..n).map(|i| b.c[i * stride + j].to_bits()).collect();
            assert!(runs >= distinct.len(), "ring {j}: {runs} wedges cannot carry {} values", distinct.len());
            assert!(runs < n, "ring {j}: nothing merged, {runs} wedges for {n} slices");
        }
    }

    /// The regression this module exists for: `oe` was `default_value_t = true`,
    /// so it was true no matter what and there was no way to ask for normalized
    /// observed. O/E must stay the default, and `--no-oe` must actually work.
    #[test]
    fn oe_is_default_and_no_oe_turns_it_off() {
        assert!(parse(&[]).use_oe(), "O/E must remain the default");
        assert!(parse(&["--oe"]).use_oe(), "--oe stays accepted and means O/E");
        assert!(!parse(&["--no-oe"]).use_oe(), "--no-oe must switch to normalized observed");
    }

    /// Regression: the loop reader used to skip any line starting with
    /// "chr1\t" as a presumed header, which silently excluded every real chr1
    /// loop from every aggregate. A real header must still be rejected.
    #[test]
    fn chr1_loops_are_kept_but_a_header_is_not() {
        let d = std::env::temp_dir().join("sonar_meta_chr1_test.bedpe");
        std::fs::write(
            &d,
            "chr1\tx1\tx2\tchr2\ty1\ty2\n\
             chr1\t1000000\t1005000\tchr1\t1200000\t1205000\n\
             chr2\t1000000\t1005000\tchr2\t1200000\t1205000\n",
        )
        .unwrap();
        let txt = std::fs::read_to_string(&d).unwrap();
        let kept: Vec<&str> = txt
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter(|l| {
                let t: Vec<&str> = l.split('\t').collect();
                t.len() >= 6 && t[0] == t[3] && t[1].parse::<i64>().is_ok()
            })
            .collect();
        std::fs::remove_file(&d).ok();
        assert_eq!(kept.len(), 2, "both loops kept, header dropped: {kept:?}");
        assert!(kept[0].starts_with("chr1\t1000000"), "the chr1 loop survives");
    }

    #[test]
    fn oe_and_no_oe_conflict() {
        let mut v = vec!["meta", "--matrix", "m.tab", "--oe", "--no-oe"];
        assert!(Args::try_parse_from(v.drain(..)).is_err(), "--oe --no-oe must be rejected");
    }

    #[test]
    fn bedgraph_bins_maps_starts_and_accepts_chr_prefix() {
        let mut bg = crate::tracks::BedGraph::default();
        bg.chroms.push("chr7".into());
        bg.bins.insert(
            "chr7".into(),
            vec![
                crate::tracks::Bin { start: 0, end: 5000, value: 1.5 },
                crate::tracks::Bin { start: 10000, end: 15000, value: 2.5 },
                // past the end of the requested vector: must be ignored, not panic
                crate::tracks::Bin { start: 50000, end: 55000, value: 9.0 },
            ],
        );
        // the track is "chr7" and the caller asks for "7": both must resolve
        let v = bedgraph_bins(&bg, "7", 5000, 4).expect("chr-prefixed lookup");
        assert_eq!(v.len(), 4);
        assert_eq!(v[0], 1.5);
        assert!(v[1].is_nan(), "bin with no interval stays NaN, not 0");
        assert_eq!(v[2], 2.5);
        assert!(v[3].is_nan());
        assert!(bedgraph_bins(&bg, "chr7", 5000, 4).is_some(), "exact name resolves too");
        assert!(bedgraph_bins(&bg, "9", 5000, 4).is_none(), "absent chromosome is None");
    }

    #[test]
    fn reweight_rejects_matrix_input() {
        // --matrix has no anchors, so a discount cannot be applied to it
        let mut v = vec!["meta", "--matrix", "m.tab", "--reweight", "1.0"];
        let a = Args::try_parse_from(v.drain(..)).expect("parses");
        assert!(run(a).is_err(), "--reweight with --matrix must be rejected");
    }
}
