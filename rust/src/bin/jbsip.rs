//! SIP loop calling, ported to Rust. Standalone driver used to validate
//! call-level concordance against the reference Java implementation.

#[path = "../hic.rs"]
mod hic;
#[path = "../image.rs"]
mod image;
#[path = "../sip.rs"]
mod sip;

use anyhow::Result;
use clap::Parser;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};

#[derive(Parser, Debug)]
#[command(name = "jbsip", about = "SIP loop caller (Rust port of v1.6.1)")]
struct Args {
    #[arg(long)]
    hic: String,
    #[arg(long)]
    out: String,
    #[arg(long, default_value_t = 10000)]
    res: i32,
    #[arg(long, default_value = "KR")]
    norm: String,
    /// Tile size in bins (SIP -mat). Tiles step by mat/2.
    #[arg(long, default_value_t = 2000)]
    mat: usize,
    #[arg(long, default_value_t = 6)]
    diag: usize,
    #[arg(long, default_value_t = 1.5)]
    gauss: f64,
    #[arg(long = "min", default_value_t = 2.0)]
    min_r: f64,
    #[arg(long = "max", default_value_t = 2.0)]
    max_r: f64,
    #[arg(long, default_value_t = 0.01)]
    sat: f64,
    /// Maxima noise tolerance, 16-bit units (SIP -t)
    #[arg(long, default_value_t = 2800.0)]
    t: f64,
    #[arg(long, default_value_t = 6)]
    nbzero: usize,
    #[arg(long, default_value_t = 0.01)]
    fdr: f64,
    #[arg(long, value_delimiter = ',')]
    chroms: Option<Vec<String>>,
    /// Tile step in bins. SIP's `hic` mode steps by mat/2 (50% overlap); the
    /// SIPwrapper `processed` path uses non-overlapping tiles (step = mat).
    /// 0 selects mat/2.
    #[arg(long, default_value_t = 0)]
    step: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let f = hic::HicFile::open(&a.hic)?;
    let p = sip::Params {
        mat: a.mat,
        res: a.res,
        diag: a.diag,
        gauss: a.gauss,
        min_r: a.min_r,
        max_r: a.max_r,
        sat: a.sat,
        thresh: a.t,
        nb_zero: a.nbzero,
        fdr: a.fdr,
        min_apscore: 1.2,
        background: 0.25,
    };
    let chroms: Vec<String> = match &a.chroms {
        Some(c) => c.clone(),
        None => f
            .chromosomes
            .iter()
            .map(|c| c.name.clone())
            .filter(|n| {
                let s = n.trim_start_matches("chr");
                s.parse::<u32>().is_ok() || s == "X"
            })
            .collect(),
    };

    let mut out = BufWriter::new(File::create(&a.out)?);
    writeln!(
        out,
        "chromosome1\tx1\tx2\tchromosome2\ty1\ty2\tcolor\tAPScoreAvg\tProbabilityofEnrichment\t\
         RegAPScoreAvg\tAvg_diffMaxNeihgboor_1\tAvg_diffMaxNeihgboor_2\tavg\tstd\tvalue"
    )?;
    let mut total = 0usize;

    for ch in &chroms {
        let nv = match f.norm_vector(ch, a.res, &a.norm) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{ch}: no {} vector ({e}); skipped", a.norm);
                continue;
            }
        };
        // SIP tiles are `mat` bins wide, so a loop can sit anywhere in the tile;
        // read the full intra-chromosomal band the tiles can cover.
        let contacts = match f.band_contacts(ch, a.res, a.mat as u32) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{ch}: {e}; skipped");
                continue;
            }
        };
        if contacts.is_empty() {
            continue;
        }
        // normalized observed
        let mut norm_obs: Vec<(u32, u32, f32)> = Vec::with_capacity(contacts.len());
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
            if v.is_finite() {
                norm_obs.push((c.bin1, c.bin2, v as f32));
            }
        }
        if norm_obs.is_empty() {
            continue;
        }
        let nbins = nv.len();
        // expected[d]: mean normalized value over ALL bin pairs at that
        // distance. Restricting the denominator to mappable pairs inflates it
        // by 12% at d=1 rising to 50% at d=1000 versus `juicer_tools dump
        // expected`, which is what SIP actually consumes.
        let maxd = a.mat.min(nbins);
        let mut sum = vec![0.0f64; maxd + 1];
        for &(b1, b2, v) in &norm_obs {
            let d = (b2 - b1) as usize;
            if d <= maxd {
                sum[d] += v as f64;
            }
        }
        let mut expected = vec![0.0f64; maxd + 1];
        for d in 0..=maxd {
            let n = nbins.saturating_sub(d);
            expected[d] = if n > 0 { sum[d] / n as f64 } else { 0.0 };
        }

        if let Ok(path) = std::env::var("JBSIP_DUMP_EXPECTED") {
            use std::io::Write as _;
            let mut fh = std::fs::File::create(format!("{path}.{ch}")).unwrap();
            for d in 0..=maxd { writeln!(fh, "{}", expected[d]).unwrap(); }
            eprintln!("{ch}: wrote expected vector ({} entries)", maxd + 1);
        }

        let step = if a.step == 0 { a.mat / 2 } else { a.step };
        let starts: Vec<usize> = (0..nbins).step_by(step).filter(|s| *s + 1 < nbins).collect();
        let found: Vec<sip::SipLoop> = starts
            .par_iter()
            .flat_map(|&s| {
                let (ome, nrm) = sip::build_tile(&norm_obs, &expected, s, a.mat);
                let mut loops = sip::call_tile(&ome, &nrm, s, &p);
                // same test as `sip::run_chrom` (CoordinatesCorrection.imageToGenomeCoordinate):
                // the +-2-bin re-centring can walk a maximum back inside `diag`
                loops.retain(|l| l.x.abs_diff(l.y) > p.diag);
                loops
            })
            .collect();

        // overlapping tiles see the same loop twice; keep the best-scoring copy
        let mut best: HashMap<(usize, usize), sip::SipLoop> = HashMap::new();
        for l in found {
            let mut dup = None;
            for dx in -2isize..=2 {
                for dy in -2isize..=2 {
                    let k = (
                        (l.x as isize + dx).max(0) as usize,
                        (l.y as isize + dy).max(0) as usize,
                    );
                    if best.contains_key(&k) {
                        dup = Some(k);
                    }
                }
            }
            match dup {
                Some(k) if best[&k].apscore >= l.apscore => {}
                Some(k) => {
                    best.remove(&k);
                    best.insert((l.x, l.y), l);
                }
                None => {
                    best.insert((l.x, l.y), l);
                }
            }
        }
        // white-strip bins come from the VC vector, as SIP dumps (`dump norm VC`)
        let bad_bin: Vec<bool> = match f.norm_vector(ch, a.res, "VC") {
            Ok(vc) => vc.iter().map(|v| !v.is_finite() || *v < 0.30).collect(),
            Err(_) => {
                eprintln!("{ch}: no VC vector; white-strip filter skipped");
                vec![false; nbins]
            }
        };
        let prefilter: Vec<sip::SipLoop> = best.into_values().collect();
        let deduped = sip::remove_white_strip(prefilter.clone(), &bad_bin);
        let kept = sip::filter_loops(deduped.clone(), &p);
        if let Ok(path) = std::env::var("JBSIP_DUMP_STAGES") {
            use std::io::Write as _;
            let mut fh = std::fs::File::create(format!("{path}.{ch}")).unwrap();
            writeln!(fh, "#stage\tx\ty\tap\treg\tavg\tvalue").unwrap();
            for (tag, set) in [("scored", &prefilter), ("afterstrip", &deduped), ("final", &kept)] {
                for l in set.iter() {
                    writeln!(fh, "{tag}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                             l.x, l.y, l.apscore, l.regional, l.avg, l.value).unwrap();
                }
            }
            let (ac, rc) = sip::fdr_cutoffs(&deduped, p.fdr);
            eprintln!("{ch}: stages scored={} strip={} final={} (fdr cuts ap={ac:.3} reg={rc:.3})",
                      prefilter.len(), deduped.len(), kept.len());
        }
        let r = a.res as usize;
        for l in &kept {
            // emitted lower-triangle, as SIP does
            let (x, y) = if l.x <= l.y { (l.x, l.y) } else { (l.y, l.x) };
            writeln!(
                out,
                "{ch}\t{}\t{}\t{ch}\t{}\t{}\t0,0,0\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}",
                x * r, (x + 1) * r, y * r, (y + 1) * r,
                l.apscore, l.prob, l.regional, l.n1, l.n2, l.avg, l.std, l.value
            )?;
        }
        eprintln!("{ch}: {} loops", kept.len());
        total += kept.len();
    }
    eprintln!("total {total} loops -> {}", a.out);
    Ok(())
}
