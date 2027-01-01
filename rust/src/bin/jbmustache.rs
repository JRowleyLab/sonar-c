//! Mustache loop calling, ported to Rust. Standalone driver used to validate
//! call-level concordance against the reference Python implementation before
//! the caller is folded into the unified CLI.
//!
//! Note the reference clamps the distance filter to `200 * res` when a smaller
//! value is supplied, so at 10 kb the effective band is 2 Mb regardless of what
//! `-d` says. We default to the same 200 bins.

#[path = "../hic.rs"]
mod hic;
#[path = "../mustache.rs"]
mod mustache;

use anyhow::Result;
use clap::Parser;
use std::fs::File;
use std::io::{BufWriter, Write};

#[derive(Parser, Debug)]
#[command(name = "jbmustache", about = "Mustache loop caller (Rust port)")]
struct Args {
    #[arg(long)]
    hic: String,
    #[arg(long)]
    out: String,
    #[arg(long, default_value_t = 10000)]
    res: i32,
    /// Normalization to read from the .hic (the reference uses KR, falling back to VC)
    #[arg(long, default_value = "KR")]
    norm: String,
    /// Max anchor separation in bins. 500 = 5 Mb at 10 kb. The reference clamps
    /// to [200*res, 2000*res], so 5 Mb passes through unclamped.
    #[arg(long, default_value_t = 500)]
    band: usize,
    #[arg(long, default_value_t = 1.6)]
    sigma0: f64,
    #[arg(long, default_value_t = 10)]
    scales: usize,
    #[arg(long, default_value_t = 2)]
    octaves: usize,
    /// q-value threshold (reference -pt)
    #[arg(long, default_value_t = 0.1)]
    pt: f64,
    /// sparsity threshold (reference -st)
    #[arg(long, default_value_t = 0.88)]
    st: f64,
    /// Comma-separated chromosomes; default is every chromosome in the file
    #[arg(long, value_delimiter = ',')]
    chroms: Option<Vec<String>>,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let f = hic::HicFile::open(&a.hic)?;
    let p = mustache::Params {
        sigma0: a.sigma0,
        s: a.scales,
        octaves: a.octaves,
        pt: a.pt,
        st: a.st,
        distance_px: a.band,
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
    writeln!(out, "#chrom1\tstart1\tend1\tchrom2\tstart2\tend2\tfdr\tscale")?;
    let mut total = 0usize;

    for ch in &chroms {
        let nv = match f.norm_vector(ch, a.res, &a.norm) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{ch}: no {} vector ({e}); skipped", a.norm);
                continue;
            }
        };
        let contacts = match f.band_contacts(ch, a.res, a.band as u32) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{ch}: {e}; skipped");
                continue;
            }
        };
        if contacts.is_empty() {
            eprintln!("{ch}: no contacts; skipped");
            continue;
        }
        // KR-normalized values, exactly what straw hands the reference
        let mut xs: Vec<u32> = Vec::with_capacity(contacts.len());
        let mut ys: Vec<u32> = Vec::with_capacity(contacts.len());
        let mut vs: Vec<f64> = Vec::with_capacity(contacts.len());
        for c in &contacts {
            let (i, j) = (c.bin1 as usize, c.bin2 as usize);
            if i >= nv.len() || j >= nv.len() {
                continue;
            }
            let d = nv[i] * nv[j];
            if !d.is_finite() || d == 0.0 {
                continue;
            }
            let val = c.count as f64 / d;
            if !val.is_finite() || val == 0.0 {
                continue;
            }
            xs.push(c.bin1);
            ys.push(c.bin2);
            vs.push(val);
        }
        if xs.is_empty() {
            eprintln!("{ch}: nothing after normalization; skipped");
            continue;
        }
        let nbins = *xs.iter().chain(ys.iter()).max().unwrap() as usize + 1;
        mustache::normalize_sparse(&xs, &ys, &mut vs, nbins, a.res as u32, a.band);
        let loops = mustache::call_chrom(&xs, &ys, &vs, nbins, &p);
        let r = a.res as usize;
        for l in &loops {
            writeln!(
                out,
                "{ch}\t{}\t{}\t{ch}\t{}\t{}\t{:.6e}\t{:.4}",
                l.bin1 * r,
                (l.bin1 + 1) * r,
                l.bin2 * r,
                (l.bin2 + 1) * r,
                l.q,
                l.scale
            )?;
        }
        eprintln!("{ch}: {} loops", loops.len());
        total += loops.len();
    }
    eprintln!("total {total} loops -> {}", a.out);
    Ok(())
}
