//! Dump a normalization vector so it can be diffed against hicstraw.
use anyhow::Result;
#[path = "../hic.rs"] mod hic;
fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (path, chrom, res) = (&a[1], &a[2], a[3].parse::<i32>()?);
    let f = hic::HicFile::open(path)?;
    let names = f.norm_names(res)?;
    eprintln!("norms at {res} bp: {names:?}");
    if a.len() > 4 {
        let v = f.norm_vector(chrom, res, &a[4])?;
        for (i, x) in v.iter().enumerate() { println!("{i}\t{x}"); }
    }
    Ok(())
}
