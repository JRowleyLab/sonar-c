//! Cooler (`.cool` / `.mcool`) input — the `cooler` backend of jukebox_hic.backends, read
//! through the system HDF5 library. Exposes the same view as [`crate::hic::HicFile`]:
//! chromosomes, resolutions, cis contacts inside a diagonal band, whole-chromosome scan,
//! and per-bin normalization columns.
//!
//! Conventions: cooler's `weight` column is MULTIPLICATIVE (balanced = c·w_i·w_j) and is
//! returned inverted so every consumer can keep the .hic rule "divide by the vector";
//! other `bins/*` numeric columns (hic2cool's KR, VC, ... ) are already divisive.

use anyhow::{anyhow, bail, Context, Result};
use hdf5::types::TypeDescriptor;
use hdf5::{Dataset, File, Group};

use crate::hic::{Chromosome, Contact};

pub struct CoolFile {
    pub path: String,
    file: File,
    /// `resolutions/{res}` groups for an .mcool; `None` = single-resolution .cool at the root
    multi: bool,
    pub chromosomes: Vec<Chromosome>,
    pub resolutions: Vec<i32>,
}

fn read_i64(ds: &Dataset, range: std::ops::Range<usize>) -> Result<Vec<i64>> {
    if range.is_empty() {
        return Ok(Vec::new());
    }
    let td = ds.dtype()?.to_descriptor()?;
    Ok(match td {
        TypeDescriptor::Integer(hdf5::types::IntSize::U8) => ds.read_slice_1d::<i64, _>(range)?.to_vec(),
        TypeDescriptor::Integer(hdf5::types::IntSize::U4) => ds.read_slice_1d::<i32, _>(range)?.iter().map(|v| *v as i64).collect(),
        TypeDescriptor::Integer(hdf5::types::IntSize::U2) => ds.read_slice_1d::<i16, _>(range)?.iter().map(|v| *v as i64).collect(),
        TypeDescriptor::Unsigned(hdf5::types::IntSize::U8) => ds.read_slice_1d::<u64, _>(range)?.iter().map(|v| *v as i64).collect(),
        TypeDescriptor::Unsigned(hdf5::types::IntSize::U4) => ds.read_slice_1d::<u32, _>(range)?.iter().map(|v| *v as i64).collect(),
        TypeDescriptor::Float(hdf5::types::FloatSize::U8) => ds.read_slice_1d::<f64, _>(range)?.iter().map(|v| *v as i64).collect(),
        other => bail!("{}: unsupported integer dtype {other:?}", ds.name()),
    })
}

fn read_f64(ds: &Dataset, range: std::ops::Range<usize>) -> Result<Vec<f64>> {
    if range.is_empty() {
        return Ok(Vec::new());
    }
    let td = ds.dtype()?.to_descriptor()?;
    Ok(match td {
        TypeDescriptor::Float(hdf5::types::FloatSize::U8) => ds.read_slice_1d::<f64, _>(range)?.to_vec(),
        TypeDescriptor::Float(hdf5::types::FloatSize::U4) => ds.read_slice_1d::<f32, _>(range)?.iter().map(|v| *v as f64).collect(),
        TypeDescriptor::Integer(hdf5::types::IntSize::U8) => ds.read_slice_1d::<i64, _>(range)?.iter().map(|v| *v as f64).collect(),
        TypeDescriptor::Integer(hdf5::types::IntSize::U4) => ds.read_slice_1d::<i32, _>(range)?.iter().map(|v| *v as f64).collect(),
        TypeDescriptor::Integer(hdf5::types::IntSize::U2) => ds.read_slice_1d::<i16, _>(range)?.iter().map(|v| *v as f64).collect(),
        TypeDescriptor::Unsigned(hdf5::types::IntSize::U4) => ds.read_slice_1d::<u32, _>(range)?.iter().map(|v| *v as f64).collect(),
        TypeDescriptor::Unsigned(hdf5::types::IntSize::U8) => ds.read_slice_1d::<u64, _>(range)?.iter().map(|v| *v as f64).collect(),
        other => bail!("{}: unsupported numeric dtype {other:?}", ds.name()),
    })
}

fn read_strings(ds: &Dataset) -> Result<Vec<String>> {
    let td = ds.dtype()?.to_descriptor()?;
    Ok(match td {
        TypeDescriptor::FixedAscii(n) | TypeDescriptor::FixedUnicode(n) => {
            if n <= 256 {
                let v: Vec<hdf5::types::FixedUnicode<256>> = match ds.read_raw() {
                    Ok(v) => v,
                    Err(_) => ds.read_raw::<hdf5::types::FixedAscii<256>>()?.into_iter().map(|s| s.as_str().parse().unwrap()).collect(),
                };
                v.iter().map(|s| s.as_str().trim_end_matches('\0').to_string()).collect()
            } else {
                bail!("{}: string width {n} too large", ds.name())
            }
        }
        TypeDescriptor::VarLenUnicode => ds.read_raw::<hdf5::types::VarLenUnicode>()?.iter().map(|s| s.as_str().to_string()).collect(),
        TypeDescriptor::VarLenAscii => ds.read_raw::<hdf5::types::VarLenAscii>()?.iter().map(|s| s.as_str().to_string()).collect(),
        other => bail!("{}: unsupported string dtype {other:?}", ds.name()),
    })
}

fn attr_i64(g: &Group, name: &str) -> Option<i64> {
    let a = g.attr(name).ok()?;
    if let Ok(v) = a.read_scalar::<i64>() {
        return Some(v);
    }
    if let Ok(v) = a.read_scalar::<i32>() {
        return Some(v as i64);
    }
    a.read_scalar::<f64>().ok().map(|v| v as i64)
}

impl CoolFile {
    pub fn is_cooler_path(path: &str) -> bool {
        let p = path.to_ascii_lowercase();
        p.ends_with(".cool") || p.ends_with(".mcool") || p.contains(".mcool::")
    }

    pub fn open(path: &str) -> Result<Self> {
        // cooler's URI form `file.mcool::/resolutions/5000` names one resolution
        // of a multi-resolution file. `is_cooler_path` has always accepted it,
        // but the whole string was then handed to HDF5 as a file name.
        let (fs_path, only) = match path.split_once("::") {
            Some((f, g)) => {
                let r = g.trim_matches('/').strip_prefix("resolutions/").and_then(|r| r.parse::<i32>().ok())
                    .ok_or_else(|| anyhow!("{path}: expected <file>::/resolutions/<bp> after '::'"))?;
                (f, Some(r))
            }
            None => (path, None),
        };
        let file = File::open(fs_path).with_context(|| format!("opening {fs_path} as HDF5"))?;
        let multi = file.group("resolutions").is_ok();
        if only.is_some() && !multi {
            bail!("{path}: {fs_path} is a single-resolution .cool, it has no resolutions/ group");
        }
        let mut resolutions: Vec<i32> = Vec::new();
        let root: Group = if multi {
            let rg = file.group("resolutions")?;
            let mut stored: Vec<i32> = Vec::new();
            for name in rg.member_names()? {
                if let Ok(r) = name.parse::<i32>() {
                    stored.push(r);
                    if only.map_or(true, |o| o == r) {
                        resolutions.push(r);
                    }
                }
            }
            stored.sort();
            resolutions.sort();
            if stored.is_empty() {
                bail!("{path}: resolutions/ group holds no numeric resolutions");
            }
            if resolutions.is_empty() {
                bail!("{path}: resolution {} not stored in {fs_path} (have {stored:?})", only.unwrap_or(0));
            }
            rg.group(&resolutions[0].to_string())?
        } else {
            let g = file.group("/")?;
            let bs = attr_i64(&g, "bin-size").ok_or_else(|| anyhow!("{path}: no bin-size attribute — not a cooler file"))?;
            resolutions.push(bs as i32);
            g
        };
        let names = read_strings(&root.dataset("chroms/name")?)?;
        let lens = read_i64(&root.dataset("chroms/length")?, 0..names.len())?;
        let chromosomes = names.into_iter().zip(lens).enumerate().map(|(i, (name, length))| Chromosome { index: i as i32, name, length }).collect();
        Ok(CoolFile { path: path.to_string(), file, multi, chromosomes, resolutions })
    }

    fn group(&self, res: i32) -> Result<Group> {
        if self.multi {
            self.file.group(&format!("resolutions/{res}")).with_context(|| format!("{}: no resolution {res}", self.path))
        } else {
            if self.resolutions[0] != res {
                bail!("{}: stored at {} bp, not {res}", self.path, self.resolutions[0]);
            }
            Ok(self.file.group("/")?)
        }
    }

    pub fn chrom(&self, name: &str) -> Option<&Chromosome> {
        self.chromosomes.iter().find(|c| c.name == name)
    }

    /// Bin range [b0, b1) of a chromosome at `res`.
    fn bin_range(&self, g: &Group, chrom: &Chromosome) -> Result<(usize, usize)> {
        let off = read_i64(&g.dataset("indexes/chrom_offset")?, chrom.index as usize..chrom.index as usize + 2)?;
        Ok((off[0] as usize, off[1] as usize))
    }

    /// Cis contacts of `chrom` with |bin2 − bin1| <= band_bins, bins relative to the chromosome.
    pub fn band_contacts(&self, chrom: &str, res: i32, band_bins: u32) -> Result<Vec<Contact>> {
        let c = self.chrom(chrom).ok_or_else(|| anyhow!("chromosome {chrom} not in file"))?;
        let g = self.group(res)?;
        let (b0, b1) = self.bin_range(&g, c)?;
        let off = read_i64(&g.dataset("indexes/bin1_offset")?, b0..b1 + 1)?;
        let (p0, p1) = (off[0] as usize, off[b1 - b0] as usize);
        let d_bin1 = g.dataset("pixels/bin1_id")?;
        let d_bin2 = g.dataset("pixels/bin2_id")?;
        let d_count = g.dataset("pixels/count")?;
        let mut out = Vec::new();
        const CHUNK: usize = 8_000_000;
        let mut s = p0;
        while s < p1 {
            let e = (s + CHUNK).min(p1);
            let bin1 = read_i64(&d_bin1, s..e)?;
            let bin2 = read_i64(&d_bin2, s..e)?;
            let count = read_f64(&d_count, s..e)?;
            for i in 0..bin1.len() {
                let (a, b) = (bin1[i], bin2[i]);
                if b >= b1 as i64 || b < a {
                    continue;
                }
                if (b - a) as u64 > band_bins as u64 {
                    continue;
                }
                let v = count[i];
                if !(v.is_finite() && v != 0.0) {
                    continue;
                }
                out.push(Contact { bin1: (a - b0 as i64) as u32, bin2: (b - b0 as i64) as u32, count: v as f32 });
            }
            s = e;
        }
        Ok(out)
    }

    /// (total cis contacts counted once, sample-noise's whole-chromosome default expectation).
    pub fn chrom_scan(&self, chrom: &str, res: i32) -> Result<(f64, f64)> {
        let contacts = self.band_contacts(chrom, res, u32::MAX / 4)?;
        Ok(crate::hic::scan_stats(&contacts))
    }

    pub fn cis_total(&self, chrom: &str) -> Result<f64> {
        let coarsest = *self.resolutions.iter().max().unwrap();
        Ok(self.band_contacts(chrom, coarsest, u32::MAX / 4)?.iter().map(|c| c.count as f64).sum())
    }

    /// Numeric `bins/*` columns other than the coordinates.
    pub fn norm_names(&self, res: i32) -> Result<Vec<String>> {
        let g = self.group(res)?.group("bins")?;
        let mut v = Vec::new();
        for name in g.member_names()? {
            if matches!(name.as_str(), "chrom" | "start" | "end") {
                continue;
            }
            if let Ok(ds) = g.dataset(&name) {
                if matches!(ds.dtype()?.to_descriptor()?, TypeDescriptor::Float(_) | TypeDescriptor::Integer(_)) {
                    v.push(name);
                }
            }
        }
        Ok(v)
    }

    /// Divisive normalization vector for `chrom` (cooler `weight` inverted). `KR`/`ICE`/
    /// `BALANCED` fall back to `weight` when no column of that name exists.
    pub fn norm_vector(&self, chrom: &str, res: i32, name: &str) -> Result<Vec<f64>> {
        let c = self.chrom(chrom).ok_or_else(|| anyhow!("chromosome {chrom} not in file"))?;
        let g = self.group(res)?;
        let (b0, b1) = self.bin_range(&g, c)?;
        let bins = g.group("bins")?;
        let (col, invert) = if bins.dataset(name).is_ok() {
            (name.to_string(), name == "weight")
        } else if matches!(name.to_ascii_uppercase().as_str(), "KR" | "ICE" | "BALANCED" | "WEIGHT") && bins.dataset("weight").is_ok() {
            ("weight".to_string(), true)
        } else {
            bail!("no '{name}' column in bins/ (available: {:?})", self.norm_names(res).unwrap_or_default());
        };
        let mut v = read_f64(&bins.dataset(&col)?, b0..b1)?;
        if invert {
            for x in v.iter_mut() {
                *x = if x.is_finite() && *x != 0.0 { 1.0 / *x } else { f64::NAN };
            }
        }
        let finite = v.iter().filter(|x| x.is_finite() && **x > 0.0).count();
        if finite * 100 < v.len() {
            bail!("{chrom}: '{name}' column is {finite}/{} usable — refusing it as garbage", v.len());
        }
        Ok(v)
    }
}
