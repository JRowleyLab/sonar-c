//! One contact source for `.hic` and (with the `cool` feature) `.cool`/`.mcool` files.

use anyhow::Result;

use crate::hic::{Chromosome, Contact, HicFile};

pub enum Source {
    Hic(HicFile),
    #[cfg(feature = "cool")]
    Cool(crate::cool::CoolFile),
}

pub fn open(path: &str) -> Result<Source> {
    #[cfg(feature = "cool")]
    if crate::cool::CoolFile::is_cooler_path(path) {
        return Ok(Source::Cool(crate::cool::CoolFile::open(path)?));
    }
    #[cfg(not(feature = "cool"))]
    if path.to_ascii_lowercase().ends_with(".cool") || path.to_ascii_lowercase().ends_with(".mcool") {
        anyhow::bail!("{path}: this binary was built without the `cool` feature (needs the HDF5 library)");
    }
    Ok(Source::Hic(HicFile::open(path)?))
}

impl Source {
    pub fn kind(&self) -> String {
        match self {
            Source::Hic(h) => format!(".hic v{}", h.version),
            #[cfg(feature = "cool")]
            Source::Cool(c) => if c.resolutions.len() > 1 { ".mcool".into() } else { ".cool".into() },
        }
    }
    pub fn chromosomes(&self) -> &[Chromosome] {
        match self {
            Source::Hic(h) => &h.chromosomes,
            #[cfg(feature = "cool")]
            Source::Cool(c) => &c.chromosomes,
        }
    }
    pub fn resolutions(&self) -> &[i32] {
        match self {
            Source::Hic(h) => &h.resolutions,
            #[cfg(feature = "cool")]
            Source::Cool(c) => &c.resolutions,
        }
    }
    pub fn chrom(&self, name: &str) -> Option<&Chromosome> {
        self.chromosomes().iter().find(|c| c.name == name)
    }
    pub fn band_contacts(&self, chrom: &str, res: i32, band_bins: u32) -> Result<Vec<Contact>> {
        match self {
            Source::Hic(h) => h.band_contacts(chrom, res, band_bins),
            #[cfg(feature = "cool")]
            Source::Cool(c) => c.band_contacts(chrom, res, band_bins),
        }
    }
    pub fn chrom_scan(&self, chrom: &str, res: i32) -> Result<(f64, f64)> {
        match self {
            Source::Hic(h) => h.chrom_scan(chrom, res),
            #[cfg(feature = "cool")]
            Source::Cool(c) => c.chrom_scan(chrom, res),
        }
    }
    pub fn norm_names(&self, res: i32) -> Result<Vec<String>> {
        match self {
            Source::Hic(h) => h.norm_names(res),
            #[cfg(feature = "cool")]
            Source::Cool(c) => c.norm_names(res),
        }
    }
    pub fn norm_vector(&self, chrom: &str, res: i32, name: &str) -> Result<Vec<f64>> {
        match self {
            Source::Hic(h) => h.norm_vector(chrom, res, name),
            #[cfg(feature = "cool")]
            Source::Cool(c) => c.norm_vector(chrom, res, name),
        }
    }
}

impl crate::vectors::NormSource for Source {
    fn base_norm(&self, chrom: &str, res: i32, name: &str) -> Option<Vec<f64>> {
        self.norm_vector(chrom, res, name).ok()
    }
}
