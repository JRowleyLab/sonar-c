//! Minimal reader for Juicer `.hic` files (versions 7, 8 and 9).
//!
//! Scope: intra-chromosomal `observed` counts at one resolution, restricted to a
//! band around the diagonal, plus normalization vectors read from the footer by
//! NAME. Reading norms by name is what lets a caller run on an arbitrary
//! normalization by NAME as stored in the file (`JUKEBOX`, `JB_E50`, ... —
//! pre-rename vectors keep their original labels) instead of the fixed
//! NONE/VC/VC_SQRT/KR set that juicer-derived tools hard-code.
//!
//! Inter-chromosomal maps and stored expected-value vectors are still skipped;
//! expected is computed from the band itself, which needs no format support and
//! matches what the caller actually wants (this map's own decay).
//!
//! Layout follows the reference implementation in aidenlab/straw (`C++/straw.cpp`).

use anyhow::{anyhow, bail, Context, Result};
use flate2::read::ZlibDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};

#[derive(Debug, Clone)]
pub struct Chromosome {
    pub index: i32,
    pub name: String,
    pub length: i64,
}

#[derive(Debug, Clone, Copy)]
struct IndexEntry {
    position: i64,
    size: i32,
}

/// One contact: bin indices (not bp) and a count.
#[derive(Debug, Clone, Copy)]
pub struct Contact {
    pub bin1: u32,
    pub bin2: u32,
    pub count: f32,
}

pub struct HicFile {
    path: String,
    pub version: i32,
    pub chromosomes: Vec<Chromosome>,
    pub resolutions: Vec<i32>,
    master_index_position: i64,
}

// ---------------------------------------------------------------------------
// little-endian primitive reads
// ---------------------------------------------------------------------------

fn rd_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}
fn rd_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn rd_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn rd_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
/// NUL-terminated string.
fn rd_cstr<R: Read>(r: &mut R) -> Result<String> {
    let mut out = Vec::new();
    let mut b = [0u8; 1];
    loop {
        r.read_exact(&mut b)?;
        if b[0] == 0 {
            break;
        }
        out.push(b[0]);
        if out.len() > 1 << 20 {
            bail!("unterminated string in .hic header");
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

impl HicFile {
    pub fn open(path: &str) -> Result<Self> {
        // Only the commands that go through `source::open` read coolers; anything
        // that lands here with one would otherwise fail on a missing file or on
        // "bad magic", neither of which says what is wrong.
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".cool") || lower.ends_with(".mcool") || lower.contains(".mcool::") {
            bail!("{path}: this command reads .hic only (.cool/.mcool are read by \
                   `sonar norm`, `sonar add-norm` and `sonar run`)");
        }
        let f = File::open(path).with_context(|| format!("opening {path}"))?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"HIC\0" {
            bail!("{path}: not a .hic file (bad magic)");
        }
        let version = rd_i32(&mut r)?;
        // v7 and v8 are identical in everything read here: the header layout,
        // the master index, the block records, and the footer's normalization
        // section. Only v9 differs (64-bit counts, f32 vectors, a different
        // intra block-numbering scheme), and that is handled explicitly below.
        // Verified by diffing norm vectors against hicstraw on a v7 file.
        if version < 7 {
            bail!("{path}: .hic version {version} is not supported (need 7, 8 or 9)");
        }
        let master_index_position = rd_i64(&mut r)?;
        let _genome_id = rd_cstr(&mut r)?;

        if version > 8 {
            let _nvi_position = rd_i64(&mut r)?;
            let _nvi_length = rd_i64(&mut r)?;
        }

        let n_attr = rd_i32(&mut r)?;
        for _ in 0..n_attr {
            let _k = rd_cstr(&mut r)?;
            let _v = rd_cstr(&mut r)?;
        }

        let n_chr = rd_i32(&mut r)?;
        let mut chromosomes = Vec::with_capacity(n_chr as usize);
        for i in 0..n_chr {
            let name = rd_cstr(&mut r)?;
            let length = if version > 8 {
                rd_i64(&mut r)?
            } else {
                rd_i32(&mut r)? as i64
            };
            chromosomes.push(Chromosome { index: i, name, length });
        }

        let n_bp_res = rd_i32(&mut r)?;
        let mut resolutions = Vec::with_capacity(n_bp_res as usize);
        for _ in 0..n_bp_res {
            resolutions.push(rd_i32(&mut r)?);
        }

        Ok(HicFile {
            path: path.to_string(),
            version,
            chromosomes,
            resolutions,
            master_index_position,
        })
    }

    pub fn chrom(&self, name: &str) -> Option<&Chromosome> {
        self.chromosomes.iter().find(|c| c.name == name)
    }

    /// Byte offset of the matrix record for the chr1_chr2 pair, from the master index.
    fn matrix_position(&self, c1: i32, c2: i32) -> Result<i64> {
        let f = File::open(&self.path)?;
        let mut r = BufReader::new(f);
        r.seek(SeekFrom::Start(self.master_index_position as u64))?;
        if self.version > 8 {
            let _n_bytes = rd_i64(&mut r)?;
        } else {
            let _n_bytes = rd_i32(&mut r)?;
        }
        let key = format!("{c1}_{c2}");
        let n_entries = rd_i32(&mut r)?;
        for _ in 0..n_entries {
            let k = rd_cstr(&mut r)?;
            let pos = rd_i64(&mut r)?;
            let _size = rd_i32(&mut r)?;
            if k == key {
                return Ok(pos);
            }
        }
        Err(anyhow!("no {key} matrix in {}", self.path))
    }

    /// Block index for one resolution, plus the block geometry needed to select
    /// which blocks touch the diagonal band.
    fn block_index(
        &self,
        matrix_pos: i64,
        resolution: i32,
    ) -> Result<(HashMap<i32, IndexEntry>, i32, i32)> {
        let f = File::open(&self.path)?;
        let mut r = BufReader::new(f);
        r.seek(SeekFrom::Start(matrix_pos as u64))?;
        let _c1 = rd_i32(&mut r)?;
        let _c2 = rd_i32(&mut r)?;
        let n_res = rd_i32(&mut r)?;

        for _ in 0..n_res {
            let unit = rd_cstr(&mut r)?;
            let _zoom_idx = rd_i32(&mut r)?;
            let _sum_counts = rd_f32(&mut r)?;
            let _occupied = rd_f32(&mut r)?;
            let _std_dev = rd_f32(&mut r)?;
            let _pct95 = rd_f32(&mut r)?;
            let bin_size = rd_i32(&mut r)?;
            let block_bin_count = rd_i32(&mut r)?;
            let block_column_count = rd_i32(&mut r)?;
            let n_blocks = rd_i32(&mut r)?;

            if unit == "BP" && bin_size == resolution {
                let mut map = HashMap::with_capacity(n_blocks as usize);
                for _ in 0..n_blocks {
                    let block_number = rd_i32(&mut r)?;
                    let position = rd_i64(&mut r)?;
                    let size = rd_i32(&mut r)?;
                    map.insert(block_number, IndexEntry { position, size });
                }
                return Ok((map, block_bin_count, block_column_count));
            }
            // Not this resolution: skip its block index (int + long + int each).
            r.seek(SeekFrom::Current(n_blocks as i64 * 16))?;
        }
        Err(anyhow!("resolution {resolution} not present in matrix"))
    }

    /// All intra-chromosomal contacts with |bin1 - bin2| <= `band_bins`.
    ///
    /// Blocks are pre-filtered by their geometry so off-diagonal blocks are never
    /// read or inflated: for v8 the block number is `row * columns + col` over a
    /// square grid, and for v9 intra it is `depth * columns + pad`, where depth is
    /// a log2 function of the distance from the diagonal.
    pub fn band_contacts(
        &self,
        chrom: &str,
        resolution: i32,
        band_bins: u32,
    ) -> Result<Vec<Contact>> {
        let c = self
            .chrom(chrom)
            .ok_or_else(|| anyhow!("chromosome {chrom} not in file"))?;
        let idx = c.index;
        let matrix_pos = self.matrix_position(idx, idx)?;
        let (blocks, block_bin_count, block_column_count) =
            self.block_index(matrix_pos, resolution)?;
        if block_bin_count <= 0 || block_column_count <= 0 {
            bail!("{chrom}: degenerate block geometry");
        }

        let wanted: Vec<(i32, IndexEntry)> = blocks
            .iter()
            .filter(|(bn, _)| {
                let bn = **bn;
                if self.version > 8 {
                    // v9 intra: blockNumber = depth * blockColumnCount + pad
                    let depth = bn / block_column_count;
                    let max_depth = ((1.0
                        + band_bins as f64 / std::f64::consts::SQRT_2 / block_bin_count as f64)
                        .log2())
                    .floor() as i32
                        + 1;
                    depth <= max_depth
                } else {
                    // v8: blockNumber = row * blockColumnCount + col
                    let row = bn / block_column_count;
                    let col = bn % block_column_count;
                    let span = (band_bins as i32 / block_bin_count) + 1;
                    (row - col).abs() <= span
                }
            })
            .map(|(bn, e)| (*bn, *e))
            .collect();
        // `blocks` is a HashMap, so its iteration order is randomised per PROCESS by
        // RandomState. Without this sort the contacts come back in a different order on
        // every run, and any order-dependent float accumulation downstream inherits it:
        // measured on GM12878 at 5 kb, two identical `--caller all` runs disagreed on one
        // HiCCUPS fdr_sum (1.848e-3 vs 1.833e-3) because the expectation sums, and hence a
        // histogram bin, landed differently. Sorting by block number makes reads reproducible.
        let mut wanted = wanted;
        wanted.sort_by_key(|(bn, _)| *bn);

        let mut file = File::open(&self.path)?;
        let mut out: Vec<Contact> = Vec::new();
        for (_bn, entry) in wanted {
            if entry.size <= 0 {
                continue;
            }
            file.seek(SeekFrom::Start(entry.position as u64))?;
            let mut compressed = vec![0u8; entry.size as usize];
            file.read_exact(&mut compressed)?;
            let mut raw = Vec::new();
            ZlibDecoder::new(&compressed[..]).read_to_end(&mut raw)?;
            decode_block(&raw, self.version, band_bins, &mut out)?;
        }
        Ok(out)
    }
}

impl HicFile {
    /// Total cis contacts of a chromosome (every pair counted once, the diagonal included),
    /// read from the coarsest zoom level — every zoom level of a .hic sums to the same total,
    /// and the coarsest is a few blocks. `total_contacts()` in jukebox_hic counts the same thing.
    /// Whole-chromosome scan at `resolution`: (total cis contacts counted once, and the
    /// `sample-noise` default expectation = mean over ALL lags with contacts of the per-lag
    /// mean count, the diagonal included). One pass over every block of the chromosome.
    pub fn chrom_scan(&self, chrom: &str, resolution: i32) -> Result<(f64, f64)> {
        let contacts = self.band_contacts(chrom, resolution, u32::MAX / 4)?;
        Ok(scan_stats(&contacts))
    }

    pub fn cis_total(&self, chrom: &str) -> Result<f64> {
        let coarsest = *self.resolutions.iter().max().ok_or_else(|| anyhow!("no BP resolutions"))?;
        let contacts = self.band_contacts(chrom, coarsest, u32::MAX / 4)?;
        Ok(contacts.iter().map(|c| c.count as f64).sum())
    }
}

/// (total contacts counted once, sample-noise default expectation = mean over ALL lags with
/// contacts of the per-lag mean count, diagonal included) for a whole-chromosome contact list.
pub fn scan_stats(contacts: &[Contact]) -> (f64, f64) {
    let total: f64 = contacts.iter().map(|c| c.count as f64).sum();
    let max_lag = contacts.iter().map(|c| (c.bin2 as i64 - c.bin1 as i64).unsigned_abs() as usize).max().unwrap_or(0);
    let mut sums = vec![0f64; max_lag + 1];
    let mut counts = vec![0u64; max_lag + 1];
    for c in contacts {
        let lag = (c.bin2 as i64 - c.bin1 as i64).unsigned_abs() as usize;
        sums[lag] += c.count as f64;
        counts[lag] += 1;
    }
    let (mut acc, mut n) = (0f64, 0usize);
    for k in 0..=max_lag { if counts[k] > 0 { acc += sums[k] / counts[k] as f64; n += 1; } }
    (total, if n > 0 { acc / n as f64 } else { 0.0 })
}

/// Decode one inflated block, keeping only contacts inside the diagonal band.
fn decode_block(raw: &[u8], version: i32, band_bins: u32, out: &mut Vec<Contact>) -> Result<()> {
    let mut r = std::io::Cursor::new(raw);
    let n_records = rd_i32(&mut r)? as usize;
    if n_records == 0 {
        return Ok(());
    }
    let bin_x_offset = rd_i32(&mut r)?;
    let bin_y_offset = rd_i32(&mut r)?;

    let mut one = [0u8; 1];
    r.read_exact(&mut one)?;
    let use_short = one[0] == 0; // counts stored as i16 (note: inverted, per straw)

    let (mut use_short_x, mut use_short_y) = (true, true);
    if version > 8 {
        r.read_exact(&mut one)?;
        use_short_x = one[0] == 0;
        r.read_exact(&mut one)?;
        use_short_y = one[0] == 0;
    }
    r.read_exact(&mut one)?;
    let block_type = one[0];

    let push = |bx: i32, by: i32, cnt: f32, out: &mut Vec<Contact>| {
        if bx < 0 || by < 0 {
            return;
        }
        if (bx - by).unsigned_abs() <= band_bins {
            out.push(Contact { bin1: bx as u32, bin2: by as u32, count: cnt });
        }
    };

    match block_type {
        1 => {
            // list-of-rows representation
            let row_count = if use_short_y { rd_i16(&mut r)? as i32 } else { rd_i32(&mut r)? };
            for _ in 0..row_count {
                let by = bin_y_offset
                    + if use_short_y { rd_i16(&mut r)? as i32 } else { rd_i32(&mut r)? };
                let col_count =
                    if use_short_x { rd_i16(&mut r)? as i32 } else { rd_i32(&mut r)? };
                for _ in 0..col_count {
                    let bx = bin_x_offset
                        + if use_short_x { rd_i16(&mut r)? as i32 } else { rd_i32(&mut r)? };
                    let cnt = if use_short {
                        rd_i16(&mut r)? as f32
                    } else {
                        rd_f32(&mut r)?
                    };
                    push(bx, by, cnt, out);
                }
            }
        }
        2 => {
            // dense representation
            let n_pts = rd_i32(&mut r)?;
            let w = rd_i16(&mut r)? as i32;
            if w <= 0 {
                bail!("dense block with non-positive width");
            }
            for i in 0..n_pts {
                let row = i / w;
                let col = i - row * w;
                let bx = bin_x_offset + col;
                let by = bin_y_offset + row;
                if use_short {
                    let c = rd_i16(&mut r)?;
                    if c != -32768 {
                        push(bx, by, c as f32, out);
                    }
                } else {
                    let c = rd_f32(&mut r)?;
                    if !c.is_nan() {
                        push(bx, by, c, out);
                    }
                }
            }
        }
        other => bail!("unknown block representation {other}"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// normalization vectors, read from the footer by name
// ---------------------------------------------------------------------------

/// One entry of the footer's normalization-vector index.
#[derive(Debug, Clone)]
pub struct NormEntry {
    pub kind: String,
    pub chrom_index: i32,
    pub unit: String,
    pub bin_size: i32,
    pub position: i64,
    pub n_bytes: i64,
}

impl HicFile {
    /// Read `n` stored floating-point values: f64 in v8, f32 in v9.
    fn rd_vals<R: Read>(&self, r: &mut R, n: usize) -> Result<Vec<f64>> {
        let mut v = Vec::with_capacity(n);
        if self.version > 8 {
            for _ in 0..n {
                v.push(rd_f32(r)? as f64);
            }
        } else {
            for _ in 0..n {
                let mut b = [0u8; 8];
                r.read_exact(&mut b)?;
                v.push(f64::from_le_bytes(b));
            }
        }
        Ok(v)
    }

    fn rd_count<R: Read>(&self, r: &mut R) -> Result<i64> {
        Ok(if self.version > 8 { rd_i64(r)? } else { rd_i32(r)? as i64 })
    }

    /// Walk the footer past the master index and the expected-value sections to
    /// the normalization-vector index.
    fn norm_index(&self) -> Result<Vec<NormEntry>> {
        let f = File::open(&self.path)?;
        let mut r = BufReader::new(f);
        r.seek(SeekFrom::Start(self.master_index_position as u64))?;
        if self.version > 8 {
            let _n_bytes = rd_i64(&mut r)?;
        } else {
            let _n_bytes = rd_i32(&mut r)?;
        }
        // master index
        let n_entries = rd_i32(&mut r)?;
        for _ in 0..n_entries {
            let _k = rd_cstr(&mut r)?;
            let _pos = rd_i64(&mut r)?;
            let _size = rd_i32(&mut r)?;
        }
        // expected value vectors
        let n_ev = rd_i32(&mut r)?;
        for _ in 0..n_ev {
            let _unit = rd_cstr(&mut r)?;
            let _bin = rd_i32(&mut r)?;
            let n = self.rd_count(&mut r)? as usize;
            self.rd_vals(&mut r, n)?;
            let n_sf = rd_i32(&mut r)?;
            for _ in 0..n_sf {
                let _ci = rd_i32(&mut r)?;
                self.rd_vals(&mut r, 1)?;
            }
        }
        // normalized expected value vectors
        let n_nev = rd_i32(&mut r)?;
        for _ in 0..n_nev {
            let _kind = rd_cstr(&mut r)?;
            let _unit = rd_cstr(&mut r)?;
            let _bin = rd_i32(&mut r)?;
            let n = self.rd_count(&mut r)? as usize;
            self.rd_vals(&mut r, n)?;
            let n_sf = rd_i32(&mut r)?;
            for _ in 0..n_sf {
                let _ci = rd_i32(&mut r)?;
                self.rd_vals(&mut r, 1)?;
            }
        }
        // the index we actually want
        let n_nv = rd_i32(&mut r)?;
        let mut out = Vec::with_capacity(n_nv.max(0) as usize);
        for _ in 0..n_nv {
            let kind = rd_cstr(&mut r)?;
            let chrom_index = rd_i32(&mut r)?;
            let unit = rd_cstr(&mut r)?;
            let bin_size = rd_i32(&mut r)?;
            let position = rd_i64(&mut r)?;
            let n_bytes = if self.version > 8 { rd_i64(&mut r)? } else { rd_i32(&mut r)? as i64 };
            out.push(NormEntry { kind, chrom_index, unit, bin_size, position, n_bytes });
        }
        Ok(out)
    }

    /// Normalization names available at `resolution`, in file order.
    ///
    /// This is the capability juicer-derived callers lack: they accept only
    /// NONE/VC/VC_SQRT/KR, so a custom normalization has to be smuggled in under
    /// one of those names.
    pub fn norm_names(&self, resolution: i32) -> Result<Vec<String>> {
        let mut seen = Vec::new();
        for e in self.norm_index()? {
            if e.unit == "BP" && e.bin_size == resolution && !seen.contains(&e.kind) {
                seen.push(e.kind.clone());
            }
        }
        Ok(seen)
    }

    /// The normalization vector for one chromosome, by name. Entries are per bin;
    /// non-finite or non-positive values mark unusable bins.
    pub fn norm_vector(&self, chrom: &str, resolution: i32, name: &str) -> Result<Vec<f64>> {
        let c = self
            .chrom(chrom)
            .ok_or_else(|| anyhow!("chromosome {chrom} not in file"))?;
        // NONE = raw counts: unit weights, sized like a real vector so every caller's bounds
        // checks behave identically. A .hic never stores this, so it must be synthesised here.
        if name == "NONE" {
            return Ok(vec![1.0; (c.length / resolution as i64 + 2) as usize]);
        }
        let entry = self
            .norm_index()?
            .into_iter()
            .find(|e| e.kind == name && e.chrom_index == c.index
                      && e.unit == "BP" && e.bin_size == resolution)
            .ok_or_else(|| {
                anyhow!("no '{name}' normalization for {chrom} at {resolution} bp \
(available: {:?})", self.norm_names(resolution).unwrap_or_default())
            })?;
        let f = File::open(&self.path)?;
        let mut r = BufReader::new(f);
        r.seek(SeekFrom::Start(entry.position as u64))?;
        let n = self.rd_count(&mut r)? as usize;
        if n > (1 << 28) {
            bail!("{chrom}: implausible normalization vector length {n}");
        }
        let v = self.rd_vals(&mut r, n)?;
        // A missing norm can come back as garbage rather than an error (denormal
        // doubles were observed on chrY of a female line), so validate here.
        let finite = v.iter().filter(|x| x.is_finite() && **x > 0.0).count();
        if finite * 100 < n {
            bail!("{chrom}: '{name}' vector is {finite}/{n} usable — refusing it as garbage");
        }
        Ok(v)
    }
}
