//! A faithful port of Mustache (Roayaei Ardakany et al., Genome Biology 2020).
//!
//! Ported from the reference Python implementation (`mustache/mustache.py`,
//! the `mustache()` and `normalize_sparse()` functions). The goal is call-level
//! concordance with the reference, so the quirks are reproduced deliberately
//! and each one is marked `QUIRK:` below. Where behaviour is genuinely
//! ambiguous (numpy negative-index slicing at matrix edges) the divergence is
//! marked `DIVERGENCE:` and clamped instead.
//!
//! Pipeline, per chromosome:
//!   1. read KR-normalized contacts within the distance band
//!   2. per-diagonal local z-score normalisation (`normalize_sparse`)
//!   3. split into overlapping square blocks
//!   4. per block: Difference-of-Gaussian scale space, keep pixels that are a
//!      3x3 local maximum in their own scale and beat both neighbouring scales
//!   5. p-value from an exponential fit to |DoG|, BH across all candidates
//!   6. sparsity and diagonal-enrichment filters, then connected-component
//!      merging keeping the most significant pixel per component

use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct Params {
    pub sigma0: f64,
    /// sub-scales per octave (reference calls this `s`, default 10)
    pub s: usize,
    pub octaves: usize,
    /// q-value threshold (reference `-pt`, default 0.1)
    pub pt: f64,
    /// sparsity threshold (reference `-st`, default 0.88)
    pub st: f64,
    /// max anchor separation, in bins
    pub distance_px: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params { sigma0: 1.6, s: 10, octaves: 2, pt: 0.1, st: 0.88, distance_px: 500 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Loop {
    pub bin1: usize,
    pub bin2: usize,
    pub q: f64,
    pub scale: f64,
}

// ---------------------------------------------------------------- primitives

/// 1-D Gaussian kernel matching `scipy.ndimage.gaussian_filter`.
///
/// The reference picks `truncate` so that the radius is always `ceil(2*sigma)`:
/// with `w = 2*ceil(2*sigma)+1` and `t = ((w-1)/2 - 0.5)/sigma`, scipy's
/// `radius = int(t*sigma + 0.5)` collapses to `(w-1)/2`.
fn gauss_kernel(sigma: f64) -> Vec<f64> {
    let r = (2.0 * sigma).ceil() as isize;
    let mut k = Vec::with_capacity((2 * r + 1) as usize);
    let mut sum = 0.0;
    for i in -r..=r {
        let e = (-(i as f64 * i as f64) / (2.0 * sigma * sigma)).exp();
        k.push(e);
        sum += e;
    }
    for x in k.iter_mut() {
        *x /= sum;
    }
    k
}

/// scipy's default `mode='reflect'`: (d c b a | a b c d | d c b a).
#[inline]
fn reflect(i: isize, n: isize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * n;
    let mut m = i % period;
    if m < 0 {
        m += period;
    }
    // indices [0, n) map through; [n, 2n) mirror back with the edge duplicated
    (if m >= n { period - m - 1 } else { m }) as usize
}

/// Separable 2-D Gaussian with reflect edges, matching scipy.
/// Column span of interest for row `y`, as an inclusive-exclusive pair clipped to the image.
/// `band = (lo, hi)` means row `y` only needs columns `y+lo ..= y+hi`.
#[inline]
fn band_span(y: usize, w: usize, band: Option<(isize, isize)>, pad: isize) -> (usize, usize) {
    match band {
        None => (0, w),
        Some((lo, hi)) => {
            let a = (y as isize + lo - pad).max(0).min(w as isize) as usize;
            let b = (y as isize + hi + pad + 1).max(0).min(w as isize) as usize;
            (a, b.max(a))
        }
    }
}

fn gaussian_filter(src: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    gaussian_filter_band(src, w, h, sigma, None)
}

/// Separable Gaussian, matching `scipy.ndimage.gaussian_filter` with reflect boundaries.
///
/// `band` restricts the OUTPUT to a diagonal stripe: `Some((lo, hi))` computes only
/// columns `y+lo ..= y+hi` of each row `y`, leaving the rest zero. mustache only ever
/// reads values inside `4 <= j-i <= distance_px` (contacts are pre-filtered to that range
/// by `band_contacts`, so no candidate exists outside it), and in a 2000-wide block with
/// distance_px = 900 that stripe is under half the area. Values the algorithm reads are
/// bit-identical to the full computation; values outside the stripe are not computed.
/// The intermediate pass is widened by the kernel radius so the column pass always has
/// the rows it needs.
///
/// Both passes accumulate over the kernel in the SAME order as the straightforward
/// y/x/j triple loop (j ascending, one output element at a time), so the arithmetic is
/// bit-identical -- only the access pattern and the bounds handling change. `reflect` is
/// hoisted out of the interior, where the tap is a plain contiguous offset, and the column
/// pass walks rows instead of striding w elements per tap (at w = 2000 that stride was
/// 16 KB, i.e. a cache miss per multiply-add).
fn gaussian_filter_band(src: &[f64], w: usize, h: usize, sigma: f64,
                        band: Option<(isize, isize)>) -> Vec<f64> {
    let k = gauss_kernel(sigma);
    let r = (k.len() / 2) as isize;
    let (wi, hi) = (w as isize, h as isize);

    let mut tmp = vec![0.0f64; w * h];
    for y in 0..h {
        let row = y * w;
        // widened by r: the column pass at row y reads tmp rows y-r ..= y+r at the same
        // column, and those rows' own spans are shifted by up to r relative to this one
        let (xa, xb) = band_span(y, w, band, r);
        if xa >= xb { continue; }
        let dst = &mut tmp[row + xa..row + xb];
        for (j, &kv) in k.iter().enumerate() {
            let sh = j as isize - r;
            let lo = ((-sh).max(xa as isize)).min(xb as isize) as usize;
            let hi_ = ((wi - sh).max(xa as isize)).min(xb as isize) as usize;
            for x in xa..lo {
                dst[x - xa] += kv * src[row + reflect(x as isize + sh, wi)];
            }
            let base = row.wrapping_add_signed(sh);
            for x in lo..hi_ {
                dst[x - xa] += kv * src[base + x];
            }
            for x in hi_..xb {
                dst[x - xa] += kv * src[row + reflect(x as isize + sh, wi)];
            }
        }
    }

    let mut out = vec![0.0f64; w * h];
    for y in 0..h {
        let (xa, xb) = band_span(y, w, band, 0);
        if xa >= xb { continue; }
        let (dst, _) = out[y * w + xa..].split_at_mut(xb - xa);
        for (j, &kv) in k.iter().enumerate() {
            let yy = reflect(y as isize + j as isize - r, hi);
            let srow = &tmp[yy * w + xa..yy * w + xb];
            for x in 0..(xb - xa) {
                dst[x] += kv * srow[x];
            }
        }
    }
    out
}

/// `scipy.ndimage.maximum_filter(footprint=ones((3,3)), mode='constant')`,
/// i.e. cval = 0.0 outside the array.
fn max_filter3(src: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = f64::NEG_INFINITY;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let yy = y as isize + dy;
                    let xx = x as isize + dx;
                    let v = if yy < 0 || xx < 0 || yy >= h as isize || xx >= w as isize {
                        0.0 // mode='constant', cval=0
                    } else {
                        src[yy as usize * w + xx as usize]
                    };
                    if v > m {
                        m = v;
                    }
                }
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// `scipy.stats.expon.fit`: MLE with a free location, loc = min, scale = mean-loc.
fn expon_fit(v: &[f64]) -> (f64, f64) {
    let loc = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let scale = mean - loc;
    (loc, if scale > 0.0 { scale } else { f64::MIN_POSITIVE })
}

/// Survival function of the exponential, i.e. `1 - expon.cdf`.
#[inline]
fn expon_sf(x: f64, loc: f64, scale: f64) -> f64 {
    if x < loc {
        1.0
    } else {
        (-(x - loc) / scale).exp()
    }
}

/// Benjamini-Hochberg adjusted p-values, matching
/// `statsmodels.multipletests(method='fdr_bh')`.
fn bh_adjust(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut q = vec![0.0f64; n];
    let mut running = f64::INFINITY;
    // walk from the largest p downwards, enforcing monotonicity
    for rank in (0..n).rev() {
        let i = idx[rank];
        let val = p[i] * n as f64 / (rank + 1) as f64;
        running = running.min(val);
        q[i] = running.min(1.0);
    }
    q
}

/// Sliding-window sum matching `np.convolve(a, ones(k), mode='same')`:
/// output i covers a[i - (k-1) + (k-1)/2 ..= i + (k-1)/2].
fn conv_same_ones(a: &[f64], k: usize) -> Vec<f64> {
    let n = a.len();
    let mut pre = vec![0.0f64; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i] + a[i];
    }
    let off = (k - 1) / 2;
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let hi = (i + off + 1).min(n);
        let lo_i = i as isize + off as isize - k as isize + 1;
        let lo = lo_i.max(0) as usize;
        out[i] = if lo < hi { pre[hi] - pre[lo] } else { 0.0 };
    }
    out
}

// -------------------------------------------------------------- normalisation

/// Per-diagonal local z-score, a direct port of `normalize_sparse`.
///
/// Values are modified in place. `x`, `y` are bin indices, `n` the bin count.
pub fn normalize_sparse(x: &[u32], y: &[u32], v: &mut [f64], n: usize, res: u32, distance_px: usize) {
    let filter_size = (2_000_000 / res).max(1) as usize;
    // bucket record indices by diagonal so each diagonal is one pass
    let mut by_d: Vec<Vec<usize>> = vec![Vec::new(); distance_px + 2];
    for (i, (&a, &b)) in x.iter().zip(y.iter()).enumerate() {
        let d = (b as i64 - a as i64).unsigned_abs() as usize;
        if d < by_d.len() {
            by_d[d].push(i);
        }
    }
    for (d, idxs) in by_d.iter().enumerate() {
        if idxs.is_empty() || n <= d {
            continue;
        }
        let len = n - d;
        let mut vals = vec![0.0f64; len];
        for &i in idxs {
            let xi = x[i] as usize;
            if xi < len {
                vals[xi] = v[i] + 0.001; // QUIRK: +0.001 keeps true zeros distinguishable
            }
        }
        let cnt = idxs.len() as f64;
        let mean = idxs.iter().map(|&i| v[i]).sum::<f64>() / cnt;
        let var = idxs.iter().map(|&i| (v[i] - mean).powi(2)).sum::<f64>() / cnt;
        let std = var.sqrt();
        let (mean, std) = (if mean.is_nan() { 0.0 } else { mean }, if std.is_nan() { 1.0 } else { std });
        let std2 = std * std;

        let nzmask: Vec<f64> = vals.iter().map(|&z| if z != 0.0 { 1.0 } else { 0.0 }).collect();
        let sq: Vec<f64> = vals.iter().map(|z| z * z).collect();
        let counts = conv_same_ones(&nzmask, filter_size);
        let s1 = conv_same_ones(&vals, filter_size);
        let s2 = conv_same_ones(&sq, filter_size);

        let mut local_mean = vec![0.0f64; len];
        let mut local_std = vec![0.0f64; len];
        for i in 0..len {
            let c = counts[i];
            let mut lv = if c > 1.0 { (s2[i] - s1[i] * s1[i] / c) / (c - 1.0) } else { f64::NAN };
            let mut lm = if c > 0.0 { s1[i] / c } else { f64::NAN };
            if !lv.is_finite() {
                lv = std2;
            }
            if c < 30.0 {
                lm = mean;
                lv = std2;
            }
            if !lm.is_finite() {
                lm = mean;
            }
            local_mean[i] = lm;
            local_std[i] = lv.max(0.0).sqrt();
        }
        // QUIRK: the log base is 30, and the scaling uses the GLOBAL diagonal mean
        let boost = 1.0 + (1.0 + mean).ln() / 30f64.ln();
        for &i in idxs {
            let xi = x[i] as usize;
            if xi >= len {
                continue;
            }
            let mut z = (vals[xi] - local_mean[xi]) / local_std[xi];
            if !z.is_finite() {
                z = 0.0;
            }
            v[i] = z * boost;
        }
    }
}

// ------------------------------------------------------------------ detection

/// Run the scale-space detector on one dense block.
///
/// `c` is `n x n` row-major and is modified in place (the reference masks the
/// near-diagonal and far-distance regions by writing the constant 2 into them).
/// `start` is the block's bin offset, added to the returned coordinates.
pub fn call_block(c: &mut [f64], n: usize, start: usize, p: &Params) -> Vec<Loop> {
    // nz: nonzero AND at least 4 bins off the diagonal
    let mut nz = vec![false; n * n];
    let mut nnz = 0usize;
    for i in 0..n {
        for j in 0..n {
            if j >= i + 4 && c[i * n + j] != 0.0 {
                nz[i * n + j] = true;
                nnz += 1;
            }
        }
    }
    if nnz < 50 {
        return Vec::new();
    }
    // QUIRK: tril_indices_from(c, 4) includes j - i <= 4, so the j == i+4
    // diagonal is both inside `nz` and overwritten with 2 here. Reproduced.
    for i in 0..n {
        for j in 0..n {
            let dj = j as isize - i as isize;
            if dj <= 4 || dj >= (p.distance_px + 1) as isize {
                c[i * n + j] = 2.0;
            }
        }
    }

    let nz_idx: Vec<usize> = (0..n * n).filter(|&i| nz[i]).collect();
    let m = nz_idx.len();
    let mut p_all = vec![2.0f64; m];
    let mut scales = vec![1.0f64; m];
    let mut v_all = vec![0.0f64; m];

    // Outputs are only ever read at nz pixels (4 <= j-i <= distance_px) and at their 3x3
    // neighbours, which reach j-i +-2. A margin of 4 covers that with room to spare.
    let bnd = Some((0isize, p.distance_px as isize + 4));

    let s = p.s;
    for oi in 0..p.octaves {
        let o = p.sigma0 * (2f64).powi(oi as i32);

        // NOT built incrementally. Chaining G(sqrt(sig_i^2 - sig_{i-1}^2)) from the previous
        // level needs 2.1x fewer kernel taps, but measured on GM12878 5 kb it produced 82,948
        // calls against this build's 42,859 (Jaccard 0.15) and was SLOWER, 209s vs 146s.
        // gauss_kernel truncates at radius 2*sigma, so chaining eleven truncated kernels drifts
        // the effective scale; and each level must then carry the margin every later blur will
        // consume, which widens the band back out and cancels the saving. Filter from `c`.
        let gp = gaussian_filter_band(c, n, n, o, bnd);
        let sig2 = o * (2f64).powf(1.0 / s as f64);
        let gc0 = gaussian_filter_band(c, n, n, sig2, bnd);
        let mut lp: Vec<f64> = gp.iter().zip(&gc0).map(|(a, b)| a - b).collect();

        let sig3 = o * (2f64).powf(2.0 / s as f64);
        let mut gn = gaussian_filter_band(c, n, n, sig3, bnd);
        let mut lc: Vec<f64> = gc0.iter().zip(&gn).map(|(a, b)| a - b).collect();

        let mut loc_max_p = max_filter3(&lp, n, n);
        let mut loc_max_c = max_filter3(&lc, n, n);

        for i in 3..=(s + 1) {
            let gc = gn;
            let sig = o * (2f64).powf(i as f64 / s as f64);
            gn = gaussian_filter_band(c, n, n, sig, bnd);
            let ln: Vec<f64> = gc.iter().zip(&gn).map(|(a, b)| a - b).collect();

            // exponential fit on |Lc| over nz pixels
            let abs_lc: Vec<f64> = nz_idx.iter().map(|&q| lc[q].abs()).collect();
            let (loc, scale) = expon_fit(&abs_lc);
            let loc_max_n = max_filter3(&ln, n, n);

            // scale recorded is the sigma of the CURRENT Gaussian, o*2^((i-1)/s)
            let this_scale = o * (2f64).powf((i - 1) as f64 / s as f64);

            for (k, &q) in nz_idx.iter().enumerate() {
                let lcq = lc[q];
                if lcq > v_all[k]
                    && lcq == loc_max_c[q]
                    && (lp[q] == loc_max_p[q] || ln[q] == loc_max_n[q])
                    && lcq > loc_max_p[q]
                    && lcq > loc_max_n[q]
                {
                    v_all[k] = lcq;
                    scales[k] = this_scale;
                    p_all[k] = expon_sf(abs_lc[k], loc, scale);
                }
            }
            lp = lc;
            lc = ln;
            loc_max_p = loc_max_c;
            loc_max_c = loc_max_n;
        }
    }

    // QUIRK: the reference tests `len(pFound) < 10000`, which is the number of
    // nz pixels, not the number of candidates found. Reproduced verbatim.
    if m < 10000 {
        return Vec::new();
    }
    let found: Vec<usize> = (0..m).filter(|&k| p_all[k] != 2.0).collect();
    if found.is_empty() {
        return Vec::new();
    }
    let sub: Vec<f64> = found.iter().map(|&k| p_all[k]).collect();
    let q = bh_adjust(&sub);
    for (j, &k) in found.iter().enumerate() {
        p_all[k] = q[j];
    }

    // scatter q-values and scales back onto full matrices (default 1.0)
    let mut qm = vec![1.0f64; n * n];
    let mut sm = vec![1.0f64; n * n];
    for (k, &idx) in nz_idx.iter().enumerate() {
        qm[idx] = p_all[k];
        sm[idx] = scales[k];
    }

    let mut cand: Vec<usize> = (0..n * n).filter(|&i| qm[i] < p.pt).collect();
    cand.sort_by(|&a, &b| qm[a].partial_cmp(&qm[b]).unwrap_or(std::cmp::Ordering::Equal));

    // sparsity filter
    let area_frac = |cx: usize, cy: usize, rad: usize| -> f64 {
        // DIVERGENCE: numpy would wrap negative slice bounds; we clamp.
        let x0 = cx.saturating_sub(rad);
        let x1 = (cx + rad + 1).min(n);
        let y0 = cy.saturating_sub(rad);
        let y1 = (cy + rad + 1).min(n);
        let mut hit = 0usize;
        for i in x0..x1 {
            for j in y0..y1 {
                if nz[i * n + j] {
                    hit += 1;
                }
            }
        }
        hit as f64 / ((2 * rad + 1) * (2 * rad + 1)) as f64
    };

    let mut kept: Vec<usize> = Vec::new();
    for &idx in &cand {
        let (cx, cy) = (idx / n, idx % n);
        if cx == 0 {
            continue; // QUIRK: reference seeds `nonsparse = x != 0`
        }
        let rad = sm[idx].ceil() as usize;
        if area_frac(cx, cy, rad) < p.st || area_frac(cx, cy, 2 * rad) < 0.6 {
            continue;
        }
        kept.push(idx);
    }
    if kept.is_empty() {
        return Vec::new();
    }

    // diagonal-mean filter: value must exceed twice the nonzero mean of its diagonal
    let mut diag_sum = vec![0.0f64; n];
    let mut diag_cnt = vec![0.0f64; n];
    for i in 0..n {
        for j in i..n {
            let val = c[i * n + j];
            if val != 0.0 {
                let d = j - i;
                diag_sum[d] += val;
                diag_cnt[d] += 1.0;
            }
        }
    }
    let kept: Vec<usize> = kept
        .into_iter()
        .filter(|&idx| {
            let (cx, cy) = (idx / n, idx % n);
            let d = cy.saturating_sub(cx);
            if diag_cnt[d] == 0.0 {
                return false;
            }
            c[idx] > 2.0 * (diag_sum[d] / diag_cnt[d])
        })
        .collect();
    if kept.is_empty() {
        return Vec::new();
    }

    // connected components over the kept pixels plus their 8-neighbourhood,
    // keeping the most significant pixel in each component
    let keptset: std::collections::HashSet<usize> = kept.iter().cloned().collect();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for &seed in &kept {
        if seen.contains(&seed) {
            continue;
        }
        let mut stack = vec![seed];
        let mut comp = Vec::new();
        seen.insert(seed);
        while let Some(cur) = stack.pop() {
            comp.push(cur);
            let (cx, cy) = (cur / n, cur % n);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= n as isize || ny >= n as isize {
                        continue;
                    }
                    let ni = nx as usize * n + ny as usize;
                    if keptset.contains(&ni) && seen.insert(ni) {
                        stack.push(ni);
                    }
                }
            }
        }
        let best = comp
            .iter()
            .cloned()
            .min_by(|&a, &b| qm[a].partial_cmp(&qm[b]).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        out.push(Loop {
            bin1: best / n + start,
            bin2: best % n + start,
            q: qm[best],
            scale: sm[best],
        });
    }
    out
}

/// Run Mustache across one chromosome, chunking exactly as the reference does.
pub fn call_chrom(x: &[u32], y: &[u32], v: &[f64], nbins: usize, p: &Params) -> Vec<Loop> {
    if x.is_empty() {
        return Vec::new();
    }
    let n = nbins;
    let chunk = (2 * p.distance_px).max(2000);
    let overlap = p.distance_px;

    let (starts, ends) = if n <= chunk {
        (vec![0usize], vec![n])
    } else {
        let mut st = vec![0usize];
        let mut en = vec![chunk];
        while *en.last().unwrap() < n {
            st.push(en.last().unwrap() - overlap);
            en.push(st.last().unwrap() + chunk);
        }
        let last = en.len() - 1;
        en[last] = n;
        st[last] = n.saturating_sub(chunk);
        (st, en)
    };

    let blocks: Vec<(usize, usize, usize)> = (0..starts.len())
        .map(|i| {
            let mask = if i == 0 {
                0 // reference uses -1; nothing is masked in the first block
            } else if i == starts.len() - 1 {
                ends[i - 1] - starts[i]
            } else {
                overlap
            };
            (starts[i], ends[i], mask)
        })
        .collect();

    // Contacts sorted by first anchor once, so each block scans only its own x-range instead of
    // re-scanning every contact on the chromosome (was O(blocks x contacts); chr1 at 5 kb is
    // ~45 blocks over tens of millions of contacts). Purely an indexing change: the same cells
    // receive the same values, so the dense block is bit-identical.
    let mut order: Vec<u32> = (0..x.len() as u32).collect();
    order.sort_unstable_by_key(|&k| x[k as usize]);
    let xs: Vec<u32> = order.iter().map(|&k| x[k as usize]).collect();

    blocks
        .par_iter()
        .flat_map(|&(s, _e, mask)| {
            let mut c = vec![0.0f64; chunk * chunk];
            let lo = xs.partition_point(|&a| (a as usize) < s);
            let hi = xs.partition_point(|&a| (a as usize) < s + chunk);
            for &ki in &order[lo..hi] {
                let k = ki as usize;
                let (a, b) = (x[k] as usize, y[k] as usize);
                if b >= s && b < s + chunk {
                    c[(a - s) * chunk + (b - s)] = v[k];
                }
            }
            let found = call_block(&mut c, chunk, s, p);
            found
                .into_iter()
                .filter(|l| l.bin1 >= s + mask || l.bin2 >= s + mask)
                .collect::<Vec<_>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_matches_scipy_convention() {
        // scipy 'reflect': (d c b a | a b c d | d c b a)
        let n = 4;
        assert_eq!(reflect(-1, n), 0);
        assert_eq!(reflect(-2, n), 1);
        assert_eq!(reflect(4, n), 3);
        assert_eq!(reflect(5, n), 2);
        assert_eq!(reflect(2, n), 2);
    }

    #[test]
    fn gauss_radius_is_two_sigma() {
        // the reference's truncate algebra always yields radius = ceil(2*sigma)
        for &s in &[1.6f64, 2.0, 3.2, 6.4] {
            assert_eq!(gauss_kernel(s).len(), 2 * (2.0 * s).ceil() as usize + 1);
        }
        let k = gauss_kernel(1.6);
        assert!((k.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn conv_same_matches_numpy_offsets() {
        // np.convolve([1,2,3,4], ones(3), 'same') == [3, 6, 9, 7]
        let got = conv_same_ones(&[1.0, 2.0, 3.0, 4.0], 3);
        assert_eq!(got, vec![3.0, 6.0, 9.0, 7.0]);
    }

    #[test]
    fn bh_matches_statsmodels() {
        // multipletests([0.01,0.02,0.03,0.04], method='fdr_bh')[1]
        let q = bh_adjust(&[0.01, 0.02, 0.03, 0.04]);
        let want = [0.04, 0.04, 0.04, 0.04];
        for (a, b) in q.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-12, "{q:?}");
        }
    }

    #[test]
    fn expon_fit_is_min_and_mean_offset() {
        let (loc, scale) = expon_fit(&[1.0, 2.0, 3.0, 6.0]);
        assert!((loc - 1.0).abs() < 1e-12);
        assert!((scale - 2.0).abs() < 1e-12); // mean 3.0 - loc 1.0
        assert!((expon_sf(1.0, loc, scale) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn max_filter_uses_zero_outside() {
        // borders pull in cval=0.0; the interior pixel sees only real values
        let src = vec![-5.0; 9];
        let got = max_filter3(&src, 3, 3);
        assert_eq!(got[4], -5.0, "interior window is fully inside the array");
        assert_eq!(got[0], 0.0, "corner window reaches outside, where cval=0");
        assert_eq!(got[1], 0.0, "edge window reaches outside too");
    }
}

/// Cross-validation against values produced by the reference Python stack.
/// Run with `cargo test --release -- --ignored scipy_parity` after generating
/// /tmp/mvalid/ref.json (see analysis/figures/validate_mustache.py).
#[cfg(test)]
mod scipy_parity {
    use super::*;
    use std::fs;

    fn jget(s: &str, key: &str) -> Vec<f64> {
        // minimal JSON array extraction: find "key": [ ... ]
        let pat = format!("\"{key}\":");
        let i = s.find(&pat).unwrap_or_else(|| panic!("missing {key}")) + pat.len();
        let rest = &s[i..];
        let a = rest.find('[').unwrap();
        let b = rest.find(']').unwrap();
        rest[a + 1..b]
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| t.trim().parse::<f64>().unwrap())
            .collect()
    }

    #[test]
    #[ignore]
    fn scipy_parity() {
        let s = fs::read_to_string("/tmp/mvalid/ref.json").expect("run ref.py first");
        let n = jget(&s, "_n")[0] as usize;
        let a = jget(&s, "_a");

        for sig in [1.6f64, 1.6 * (2f64).powf(0.1), 3.2, 6.4] {
            let want = jget(&s, &format!("gauss_{sig:.4}"));
            let got = gaussian_filter(&a, n, n, sig);
            let err = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(err < 1e-9, "gaussian sigma={sig}: max abs err {err:e}");
        }

        let want = jget(&s, "maxf");
        let got = max_filter3(&a, n, n);
        let err = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        assert!(err < 1e-12, "maximum_filter: max abs err {err:e}");

        let v = jget(&s, "_v");
        let (loc, scale) = expon_fit(&v);
        let ef = jget(&s, "efit");
        assert!((loc - ef[0]).abs() < 1e-12 && (scale - ef[1]).abs() < 1e-12, "expon.fit");
        let want = jget(&s, "esf");
        for (k, w) in want.iter().enumerate() {
            assert!((expon_sf(v[k], loc, scale) - w).abs() < 1e-12, "expon sf at {k}");
        }

        let p = jget(&s, "_p");
        let want = jget(&s, "bh");
        let got = bh_adjust(&p);
        let err = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        assert!(err < 1e-12, "BH: max abs err {err:e}");
    }
}

/// Per-chromosome driver, shared by `jbmustache` and the unified caller.
pub fn run_chrom(
    f: &crate::hic::HicFile,
    chrom: &str,
    res: i32,
    norm: &str,
    p: &Params,
) -> anyhow::Result<Vec<Loop>> {
    // SONAR_MUSTACHE_TIMING=1 breaks the phase down; the Gaussian is only one of them
    let dbg = std::env::var("SONAR_MUSTACHE_TIMING").is_ok();
    let t_all = std::time::Instant::now();
    let nv = f.norm_vector(chrom, res, norm)?;
    let t_read = std::time::Instant::now();
    let contacts = f.band_contacts(chrom, res, p.distance_px as u32)?;
    let d_read = t_read.elapsed().as_secs_f64();
    if contacts.is_empty() {
        return Ok(Vec::new());
    }
    let (mut xs, mut ys, mut vs) = (Vec::new(), Vec::new(), Vec::new());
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
        if !v.is_finite() || v == 0.0 {
            continue;
        }
        xs.push(c.bin1);
        ys.push(c.bin2);
        vs.push(v);
    }
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    let nbins = *xs.iter().chain(ys.iter()).max().unwrap() as usize + 1;
    let t_norm = std::time::Instant::now();
    normalize_sparse(&xs, &ys, &mut vs, nbins, res as u32, p.distance_px);
    let d_norm = t_norm.elapsed().as_secs_f64();
    let t_call = std::time::Instant::now();
    let out = call_chrom(&xs, &ys, &vs, nbins, p);
    if dbg {
        eprintln!("[mustache:{chrom}] read {:.1}s  normalize {:.1}s  call {:.1}s  total {:.1}s  \
                   ({} contacts, {} bins)",
                  d_read, d_norm, t_call.elapsed().as_secs_f64(), t_all.elapsed().as_secs_f64(),
                  xs.len(), nbins);
    }
    Ok(out)
}

#[cfg(test)]
mod gauss_opt {
    use super::*;

    /// The pre-optimisation gaussian_filter, kept verbatim as the reference.
    fn gaussian_filter_naive(src: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
        let k = gauss_kernel(sigma);
        let r = (k.len() / 2) as isize;
        let mut tmp = vec![0.0f64; w * h];
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut a = 0.0;
                for (j, kv) in k.iter().enumerate() {
                    let xx = reflect(x as isize + j as isize - r, w as isize);
                    a += kv * src[row + xx];
                }
                tmp[row + x] = a;
            }
        }
        let mut out = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut a = 0.0;
                for (j, kv) in k.iter().enumerate() {
                    let yy = reflect(y as isize + j as isize - r, h as isize);
                    a += kv * tmp[yy * w + x];
                }
                out[y * w + x] = a;
            }
        }
        out
    }

    /// The fast path must be BIT-identical, not merely close: mustache thresholds on
    /// q-values derived from these values, so a 1-ulp drift can add or drop a call.
    /// Small w exercises the case where the kernel is wider than the image and every
    /// tap reflects.
    /// The banded filter must agree BIT-for-bit with the full one everywhere mustache
    /// reads, i.e. inside the stripe. Outside it the banded result is zero by design.
    #[test]
    fn banded_gaussian_matches_full_inside_the_band() {
        let mut st = 9876543210123u64;
        let mut rnd = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; ((st >> 33) as f64) / (u32::MAX as f64) };
        let (w, h) = (256usize, 256usize);
        let src: Vec<f64> = (0..w * h).map(|_| rnd()).collect();
        for &dist in &[40isize, 90, 200] {
            let bnd = Some((0isize, dist + 4));
            for &sigma in &[1.6, 3.2, 6.4] {
                let full = gaussian_filter(&src, w, h, sigma);
                let band = gaussian_filter_band(&src, w, h, sigma, bnd);
                for y in 0..h {
                    for x in 0..w {
                        let dj = x as isize - y as isize;
                        if dj < 4 || dj > dist { continue; }          // the region actually read
                        for (yy, xx) in [(y, x), (y.saturating_sub(1), x), ((y + 1).min(h - 1), x),
                                         (y, x.saturating_sub(1)), (y, (x + 1).min(w - 1))] {
                            let i = yy * w + xx;
                            assert_eq!(full[i].to_bits(), band[i].to_bits(),
                                "dist={dist} sigma={sigma} at ({yy},{xx})");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn optimised_gaussian_is_bit_identical() {
        let mut st = 88172645463325252u64;
        let mut rnd = || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; ((st >> 33) as f64) / (u32::MAX as f64) };
        for &(w, h) in &[(64usize, 48usize), (17, 17), (5, 9), (1, 12), (129, 3)] {
            let src: Vec<f64> = (0..w * h).map(|_| rnd()).collect();
            for &sigma in &[0.5, 1.6, 3.2, 6.4, 12.8] {
                let a = gaussian_filter(&src, w, h, sigma);
                let b = gaussian_filter_naive(&src, w, h, sigma);
                for i in 0..a.len() {
                    assert_eq!(a[i].to_bits(), b[i].to_bits(),
                        "w={w} h={h} sigma={sigma} idx={i}: {} vs {}", a[i], b[i]);
                }
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;

    /// Not a correctness test: prints where call_block's time goes, so speed work targets
    /// the real hot spot instead of a guess. `cargo test --release bench_ -- --nocapture`
    #[test]
    #[ignore]
    fn bench_gaussian() {
        let n = 2000usize;
        let mut src = vec![0.0f64; n * n];
        let mut st = 12345u64;
        for v in src.iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((st >> 33) as f64) / (u32::MAX as f64);
        }
        let p = Params::default();
        let mut total = 0.0;
        for oi in 0..p.octaves {
            let o = p.sigma0 * (2f64).powi(oi as i32);
            for i in 0..=p.s {
                let sig = o * (2f64).powf(i as f64 / p.s as f64);
                let k = gauss_kernel(sig).len();
                let t = Instant::now();
                let out = gaussian_filter(&src, n, n, sig);
                let el = t.elapsed().as_secs_f64();
                total += el;
                std::hint::black_box(out);
                println!("  octave {oi} scale {i:2}  sigma {sig:6.3}  ktaps {k:3}  {el:.3}s");
            }
        }
        println!("gaussian_filter total for one block: {total:.2}s");
        let t = Instant::now();
        let mf = max_filter3(&src, n, n);
        std::hint::black_box(mf);
        println!("max_filter3: {:.3}s", t.elapsed().as_secs_f64());
    }
}
