//! `sonar plot` — `jukebox-hic plot`: a density histogram of log10(noise + 1)
//! over a noise bedGraph. The output extension picks the format (.svg, .pdf or
//! .png) through `crate::figure`.

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use crate::figure::{self, Anchor, Scene};
use crate::tracks;

#[derive(Parser, Debug, Clone)]
#[command(about = "Histogram of noise values from a bedGraph (SVG)")]
pub struct Args {
    /// Noise bedGraph path
    #[arg(long = "noise_bed")]
    pub noise_bed: PathBuf,
    /// Output path; the extension picks the format (.svg, .pdf or .png)
    #[arg(long = "out", alias = "out_png", alias = "out_svg")]
    pub out: PathBuf,
    /// Raster resolution for a `.png` --out. Ignored for .pdf and .svg.
    #[arg(long, default_value_t = 200.0)]
    pub dpi: f64,
    #[arg(long, default_value_t = 20)]
    pub bins: usize,
    #[arg(long, default_value = "Noise Distribution")]
    pub title: String,
}

/// `figures._transform_noise`: log10(clip(x, -0.999) + 1).
pub fn transform_noise(v: &[f64]) -> Vec<f64> {
    v.iter().filter(|x| x.is_finite()).map(|x| (x.max(-0.999) + 1.0).log10()).collect()
}

/// Density histogram (`plt.hist(..., density=True)`): (edges, densities).
pub fn histogram(values: &[f64], bins: usize) -> (Vec<f64>, Vec<f64>) {
    let n = values.len();
    if n == 0 || bins == 0 {
        return (vec![], vec![]);
    }
    let lo = values.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if hi > lo { (lo, hi) } else { (lo - 0.5, hi + 0.5) };
    let width = (hi - lo) / bins as f64;
    let mut counts = vec![0usize; bins];
    for v in values {
        let mut k = ((v - lo) / width) as usize;
        if k >= bins {
            k = bins - 1;
        }
        counts[k] += 1;
    }
    let edges: Vec<f64> = (0..=bins).map(|i| lo + i as f64 * width).collect();
    let dens: Vec<f64> = counts.iter().map(|c| *c as f64 / (n as f64 * width)).collect();
    (edges, dens)
}

fn nice_ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if !(hi > lo) {
        return vec![lo];
    }
    let raw = (hi - lo) / n as f64;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
    let mut t = (lo / step).ceil() * step;
    let mut out = Vec::new();
    while t <= hi + 1e-9 * step {
        out.push(t);
        t += step;
    }
    out
}

pub fn histogram_scene(edges: &[f64], dens: &[f64], title: &str, xlabel: &str, ylabel: &str) -> Scene {
    let (w, h) = (420.0, 280.0);
    let (ml, mr, mt, mb) = (52.0, 14.0, 28.0, 40.0);
    let (pw, ph) = (w - ml - mr, h - mt - mb);
    let (x0, x1) = (edges.first().cloned().unwrap_or(0.0), edges.last().cloned().unwrap_or(1.0));
    let ymax = dens.iter().cloned().fold(0.0, f64::max) * 1.05;
    let ymax = if ymax > 0.0 { ymax } else { 1.0 };
    let sx = |x: f64| ml + (x - x0) / (x1 - x0).max(f64::MIN_POSITIVE) * pw;
    let sy = |y: f64| mt + ph - y / ymax * ph;

    let mut s = Scene::new(w, h);
    for (i, d) in dens.iter().enumerate() {
        let (a, b) = (sx(edges[i]), sx(edges[i + 1]));
        let top = sy(*d);
        s.rect(a, top, (b - a - 0.6).max(0.3), sy(0.0) - top, figure::Rgb(0x2a, 0x78, 0xd6));
    }
    s.frame(ml, mt, pw, ph, figure::INK2, 0.7);
    for t in nice_ticks(x0, x1, 6) {
        let x = sx(t);
        s.line(x, mt + ph, x, mt + ph + 3.0, figure::INK2, 0.7);
        s.text(x, mt + ph + 12.0, &tracks::fmt_g6(t), 7.0, figure::MUTED, Anchor::Middle);
    }
    for t in nice_ticks(0.0, ymax, 5) {
        let y = sy(t);
        s.line(ml - 3.0, y, ml, y, figure::INK2, 0.7);
        s.text(ml - 5.0, y + 2.5, &tracks::fmt_g6(t), 7.0, figure::MUTED, Anchor::End);
    }
    s.text(ml + pw / 2.0, h - 12.0, xlabel, 8.0, figure::INK2, Anchor::Middle);
    // no rotated text in the figure back ends, so the y label sits above its axis
    s.text(2.0, mt - 7.0, ylabel, 7.5, figure::INK2, Anchor::Start);
    s.bold(ml + pw / 2.0, 14.0, title, 9.5, figure::BLACK, Anchor::Middle);
    s
}

/// Back-compat: the SVG string the earlier API returned.
pub fn svg_histogram(edges: &[f64], dens: &[f64], title: &str, xlabel: &str, ylabel: &str) -> String {
    histogram_scene(edges, dens, title, xlabel, ylabel).to_svg()
}

pub fn run(a: Args) -> Result<()> {
    let bg = tracks::load_bedgraph(&a.noise_bed)?;
    let vals: Vec<f64> = bg.chroms.iter().flat_map(|c| bg.get(c).unwrap().iter().map(|b| b.value)).collect();
    let t = transform_noise(&vals);
    let (edges, dens) = histogram(&t, a.bins);
    let scene = histogram_scene(&edges, &dens, &a.title, "log10(noise + 1)", "Density");
    scene.write(&a.out, a.dpi)?;
    eprintln!(
        "[sonar plot] {} finite of {} values, {} bins -> {}",
        t.len(),
        vals.len(),
        a.bins,
        a.out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn histogram_is_a_density() {
        let v: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.731).sin()).collect();
        let (e, d) = histogram(&v, 20);
        assert_eq!(e.len(), 21);
        let width = e[1] - e[0];
        assert!((d.iter().sum::<f64>() * width - 1.0).abs() < 1e-9);
        assert_eq!(transform_noise(&[9.0, f64::NAN, -5.0]).len(), 2);
        assert!((transform_noise(&[9.0])[0] - 1.0).abs() < 1e-12);
        assert!((transform_noise(&[-5.0])[0] - (0.001f64).log10()).abs() < 1e-9);
    }
}
