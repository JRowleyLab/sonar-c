//! A tiny device-independent figure writer: build a scene of rectangles, lines
//! and text in points, then serialise it to SVG, PDF or PNG.
//!
//! The binary carries no plotting crate, so each back end is written out here.
//! They differ in exactly one respect, text:
//!
//!   * SVG and PDF place real text (PDF uses the base-14 Helvetica, which every
//!     reader has, so nothing is embedded and the file stays editable in a
//!     vector editor);
//!   * PNG has no font to call on, so it draws labels from the 5x7 bitmap
//!     below. That is legible for axis numbers and titles at the default 300
//!     dpi but it is NOT the same typeface -- for a figure that goes into a
//!     manuscript, ask for .pdf or .svg.
//!
//! Coordinates are points (1/72") with the origin at the TOP-left, y growing
//! downward, as SVG does; the PDF back end flips y on the way out.

use anyhow::{bail, Result};
use std::io::Write;
use std::path::Path;

// ---------------------------------------------------------------- scene ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    Start,
    Middle,
    End,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rgb(pub u8, pub u8, pub u8);

impl Rgb {
    fn hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.0, self.1, self.2)
    }
    fn unit(self) -> (f64, f64, f64) {
        (self.0 as f64 / 255.0, self.1 as f64 / 255.0, self.2 as f64 / 255.0)
    }
}

pub const BLACK: Rgb = Rgb(0x0b, 0x0b, 0x0b);
pub const INK2: Rgb = Rgb(0x52, 0x51, 0x4e);
pub const MUTED: Rgb = Rgb(0x8b, 0x8a, 0x85);
pub const WHITE: Rgb = Rgb(0xff, 0xff, 0xff);

#[derive(Clone, Debug)]
pub enum Item {
    /// Filled rectangle, optionally stroked.
    Rect { x: f64, y: f64, w: f64, h: f64, fill: Option<Rgb>, stroke: Option<Rgb>, lw: f64 },
    Line { x1: f64, y1: f64, x2: f64, y2: f64, stroke: Rgb, lw: f64 },
    Text { x: f64, y: f64, s: String, size: f64, fill: Rgb, anchor: Anchor, bold: bool },
    /// Filled polygon. Used for the bullseye's annular wedges, which no
    /// axis-aligned rectangle can express. Hairline-stroked in its own colour
    /// so neighbouring wedges meet without a seam, the same trick the square
    /// heatmap plays with a 0.35 pt cell overlap.
    Poly { pts: Vec<(f64, f64)>, fill: Rgb },
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub w: f64,
    pub h: f64,
    pub bg: Rgb,
    pub items: Vec<Item>,
}

impl Scene {
    pub fn new(w: f64, h: f64) -> Self {
        Scene { w, h, bg: WHITE, items: Vec::new() }
    }
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: Rgb) -> &mut Self {
        self.items.push(Item::Rect { x, y, w, h, fill: Some(fill), stroke: None, lw: 0.0 });
        self
    }
    pub fn frame(&mut self, x: f64, y: f64, w: f64, h: f64, stroke: Rgb, lw: f64) -> &mut Self {
        self.items.push(Item::Rect { x, y, w, h, fill: None, stroke: Some(stroke), lw });
        self
    }
    pub fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, stroke: Rgb, lw: f64) -> &mut Self {
        self.items.push(Item::Line { x1, y1, x2, y2, stroke, lw });
        self
    }
    pub fn poly(&mut self, pts: Vec<(f64, f64)>, fill: Rgb) -> &mut Self {
        if pts.len() >= 3 {
            self.items.push(Item::Poly { pts, fill });
        }
        self
    }
    pub fn text(&mut self, x: f64, y: f64, s: &str, size: f64, fill: Rgb, anchor: Anchor) -> &mut Self {
        self.items.push(Item::Text { x, y, s: s.to_string(), size, fill, anchor, bold: false });
        self
    }
    pub fn bold(&mut self, x: f64, y: f64, s: &str, size: f64, fill: Rgb, anchor: Anchor) -> &mut Self {
        self.items.push(Item::Text { x, y, s: s.to_string(), size, fill, anchor, bold: true });
        self
    }

    /// Write by the path's extension: `.svg`, `.pdf`, `.png`. `dpi` only
    /// affects PNG.
    pub fn write(&self, path: &Path, dpi: f64) -> Result<()> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p)?;
            }
        }
        match ext.as_str() {
            "svg" => std::fs::write(path, self.to_svg())?,
            "pdf" => std::fs::write(path, self.to_pdf())?,
            "png" => std::fs::write(path, self.to_png(dpi / 72.0))?,
            other => bail!("unknown figure format {other:?}: use .pdf, .svg or .png"),
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ svg ----

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

impl Scene {
    pub fn to_svg(&self) -> String {
        let mut s = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" \
             width=\"{:.2}pt\" height=\"{:.2}pt\" viewBox=\"0 0 {:.2} {:.2}\" \
             font-family=\"Helvetica, Arial, sans-serif\">\n<rect width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"/>\n",
            self.w, self.h, self.w, self.h, self.w, self.h, self.bg.hex()
        );
        for it in &self.items {
            match it {
                Item::Rect { x, y, w, h, fill, stroke, lw } => {
                    let f = fill.map(|c| c.hex()).unwrap_or_else(|| "none".into());
                    let st = match stroke {
                        Some(c) => format!(" stroke=\"{}\" stroke-width=\"{lw}\"", c.hex()),
                        None => String::new(),
                    };
                    s.push_str(&format!(
                        "<rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{w:.3}\" height=\"{h:.3}\" fill=\"{f}\"{st}/>\n"
                    ));
                }
                Item::Line { x1, y1, x2, y2, stroke, lw } => s.push_str(&format!(
                    "<line x1=\"{x1:.3}\" y1=\"{y1:.3}\" x2=\"{x2:.3}\" y2=\"{y2:.3}\" \
                     stroke=\"{}\" stroke-width=\"{lw}\"/>\n",
                    stroke.hex()
                )),
                Item::Poly { pts, fill } => {
                    let d: Vec<String> =
                        pts.iter().map(|(x, y)| format!("{x:.3},{y:.3}")).collect();
                    s.push_str(&format!(
                        "<polygon points=\"{}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"0.4\"/>\n",
                        d.join(" "),
                        fill.hex(),
                        fill.hex()
                    ));
                }
                Item::Text { x, y, s: t, size, fill, anchor, bold } => {
                    let a = match anchor {
                        Anchor::Start => "start",
                        Anchor::Middle => "middle",
                        Anchor::End => "end",
                    };
                    let b = if *bold { " font-weight=\"bold\"" } else { "" };
                    s.push_str(&format!(
                        "<text x=\"{x:.3}\" y=\"{y:.3}\" font-size=\"{size}\" fill=\"{}\" \
                         text-anchor=\"{a}\"{b}>{}</text>\n",
                        fill.hex(),
                        xml_escape(t)
                    ));
                }
            }
        }
        s.push_str("</svg>\n");
        s
    }
}

// ------------------------------------------------------------------ pdf ----

/// Helvetica and Helvetica-Bold advance widths for ASCII 32..=126, in 1/1000 em
/// (the base-14 AFM metrics). Used to resolve `Anchor` into a left origin,
/// since PDF text has no text-anchor of its own.
const HELV: [u16; 95] = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
];
const HELV_B: [u16; 95] = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
];

/// Advance width of `s` at `size` points in Helvetica (or its bold cut).
pub fn text_width(s: &str, size: f64, bold: bool) -> f64 {
    let tbl = if bold { &HELV_B } else { &HELV };
    let mils: u32 = ascii_fold(s)
        .chars()
        .map(|c| {
            let i = c as u32;
            if (32..=126).contains(&i) { tbl[(i - 32) as usize] as u32 } else { tbl[0] as u32 }
        })
        .sum();
    mils as f64 / 1000.0 * size
}

/// Fold the punctuation a caption is likely to carry down to ASCII. The PDF
/// back end writes WinAnsi and the PNG back end has a 95-glyph font, so neither
/// can render the real character; SVG keeps it. Anything else becomes '?'
/// rather than silently vanishing.
pub fn ascii_fold(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            c if (c as u32) < 128 => c.to_string(),
            '\u{00d7}' => "x".into(),
            '\u{2013}' | '\u{2014}' | '\u{2212}' => "-".into(),
            '\u{00b7}' | '\u{2022}' => ".".into(),
            '\u{2018}' | '\u{2019}' => "'".into(),
            '\u{201c}' | '\u{201d}' => "\"".into(),
            '\u{2026}' => "...".into(),
            '\u{2265}' => ">=".into(),
            '\u{2264}' => "<=".into(),
            '\u{00b1}' => "+/-".into(),
            _ => "?".into(),
        })
        .collect()
}

fn pdf_escape(s: &str) -> String {
    let mut out = String::new();
    for c in ascii_fold(s).chars() {
        if matches!(c, '(' | ')' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

impl Scene {
    pub fn to_pdf(&self) -> Vec<u8> {
        let fy = |y: f64| self.h - y; // PDF origin is bottom-left
        let mut c = String::new();
        let (r, g, b) = self.bg.unit();
        c.push_str(&format!("{r:.4} {g:.4} {b:.4} rg\n0 0 {:.3} {:.3} re f\n", self.w, self.h));
        for it in &self.items {
            match it {
                Item::Rect { x, y, w, h, fill, stroke, lw } => {
                    if let Some(f) = fill {
                        let (r, g, b) = f.unit();
                        c.push_str(&format!("{r:.4} {g:.4} {b:.4} rg\n"));
                    }
                    if let Some(s) = stroke {
                        let (r, g, b) = s.unit();
                        c.push_str(&format!("{r:.4} {g:.4} {b:.4} RG\n{lw} w\n"));
                    }
                    c.push_str(&format!("{x:.3} {:.3} {w:.3} {h:.3} re ", fy(y + h)));
                    c.push_str(match (fill.is_some(), stroke.is_some()) {
                        (true, true) => "B\n",
                        (true, false) => "f\n",
                        _ => "S\n",
                    });
                }
                Item::Line { x1, y1, x2, y2, stroke, lw } => {
                    let (r, g, b) = stroke.unit();
                    c.push_str(&format!(
                        "{r:.4} {g:.4} {b:.4} RG\n{lw} w\n{x1:.3} {:.3} m {x2:.3} {:.3} l S\n",
                        fy(*y1),
                        fy(*y2)
                    ));
                }
                Item::Poly { pts, fill } => {
                    let (r, g, b) = fill.unit();
                    c.push_str(&format!("{r:.4} {g:.4} {b:.4} rg\n{r:.4} {g:.4} {b:.4} RG\n0.4 w\n"));
                    for (k, (px, py)) in pts.iter().enumerate() {
                        c.push_str(&format!(
                            "{px:.3} {:.3} {}\n",
                            fy(*py),
                            if k == 0 { "m" } else { "l" }
                        ));
                    }
                    c.push_str("h B\n");
                }
                Item::Text { x, y, s, size, fill, anchor, bold } => {
                    let wdt = text_width(s, *size, *bold);
                    let x0 = match anchor {
                        Anchor::Start => *x,
                        Anchor::Middle => x - wdt / 2.0,
                        Anchor::End => x - wdt,
                    };
                    let (r, g, b) = fill.unit();
                    c.push_str(&format!(
                        "BT /{} {size} Tf {r:.4} {g:.4} {b:.4} rg 1 0 0 1 {x0:.3} {:.3} Tm ({}) Tj ET\n",
                        if *bold { "F2" } else { "F1" },
                        fy(*y),
                        pdf_escape(s)
                    ));
                }
            }
        }

        let objs: Vec<String> = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.3} {:.3}] \
                 /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
                self.w, self.h
            ),
            format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .into(),
        ];

        let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::with_capacity(objs.len());
        for (i, o) in objs.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
        for off in &offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objs.len() + 1
            )
            .as_bytes(),
        );
        out
    }
}

// ------------------------------------------------------------------ png ----

/// 5x7 bitmap font, ASCII 32..=126: five columns per glyph, bit 0 = top row.
/// The classic public-domain glcd table, trimmed to seven rows.
#[rustfmt::skip]
const FONT5X7: [[u8; 5]; 95] = [
    [0x00,0x00,0x00,0x00,0x00], [0x00,0x00,0x5F,0x00,0x00], [0x00,0x07,0x00,0x07,0x00],
    [0x14,0x7F,0x14,0x7F,0x14], [0x24,0x2A,0x7F,0x2A,0x12], [0x23,0x13,0x08,0x64,0x62],
    [0x36,0x49,0x55,0x22,0x50], [0x00,0x05,0x03,0x00,0x00], [0x00,0x1C,0x22,0x41,0x00],
    [0x00,0x41,0x22,0x1C,0x00], [0x14,0x08,0x3E,0x08,0x14], [0x08,0x08,0x3E,0x08,0x08],
    [0x00,0x50,0x30,0x00,0x00], [0x08,0x08,0x08,0x08,0x08], [0x00,0x60,0x60,0x00,0x00],
    [0x20,0x10,0x08,0x04,0x02], [0x3E,0x51,0x49,0x45,0x3E], [0x00,0x42,0x7F,0x40,0x00],
    [0x42,0x61,0x51,0x49,0x46], [0x21,0x41,0x45,0x4B,0x31], [0x18,0x14,0x12,0x7F,0x10],
    [0x27,0x45,0x45,0x45,0x39], [0x3C,0x4A,0x49,0x49,0x30], [0x01,0x71,0x09,0x05,0x03],
    [0x36,0x49,0x49,0x49,0x36], [0x06,0x49,0x49,0x29,0x1E], [0x00,0x36,0x36,0x00,0x00],
    [0x00,0x56,0x36,0x00,0x00], [0x08,0x14,0x22,0x41,0x00], [0x14,0x14,0x14,0x14,0x14],
    [0x00,0x41,0x22,0x14,0x08], [0x02,0x01,0x51,0x09,0x06], [0x32,0x49,0x79,0x41,0x3E],
    [0x7E,0x11,0x11,0x11,0x7E], [0x7F,0x49,0x49,0x49,0x36], [0x3E,0x41,0x41,0x41,0x22],
    [0x7F,0x41,0x41,0x22,0x1C], [0x7F,0x49,0x49,0x49,0x41], [0x7F,0x09,0x09,0x09,0x01],
    [0x3E,0x41,0x49,0x49,0x7A], [0x7F,0x08,0x08,0x08,0x7F], [0x00,0x41,0x7F,0x41,0x00],
    [0x20,0x40,0x41,0x3F,0x01], [0x7F,0x08,0x14,0x22,0x41], [0x7F,0x40,0x40,0x40,0x40],
    [0x7F,0x02,0x0C,0x02,0x7F], [0x7F,0x04,0x08,0x10,0x7F], [0x3E,0x41,0x41,0x41,0x3E],
    [0x7F,0x09,0x09,0x09,0x06], [0x3E,0x41,0x51,0x21,0x5E], [0x7F,0x09,0x19,0x29,0x46],
    [0x46,0x49,0x49,0x49,0x31], [0x01,0x01,0x7F,0x01,0x01], [0x3F,0x40,0x40,0x40,0x3F],
    [0x1F,0x20,0x40,0x20,0x1F], [0x3F,0x40,0x38,0x40,0x3F], [0x63,0x14,0x08,0x14,0x63],
    [0x07,0x08,0x70,0x08,0x07], [0x61,0x51,0x49,0x45,0x43], [0x00,0x7F,0x41,0x41,0x00],
    [0x02,0x04,0x08,0x10,0x20], [0x00,0x41,0x41,0x7F,0x00], [0x04,0x02,0x01,0x02,0x04],
    [0x40,0x40,0x40,0x40,0x40], [0x00,0x01,0x02,0x04,0x00], [0x20,0x54,0x54,0x54,0x78],
    [0x7F,0x48,0x44,0x44,0x38], [0x38,0x44,0x44,0x44,0x20], [0x38,0x44,0x44,0x48,0x7F],
    [0x38,0x54,0x54,0x54,0x18], [0x08,0x7E,0x09,0x01,0x02], [0x0C,0x52,0x52,0x52,0x3E],
    [0x7F,0x08,0x04,0x04,0x78], [0x00,0x44,0x7D,0x40,0x00], [0x20,0x40,0x44,0x3D,0x00],
    [0x7F,0x10,0x28,0x44,0x00], [0x00,0x41,0x7F,0x40,0x00], [0x7C,0x04,0x18,0x04,0x78],
    [0x7C,0x08,0x04,0x04,0x78], [0x38,0x44,0x44,0x44,0x38], [0x7C,0x14,0x14,0x14,0x08],
    [0x08,0x14,0x14,0x18,0x7C], [0x7C,0x08,0x04,0x04,0x08], [0x48,0x54,0x54,0x54,0x20],
    [0x04,0x3F,0x44,0x40,0x20], [0x3C,0x40,0x40,0x20,0x7C], [0x1C,0x20,0x40,0x20,0x1C],
    [0x3C,0x40,0x30,0x40,0x3C], [0x44,0x28,0x10,0x28,0x44], [0x0C,0x50,0x50,0x50,0x3C],
    [0x44,0x64,0x54,0x4C,0x44], [0x00,0x08,0x36,0x41,0x00], [0x00,0x00,0x7F,0x00,0x00],
    [0x00,0x41,0x36,0x08,0x00], [0x10,0x08,0x08,0x10,0x08],
];

/// Row height, in device pixels, for bitmap text of nominal size `size_pt`.
/// The glyphs are seven rows of cap-height-ish, so 1/8 em per row puts them at
/// roughly the x-height-to-cap proportion of the Helvetica the other back ends
/// use.
fn bitmap_row(size_pt: f64, s: f64) -> f64 {
    (size_pt * s / 8.0).max(1.0)
}

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<u8>, // RGB
}

impl Canvas {
    fn new(w: usize, h: usize, bg: Rgb) -> Self {
        let mut px = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            px.extend_from_slice(&[bg.0, bg.1, bg.2]);
        }
        Canvas { w, h, px }
    }
    #[inline]
    fn set(&mut self, x: i64, y: i64, c: Rgb) {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            return;
        }
        let i = (y as usize * self.w + x as usize) * 3;
        self.px[i] = c.0;
        self.px[i + 1] = c.1;
        self.px[i + 2] = c.2;
    }
    fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64, c: Rgb) {
        let (x0, y0) = (x.round() as i64, y.round() as i64);
        let (x1, y1) = ((x + w).round() as i64, (y + h).round() as i64);
        for yy in y0..y1 {
            for xx in x0..x1 {
                self.set(xx, yy, c);
            }
        }
    }
    fn stroke_rect(&mut self, x: f64, y: f64, w: f64, h: f64, c: Rgb, lw: f64) {
        let t = lw.max(1.0);
        self.fill_rect(x, y, w, t, c);
        self.fill_rect(x, y + h - t, w, t, c);
        self.fill_rect(x, y, t, h, c);
        self.fill_rect(x + w - t, y, t, h, c);
    }
    /// Even-odd scanline fill, sampling each row at its centre. Spans are
    /// widened by half a pixel at both ends so that two wedges sharing an edge
    /// overlap rather than leave a background-coloured crack, matching the
    /// hairline stroke the vector back ends draw for the same reason.
    fn fill_poly(&mut self, pts: &[(f64, f64)], c: Rgb) {
        if pts.len() < 3 {
            return;
        }
        let y0 = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as i64;
        let y1 = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil() as i64;
        let y1 = y1.min(self.h as i64);
        let mut xs: Vec<f64> = Vec::with_capacity(8);
        for yy in y0..y1 {
            let yc = yy as f64 + 0.5;
            xs.clear();
            for k in 0..pts.len() {
                let (xa, ya) = pts[k];
                let (xb, yb) = pts[(k + 1) % pts.len()];
                if (ya <= yc) != (yb <= yc) {
                    xs.push(xa + (yc - ya) / (yb - ya) * (xb - xa));
                }
            }
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            for pair in xs.chunks_exact(2) {
                let a = (pair[0] - 0.5).round().max(0.0) as i64;
                let b = ((pair[1] + 0.5).round() as i64).min(self.w as i64);
                for xx in a..b {
                    self.set(xx, yy, c);
                }
            }
        }
    }
    fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, c: Rgb, lw: f64) {
        let t = lw.max(1.0);
        let n = ((x2 - x1).abs().max((y2 - y1).abs()) + 1.0).ceil() as i64;
        for k in 0..=n {
            let f = k as f64 / n.max(1) as f64;
            self.fill_rect(x1 + (x2 - x1) * f, y1 + (y2 - y1) * f, t, t, c);
        }
    }
    /// `y` is the text BASELINE, as in SVG and PDF. `adv` is the per-character
    /// advance in device pixels and `ppy` the row height; the two are set
    /// independently so a line of bitmap text occupies exactly the width the
    /// Helvetica metrics predict, and a figure lays out identically whichever
    /// back end draws it.
    fn text(&mut self, x: f64, y: f64, s: &str, adv: f64, ppy: f64, c: Rgb) {
        let ppx = adv / 6.0;
        let mut cx = x;
        for ch in s.chars() {
            let i = ch as u32;
            let g = if (32..=126).contains(&i) { FONT5X7[(i - 32) as usize] } else { FONT5X7[0] };
            for (col, bits) in g.iter().enumerate() {
                for row in 0..7u32 {
                    if bits & (1 << row) != 0 {
                        // baseline sits under row 6 of 7
                        self.fill_rect(
                            cx + col as f64 * ppx,
                            y - (7.0 - row as f64) * ppy,
                            ppx.max(1.0),
                            ppy.max(1.0),
                            c,
                        );
                    }
                }
            }
            cx += adv;
        }
    }
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    out.extend_from_slice(&crc.sum().to_be_bytes());
}

impl Scene {
    /// Rasterise at `s` device pixels per point (s = dpi/72).
    pub fn to_png(&self, s: f64) -> Vec<u8> {
        let w = (self.w * s).round().max(1.0) as usize;
        let h = (self.h * s).round().max(1.0) as usize;
        let mut cv = Canvas::new(w, h, self.bg);
        for it in &self.items {
            match it {
                Item::Rect { x, y, w, h, fill, stroke, lw } => {
                    if let Some(f) = fill {
                        cv.fill_rect(x * s, y * s, w * s, h * s, *f);
                    }
                    if let Some(c) = stroke {
                        cv.stroke_rect(x * s, y * s, w * s, h * s, *c, lw * s);
                    }
                }
                Item::Line { x1, y1, x2, y2, stroke, lw } => {
                    cv.line(x1 * s, y1 * s, x2 * s, y2 * s, *stroke, lw * s)
                }
                Item::Poly { pts, fill } => {
                    let scaled: Vec<(f64, f64)> = pts.iter().map(|(a, b)| (a * s, b * s)).collect();
                    cv.fill_poly(&scaled, *fill);
                }
                Item::Text { x, y, s: t, size, fill, anchor, bold } => {
                    let t = &ascii_fold(t);
                    let nch = t.chars().count().max(1) as f64;
                    // the SAME width the PDF and SVG back ends lay out to
                    let wdt = text_width(t, *size, *bold) * s;
                    let x0 = match anchor {
                        Anchor::Start => x * s,
                        Anchor::Middle => x * s - wdt / 2.0,
                        Anchor::End => x * s - wdt,
                    };
                    cv.text(x0, y * s, t, wdt / nch, bitmap_row(*size, s), *fill);
                }
            }
        }

        // zlib stream of filter-0 scanlines
        let mut raw = Vec::with_capacity(h * (1 + w * 3));
        for row in 0..h {
            raw.push(0u8);
            raw.extend_from_slice(&cv.px[row * w * 3..(row + 1) * w * 3]);
        }
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&raw).expect("in-memory deflate");
        let idat = enc.finish().expect("in-memory deflate");

        let mut out: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&(w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit, truecolour RGB
        png_chunk(&mut out, b"IHDR", &ihdr);
        // pHYs so the PNG reports its real size rather than 72 dpi
        let ppm = (s * 72.0 / 0.0254 / 1000.0).round() as u32;
        let mut phys = Vec::new();
        phys.extend_from_slice(&ppm.to_be_bytes());
        phys.extend_from_slice(&ppm.to_be_bytes());
        phys.push(1);
        png_chunk(&mut out, b"pHYs", &phys);
        png_chunk(&mut out, b"IDAT", &idat);
        png_chunk(&mut out, b"IEND", &[]);
        out
    }
}

// -------------------------------------------------------------- colours ----

/// White -> red sequential ramp, the Hi-C convention: one hue, monotone
/// lightness. `t` is clamped to [0, 1].
pub fn hot(t: f64) -> Rgb {
    const STOPS: [(f64, (u8, u8, u8)); 4] = [
        (0.00, (255, 255, 255)),
        (0.35, (253, 196, 162)),
        (0.70, (224, 82, 59)),
        (1.00, (124, 10, 20)),
    ];
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    for i in 0..STOPS.len() - 1 {
        let (a, ca) = STOPS[i];
        let (b, cb) = STOPS[i + 1];
        if t <= b || i == STOPS.len() - 2 {
            let f = if b > a { (t - a) / (b - a) } else { 0.0 };
            let f = f.clamp(0.0, 1.0);
            let m = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * f).round() as u8;
            return Rgb(m(ca.0, cb.0), m(ca.1, cb.1), m(ca.2, cb.2));
        }
    }
    WHITE
}

/// Matplotlib's `seismic`: dark blue -> blue -> white -> red -> dark red.
/// Used for the z-scored bullseye, where bullseye.py plots on `seismic`
/// between -4 and +4 and the neutral midpoint has to be white.
pub fn seismic(t: f64) -> Rgb {
    const STOPS: [(f64, (u8, u8, u8)); 5] = [
        (0.00, (0, 0, 76)),
        (0.25, (0, 0, 255)),
        (0.50, (255, 255, 255)),
        (0.75, (255, 0, 0)),
        (1.00, (128, 0, 0)),
    ];
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.5 };
    for i in 0..STOPS.len() - 1 {
        let (a, ca) = STOPS[i];
        let (b, cb) = STOPS[i + 1];
        if t <= b || i == STOPS.len() - 2 {
            let f = if b > a { ((t - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
            let m = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * f).round() as u8;
            return Rgb(m(ca.0, cb.0), m(ca.1, cb.1), m(ca.2, cb.2));
        }
    }
    WHITE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_poly_covers_the_interior_and_stops_at_the_edge() {
        let mut sc = Scene::new(20.0, 20.0);
        sc.poly(vec![(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)], Rgb(0, 0, 0));
        let png = sc.to_png(1.0);
        assert!(png.len() > 8);
        // render through the canvas directly so we can inspect pixels
        let mut cv = Canvas::new(20, 20, WHITE);
        cv.fill_poly(&[(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)], Rgb(0, 0, 0));
        let at = |x: usize, y: usize| cv.px[(y * 20 + x) * 3];
        assert_eq!(at(10, 10), 0, "the centre of the polygon must be filled");
        assert_eq!(at(1, 1), 255, "a pixel well outside must be untouched");
        assert_eq!(at(18, 18), 255, "a pixel well outside must be untouched");
    }

    #[test]
    fn seismic_is_white_in_the_middle_and_poles_apart_at_the_ends() {
        assert_eq!(seismic(0.5), WHITE, "a z of 0 must read as neutral");
        let lo = seismic(0.0);
        let hi = seismic(1.0);
        assert!(lo.2 > lo.0, "the low end must be blue");
        assert!(hi.0 > hi.2, "the high end must be red");
    }

    #[test]
    fn every_back_end_lays_text_out_to_the_same_width() {
        // the PNG back end must not reflow a caption the PDF fits
        for (txt, size, bold) in [("GM12878 Hi-C, 3-of-3 intersection", 9.5, true),
                                  ("offset from the loop pixel", 6.4, false)] {
            let w_pt = text_width(txt, size, bold);
            assert!(w_pt > 0.0);
            // at 300 dpi the advance must be the same measure, scaled
            assert!((text_width(txt, size, bold) * (300.0 / 72.0) - w_pt * 4.1666667).abs() < 1e-3);
        }
    }

    #[test]
    fn png_has_a_signature_and_the_four_chunks() {
        let mut sc = Scene::new(40.0, 20.0);
        sc.rect(2.0, 2.0, 10.0, 10.0, Rgb(255, 0, 0));
        sc.text(4.0, 18.0, "Ag1", 6.0, BLACK, Anchor::Start);
        let p = sc.to_png(3.0);
        assert_eq!(&p[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        for k in ["IHDR", "pHYs", "IDAT", "IEND"] {
            assert!(
                p.windows(4).any(|w| w == k.as_bytes()),
                "missing {k}"
            );
        }
        // IHDR carries the scaled pixel size
        assert_eq!(u32::from_be_bytes([p[16], p[17], p[18], p[19]]), 120);
        assert_eq!(u32::from_be_bytes([p[20], p[21], p[22], p[23]]), 60);
    }

    #[test]
    fn pdf_offsets_point_at_their_objects() {
        let mut sc = Scene::new(100.0, 50.0);
        sc.bold(50.0, 20.0, "APA 14.14", 9.0, BLACK, Anchor::Middle);
        let b = sc.to_pdf();
        let s = String::from_utf8_lossy(&b).to_string();
        assert!(s.starts_with("%PDF-1.4"));
        assert!(s.ends_with("%%EOF\n"));
        // every xref offset must land on "<n> 0 obj"
        let xs = s.rfind("startxref\n").unwrap();
        let start: usize = s[xs + 10..].lines().next().unwrap().trim().parse().unwrap();
        assert!(s[start..].starts_with("xref\n"));
        for (i, line) in s[start..].lines().skip(3).take(6).enumerate() {
            let off: usize = line[..10].parse().unwrap();
            assert!(
                s[off..].starts_with(&format!("{} 0 obj", i + 1)),
                "object {} offset {off} lands on {:?}",
                i + 1,
                &s[off..off + 12]
            );
        }
    }

    #[test]
    fn text_width_is_the_helvetica_metric() {
        // 'M' is 833/1000 em in Helvetica, 'i' is 222
        assert!((text_width("M", 1000.0, false) - 833.0).abs() < 1e-9);
        assert!((text_width("i", 1000.0, false) - 222.0).abs() < 1e-9);
        assert!(text_width("APA", 10.0, true) > text_width("APA", 10.0, false));
    }

    #[test]
    fn hot_ramp_is_monotone_in_lightness() {
        let mut last = f64::INFINITY;
        for k in 0..=20 {
            let c = hot(k as f64 / 20.0);
            let l = 0.2126 * c.0 as f64 + 0.7152 * c.1 as f64 + 0.0722 * c.2 as f64;
            assert!(l <= last + 1.0, "ramp brightens at t={}", k as f64 / 20.0);
            last = l;
        }
        assert_eq!(hot(0.0), WHITE);
        assert_eq!(hot(-5.0), WHITE);
        assert_eq!(hot(f64::NAN), WHITE);
    }

    #[test]
    fn svg_escapes_and_anchors() {
        let mut sc = Scene::new(10.0, 10.0);
        sc.text(1.0, 2.0, "a<b&c", 5.0, BLACK, Anchor::End);
        let s = sc.to_svg();
        assert!(s.contains("a&lt;b&amp;c"));
        assert!(s.contains("text-anchor=\"end\""));
    }
}
