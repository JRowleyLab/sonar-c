//! `sonar` — SONAR: quality-aware Hi-C normalization and loop calling.
//!
//!   sonar norm    per-bin noise and density tracks (the SONAR normalization)
//!   sonar loops   loop calling: HiCCUPS, SIP and Mustache reimplemented
//!               faithfully, selectable individually or together, plus the
//!               SONAR union caller on top
//!   sonar meta    aggregate peak analysis (APA) and the bullseye transform;
//!               --plot draws the aggregate as .pdf / .svg / .png, in the
//!               view --style names: the polar bullseye, or the square crop
//!   sonar add-norm / bias-vectors   normalization vectors (+ juicer_tools addNorm)
//!   sonar blacklist                 elbow blacklist BED
//!   sonar plot                      noise histogram (.pdf / .svg / .png)
//!   sonar run                       the whole pipeline (jukebox-hic default-run)
//!
//! Input: .hic (v7–9) everywhere; .cool/.mcool for norm, run and add-norm (feature `cool`).
//!
//! Formerly JUKEBOX. The old `--jukebox_*` flags and `--caller jbloops` are
//! still accepted so existing scripts and `.hic` files keep working.

mod blacklist;
#[cfg(feature = "cool")]
mod cool;
mod donut;
mod figure;
mod ensemble;
mod hic;
mod hiccups;
mod image;
mod loops_cli;
mod meta;
mod meta_cli;
mod mustache;
mod noise;
mod norm_cli;
mod plot;
mod run_cli;
mod score;
mod sip;
mod source;
mod tracks;
mod vectors;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "sonar",
    about = "SONAR — quality-aware Hi-C normalization and loop calling",
    version,
    subcommand_required = true,
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Per-bin noise and density tracks (the SONAR normalization)
    Norm(norm_cli::Args),
    /// Loop calling (--caller all|sonar|hiccups|sip|mustache)
    Loops(loops_cli::Args),
    /// Aggregate peak analysis (APA) and the bullseye transform
    Meta(meta_cli::Args),
    /// Build normalization vectors from noise tracks; add them to a .hic copy with juicer_tools
    #[command(name = "add-norm", alias = "add_norm", alias = "vectors")]
    AddNorm(vectors::AddNormArgs),
    /// Legacy residual-root bias vectors from a sample-noise summary
    #[command(name = "bias-vectors", alias = "bias_vectors")]
    BiasVectors(vectors::BiasVectorsArgs),
    /// Elbow-based BED blacklist from the density and noise tracks
    Blacklist(blacklist::Args),
    /// Histogram of a noise bedGraph (SVG)
    Plot(plot::Args),
    /// Whole pipeline on one map (jukebox-hic default-run)
    #[command(alias = "default-run", alias = "default_run")]
    Run(run_cli::Args),
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Norm(a) => norm_cli::run(a),
        Cmd::Loops(a) => loops_cli::run(a),
        Cmd::Meta(a) => meta_cli::run(a),
        Cmd::AddNorm(a) => {
            let src = source::open(&a.hic.to_string_lossy())?;
            vectors::run_add_norm(a, &src)
        }
        Cmd::BiasVectors(a) => vectors::run_bias_vectors(a),
        Cmd::Blacklist(a) => blacklist::run(a),
        Cmd::Plot(a) => plot::run(a),
        Cmd::Run(a) => run_cli::run(a),
    }
}
