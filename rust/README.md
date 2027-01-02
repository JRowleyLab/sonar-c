# sonar (Rust)

Rust implementation of SONAR: per-bin Hi-C noise tracks, noise-aware
normalization vectors, loop calling and aggregate peak analysis, in one binary.
It reads `.hic` directly. `sonar norm`, `sonar add-norm` and `sonar run` also
read `.cool` / `.mcool` through the system HDF5 library; `sonar loops` and
`sonar meta` need a `.hic`.

The Python package in the repository root is independent of this crate.

## Documentation

Full documentation is in [`docs/`](docs/Home.md):
[installation](docs/Installation.md), [quick start](docs/Quick-start.md),
one page per command, [output files](docs/Output-files.md) and
[troubleshooting](docs/Troubleshooting.md).

## Build

```bash
cd rust
cargo build --release            # needs the HDF5 development files (libhdf5-dev)
cargo build --release --no-default-features   # without .cool/.mcool support
```

HDF5 is located through `pkg-config`. If it is installed somewhere else, point
to it with `HDF5_DIR=/path/to/hdf5 cargo build --release`.

The binary is `target/release/sonar`.

## Commands

| Command | Purpose |
|---|---|
| `sonar norm` | Per-bin noise and density tracks |
| `sonar add-norm` | Build normalization vectors from the noise tracks and add them to a `.hic` copy (uses juicer_tools) |
| `sonar loops` | Loop calling: `--caller all` (default), or `sonar`, `hiccups`, `sip`, `mustache` |
| `sonar meta` | Aggregate peak analysis and bullseye plots |
| `sonar blacklist` | Elbow-based BED blacklist from the density and noise tracks |
| `sonar plot` | Histogram of a noise bedGraph |
| `sonar run` | Whole pipeline on one map |

Every command documents its options under `--help`.

```bash
sonar loops --hic map.hic --res 5000 --out loops.bedpe
```

## Tests

```bash
cargo test --release
```

## Notes

`hiccups.rs`, `sip.rs` and `mustache.rs` are ports of HiCCUPS (Juicer Tools),
SIP v1.6.1 and Mustache, written from the published sources so that the
ensemble runs without Java or Python. They are close to, but not identical
with, the reference implementations.
