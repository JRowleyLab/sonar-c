# Installation

## Requirements

| Need | For | Notes |
|---|---|---|
| Rust toolchain (`cargo`) | building | Developed and tested with Rust 1.81. Install from <https://rustup.rs>. |
| HDF5 development files | `.cool` / `.mcool` input to `norm`, `add-norm` and `run` | Optional. Debian/Ubuntu: `sudo apt-get install libhdf5-dev`. |
| Java and a `juicer_tools` jar | writing a normalization into a `.hic` | Optional. Only `sonar add-norm --out` and `sonar run --juicer_tools` use it. |

Loop calling, noise tracks and APA need neither Java nor Python.

## Build

```bash
git clone https://github.com/JRowleyLab/sonar-c.git
cd sonar-c/rust
cargo build --release
```

The binary is `target/release/sonar`. Copy it anywhere on your `PATH`:

```bash
cp target/release/sonar ~/bin/
sonar --version
```

The loop-calling models are compiled into the binary, so it runs on its own
with no data files beside it.

The build also produces `sonar-sip` and `sonar-mustache`, standalone front
ends to the SIP and Mustache ports. `sonar loops --caller sip` and
`--caller mustache` run the same code.

## HDF5 location

The build finds HDF5 through `pkg-config`. If yours is installed somewhere
`pkg-config` does not know about, name the directory yourself:

```bash
HDF5_DIR=/path/to/hdf5 cargo build --release
```

`HDF5_DIR` is the directory that contains HDF5's `include/` and `lib/`.

## Building without cooler support

```bash
cargo build --release --no-default-features
```

This drops the HDF5 dependency. The binary then reads `.hic` only, and
reports an error if it is given a `.cool` or `.mcool`.

## Checking the build

```bash
cargo test --release
```

## juicer_tools

`sonar add-norm` computes the vectors itself and calls
`java -jar juicer_tools.jar addNorm` to append them to a copy of the `.hic`.
juicer_tools 1.22.01 keeps a version 8 file at version 8. Java memory
defaults to 32 GB and is set with `--java_mem`.
