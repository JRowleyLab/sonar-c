# Troubleshooting

## Build

**The build fails in `hdf5-sys`.** The HDF5 development files were not
found. Install them (`sudo apt-get install libhdf5-dev`), point the build at
them with `HDF5_DIR=/path/to/hdf5 cargo build --release`, or build without
cooler support: `cargo build --release --no-default-features`.

## Input

**`this binary was built without the cool feature`.** The binary was built
with `--no-default-features` and was given a `.cool` or `.mcool`. Rebuild
with HDF5, or use a `.hic`.

**`this command reads .hic only`.** `sonar loops` and `sonar meta` do not
read cooler files; `norm`, `add-norm` and `run` do.

**`.hic version N is not supported (need 7, 8 or 9)`.** Re-create the file
with a juicer_tools release that writes one of those versions.

**`resolution N bp not in ...`**, **`resolution N not stored in ...`** or
**`stored at X bp, not N`.** The
file does not hold that resolution. For an `.mcool`, either pass the file and
a `--res` it contains, or name one resolution as
`file.mcool::/resolutions/5000`.

**`chromosome X not in file`.** Names must match the file exactly (`1` and
`chr1` are different). Leave `--chroms` out to use every chromosome.

## Normalization

**`normalization 'KR' not in ... available: [...]`.** The map does not carry
that vector. Use one of the listed names, `--norm auto`, or `NONE` for raw
counts.

**`'KR' vector is n/N usable — refusing it as garbage`.** Balancing failed on
that chromosome when the map was built, which happens with KR on sparse
chromosomes. Use `--norm SCALE` or `--norm VC`.

**cooler columns.** In a cooler, the `weight` column is treated as
multiplicative, as cooler defines it. Any other column in `bins/` is treated
as divisive. Check which convention your file uses before relying on a
column other than `weight`.

## sonar add-norm

**`--out needs --juicer_tools`** and **`juicer_tools jar not found`.** Writing
into a `.hic` goes through juicer_tools; give the path to the jar.

**`<file> exists; pass --overwrite to replace it`.** The output is never
replaced silently.

**`refusing to write the normalization into the input file`.** `--out` must
differ from `--hic`.

**`juicer_tools addNorm failed`.** The message ends with juicer_tools' own
output. The usual cause is Java running out of memory; raise `--java_mem`.

**`--preset ... fixes the exponent`** or **`--name ... cannot label ...`.**
Presets carry their own exponent. `--name` can rename a single preset but not
`--preset all`. For a custom exponent, give `--exponent` (and `--name`)
without `--preset`.

**`already carries a normalization named ...`.** juicer_tools keeps a vector
the map already has, so adding the same name again would change nothing.
Write under a new `--name`, or start from a map that does not have it.

## sonar loops

**Very few or no loops.** Loop calling needs a deep map at the chosen
resolution. Try a coarser `--res`, and check that `--norm` names a vector
that exists for every chromosome.

**Memory.** A genome-wide 5 kb run on a deep in-situ Hi-C map (GM12878) used about
18 GB with 24 threads. Fewer `--threads` or a `--chroms` subset lowers it.

**Results differ from HiCCUPS, SIP or Mustache run directly.** The built-in
callers are ports. They agree with the reference implementations on most
calls but not all of them.
