# Quick start

All examples assume a map `sample.hic`. Steps 1 and 2 also accept a `.cool`,
a `.mcool`, or one resolution of an `.mcool`
(`sample.mcool::/resolutions/5000`). Steps 3 and 4 need a `.hic`.

## 1. Noise tracks

```bash
sonar norm --hic sample.hic --res 5000,10000 --out_dir noise/
```

Writes `noise/5000.bedgraph` (per-bin noise), `noise/5000_density.bedgraph`
and the Global Noise Score table `noise/5000_gns.tsv`, and the same for 10 kb.
See [sonar norm](sonar-norm.md).

## 2. Add the SONAR normalization to the map

```bash
sonar add-norm \
  --hic sample.hic \
  --out sample.sonar.hic \
  --juicer_tools /path/to/juicer_tools.jar \
  --res 5000,10000
```

`sample.hic` is never modified; `sample.sonar.hic` is a copy that carries the
new vector `SONAR_ADAPTIVE`. Add `--preset all` to also write `SONAR_LOW`,
`SONAR_MEDIUM` and `SONAR_HIGH`. See [sonar add-norm](sonar-add-norm.md).

## 3. Call loops

```bash
sonar loops --hic sample.hic --res 5000 --out loops.bedpe
```

This runs all four callers (HiCCUPS, SIP, Mustache and the SONAR detector)
and writes the filtered SONAR loop list. See [sonar loops](sonar-loops.md).

## 4. Aggregate peak analysis

```bash
sonar meta --hic sample.hic --loops loops.bedpe --res 5000 \
  --out apa/sample --plot apa/sample.pdf
```

Prints the APA score, writes the matrices, and draws the bullseye plot. See
[sonar meta](sonar-meta.md).

## Common options

| Option | Meaning |
|---|---|
| `--chroms 1,2,X` | Restrict to these chromosomes (names as in the file) |
| `--threads N` | Worker threads; the default is all cores |
| `--res` | Resolution in bp. `loops` and `meta` default to 10000 |
| `--norm` | Base normalization. `auto` is the first of KR, SCALE, VC in the file |
