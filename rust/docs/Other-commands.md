# Other commands

## sonar run

The whole pipeline on one map.

```bash
sonar run --hic sample.hic --res 5000,10000 --out_dir run/ --sample_name sample
```

It does, in order:

1. `sonar norm` at every resolution: noise, density and gradient tracks and
   the Global Noise Score, written under `run/full/`.
2. A sequencing-depth summary, `run/sequencing_advisor_summary.tsv`.
3. Legacy residual-root bias vectors, `run/vectors/{res}.juicervector`.
4. An elbow blacklist per resolution,
   `<sample>_<res>_elbow_blacklist.bed` and `_thresholds.tsv`.
5. With `--juicer_tools <jar>`, a copy of the map with the SONAR
   normalization added, `run/<sample>_SONAR.hic`.

`--res` is required. `--exponent`, `--scheme` and `--base_norm` apply to
step 5 and mean what they do in [sonar add-norm](sonar-add-norm.md); the
blacklist options are those of `sonar blacklist` below.

## sonar blacklist

Builds a BED blacklist from the density and noise tracks by finding the elbow
of each distribution.

```bash
sonar blacklist \
  --density_bedgraph noise/10000_density.bedgraph \
  --noise_bedgraph noise/10000.bedgraph \
  --out_dir blacklist/
```

Writes `elbow_blacklist.bed` and `elbow_thresholds.tsv` (the prefix is set
with `--prefix`).

| Option | Default | Meaning |
|---|---|---|
| `--rule` | union | `noise-high`, `density-residual`, `density-residual-abs`, `density-residual-gated`, `union`, `intersection`, `mask` or `density-stratified` |
| `--require_both_metrics` | off | Makes the default rule `intersection` |
| `--density_transform` | none | `none`, `sqrt`, `cbrt` or `log1p` |
| `--noise_transform` | sqrt | Same choices |
| `--density_upper_frac`, `--density_lower_frac` | 0.01, 0.01 | Tail fractions searched for the density elbows |
| `--noise_upper_frac`, `--noise_lower_frac` | 0.1, 0.01 | Tail fractions searched for the noise elbows |
| `--elbow_smooth_sigma` | 10 | Smoothing applied before the elbow search |
| `--density_strata` | 5 | Strata for `density-stratified` |
| `--density_fit_window`, `--density_residual_k`, `--density_gate_pct` | 0, 4, 0 | Settings of the density-residual rules |

## sonar plot

Histogram of a noise bedGraph.

```bash
sonar plot --noise_bed noise/10000.bedgraph --out noise_hist.pdf
```

The extension of `--out` picks the format (`.svg`, `.pdf` or `.png`).
`--bins` (default 20), `--title` and `--dpi` (for `.png`, default 200)
adjust it.

## sonar bias-vectors

The legacy residual-root bias vector, kept for compatibility with the Python
pipeline. New analyses should use [sonar add-norm](sonar-add-norm.md).

```bash
sonar bias-vectors \
  --noise_dir noise/ \
  --zmap_summary noise/10000_subsample_summary.tsv \
  --out_dir vectors/
```

Writes `{res}.juicervector`. `--res` is needed only when the directory holds
more than one resolution.
