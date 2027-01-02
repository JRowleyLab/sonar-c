# sonar add-norm

Builds SONAR normalization vectors from the noise tracks and, optionally,
appends them to a copy of the `.hic` with juicer_tools.

```bash
sonar add-norm \
  --hic sample.hic \
  --out sample.sonar.hic \
  --juicer_tools /path/to/juicer_tools.jar \
  --res 5000,10000 \
  --preset all
```

The input is never modified. Without `--out` only the vector text file is
written, and `--keep_vector` is then required.

## How the vector is built

Each bin's weight is `base × bias`. `base` is an existing balancing vector
(`--base_norm`). With the default `power` scheme, `bias` comes from the bin's
noise `N`:

```
L    = tanh( log10(N / median N) / IQR )
bias = 10^(e × L)
```

`IQR` is the interquartile range of `log10(N / median N)` over the
chromosome's usable bins. A larger exponent `e` discounts noisy bins more
strongly. The result is clamped to ± `--max_log2_fold` log2 units. Bins with
no usable noise value get no weight.

## Presets

| `--preset` | Vector name | Exponent |
|---|---|---|
| `auto` (default) | `SONAR_ADAPTIVE` | chosen per resolution |
| `low` | `SONAR_LOW` | 0.25 |
| `medium` | `SONAR_MEDIUM` | 0.5 |
| `high` | `SONAR_HIGH` | 1.0 |
| `all` | all four | |

`--exponent` selects a fixed exponent of your own instead of a preset, and
`--name` names that vector (default `SONAR`). `--name` also renames a single
preset.

The input must not already carry a vector of the same name. juicer_tools
would keep the stored one, so `add-norm --out` refuses and asks for another
`--name`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--hic` | required | Input map; base vectors are read from it |
| `--out` | | Output `.hic` copy that receives the vectors |
| `--juicer_tools` | | juicer_tools jar; needed only with `--out` |
| `--res` | | Resolutions. Required unless `--noise_dir` is given, in which case every `{res}.bedgraph` found is used |
| `--noise_dir` | | Directory from `sonar norm`. Omit it and the tracks are computed from `--hic` |
| `--noise_out` | temporary | Where to keep tracks computed here |
| `--base_norm` | auto | `auto` (first of KR, SCALE, VC present), a vector name, or `NONE` |
| `--scheme` | power | `power`, `residual-root` or `gradient` |
| `--scale` | iqr | `none` or `iqr` |
| `--squash` | tanh | `none` or `tanh` |
| `--smooth`, `--smooth_bp` | off | Running-median smoothing, in bins or bp |
| `--max_log2_fold` | 3 | Clamp weights to ± this many log2 units; 0 disables |
| `--keep_vector` | temporary | Keep the vector text file at this path |
| `--java`, `--java_mem` | `java`, `32g` | Java executable and heap size |
| `--overwrite` | off | Replace an existing `--out` |
| `--threads` | all cores | Threads for the noise pass |

`residual-root` takes `--alpha`, `--p_factor` and `--ebr`; `gradient` takes
`--fit_window`, `--gate_k` and `--gate_pct`.

## Using the result

The new vectors are ordinary `.hic` normalizations. Name them wherever a
normalization is accepted, for example `sonar meta --norm SONAR_ADAPTIVE`, or
select them in Juicebox.
