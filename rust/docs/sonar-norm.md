# sonar norm

Per-bin noise and density tracks, and the Global Noise Score (GNS).

```bash
sonar norm --hic sample.hic --res 5000,10000 --out_dir noise/
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `--hic` | required | `.hic` (v7, v8, v9), `.cool` or `.mcool` |
| `--res` | | Comma-separated resolutions in bp |
| `--out_dir` | required | Output directory |
| `--chroms` | all | Comma-separated chromosomes |
| `--threads` | all cores | Worker threads |
| `--window_bp` | by resolution | Window half-width. Default: 10 Mb at ≥100 kb, 6 Mb at ≥50 kb, 4 Mb at ≥25 kb, otherwise 1 Mb |
| `--gns_min_mean_score` | 0.2 | Rows whose mean (obs+1)/(exp+1) is below this are left out of the chromosome's median noise |
| `--gns_min_nonzero_frac` | 0.01 | Minimum fraction of window positions with a contact for a row to count |
| `--subsample_ratios` | off | Thin every row binomially to these fractions and report summary statistics per ratio |
| `--seed` | 0 | Seed for the depth simulation |

### Gradient options

The gradient is noise conditioned on density: the residual of each bin's
noise from the running-median density→noise trend.

| Option | Default | Meaning |
|---|---|---|
| `--gradient_fit_window` | 0 | Running-median window in bins; 0 picks about 2% of the chromosome, clamped to 51–2001 |
| `--gradient_summary` | max | Which neighbourhood column the gradient bedGraph carries: `max`, `mean` or `self` |
| `--gradient_gate_k` | 4 | Flag bins with z ≤ −k that abut an unmappable bin (the `gated` column); 0 turns it off |
| `--gradient_gate_pct` | 0 | Also gate low-tail bins below this density quantile; 0 turns it off |

## Output

For each resolution, in `--out_dir`:

| File | Contents |
|---|---|
| `{res}.bedgraph` | Per-bin noise |
| `{res}_density.bedgraph` | Per-bin contact density |
| `{res}_mad.bedgraph` | Per-bin MAD |
| `{res}_up.bedgraph`, `{res}_dn.bedgraph` | The same noise statistic on the upstream half and the downstream half of each bin's window |
| `{res}_gradient.bedgraph`, `{res}_gradient.tsv` | Density-conditioned noise; the TSV has every column including `gated` |
| `{res}_gns.tsv` | Global Noise Score per chromosome and for the genome |
| `{res}_subsample_summary.tsv` | Summary statistics per depth ratio (ratio 1.0 is always written) |

`sonar add-norm`, `sonar meta --noise` and `sonar blacklist` take these files
as input.
