# Output files

## sonar norm (`--out_dir`)

| File | Contents |
|---|---|
| `{res}.bedgraph` | Per-bin noise |
| `{res}_density.bedgraph` | Per-bin contact density |
| `{res}_mad.bedgraph` | Per-bin MAD |
| `{res}_up.bedgraph`, `{res}_dn.bedgraph` | Noise on the upstream and downstream half of each bin's window |
| `{res}_gradient.bedgraph` | Density-conditioned noise |
| `{res}_gradient.tsv` | All gradient columns, including `gated` |
| `{res}_gns.tsv` | Global Noise Score per chromosome and genome-wide |
| `{res}_subsample_summary.tsv` | Summary statistics per depth ratio |

## sonar add-norm

| File | Contents |
|---|---|
| `--out` | Copy of the input `.hic` with the new vectors |
| `--keep_vector` | The vectors as text, in juicer_tools `addNorm` format |
| `--noise_out` | Noise tracks, when they were computed here |

## sonar loops

| File | Contents |
|---|---|
| `--out` | Loop list; columns are described in [sonar loops](sonar-loops.md#output) |
| `--dump_feats` | Every merged call with its features, callers and `p_unified` |

## sonar meta (`--out <prefix>`)

| File | Contents |
|---|---|
| `<prefix>_apa.tab` | Aggregate square matrix |
| `<prefix>_bullseye.tab` | Bullseye-transformed matrix |
| `<prefix>_square.tab` | Inscribed square, with `--style square` |
| `<prefix>_summary.tsv` | Loop count and APA scores |
| `--plot` | Figure (`.pdf`, `.svg` or `.png`) |

## sonar blacklist (`--out_dir`)

| File | Contents |
|---|---|
| `<prefix>_blacklist.bed` | Blacklisted intervals |
| `<prefix>_thresholds.tsv` | The elbow thresholds used |

## sonar run (`--out_dir`)

| Path | Contents |
|---|---|
| `full/` | Everything `sonar norm` writes |
| `vectors/{res}.juicervector` | Legacy bias vectors |
| `sequencing_advisor_summary.tsv` | Sequencing-depth summary |
| `<sample>_<res>_elbow_blacklist.bed`, `_thresholds.tsv` | Blacklist per resolution |
| `<sample>_SONAR.hic` | Map with the SONAR normalization, with `--juicer_tools` |
