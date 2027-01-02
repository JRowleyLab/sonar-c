# sonar meta

Aggregate peak analysis (APA): stacks the windows around a list of loops and
scores the centre against the background. It can also score an existing
matrix, and draw the result.

```bash
sonar meta --hic sample.hic --loops loops.bedpe --res 5000 \
  --out apa/sample --plot apa/sample.pdf
```

## Input

Give either `--hic` with `--loops`, or `--matrix`.

| Option | Default | Meaning |
|---|---|---|
| `--hic` | | Map to aggregate from (`.hic` only) |
| `--loops` | | Loop list: `chrom start1 end1 chrom start2 end2 ...` |
| `--matrix` | | Score an existing square APA matrix (whitespace-delimited, odd size) |
| `--res` | 10000 | Resolution in bp |
| `--norm` | KR | Any normalization in the file, `NONE` for raw counts, or `auto` |
| `--flank` | 10 | Window half-width in bins (10 gives 21×21) |
| `--band` | 500 | Maximum anchor separation, in bins |

For HiChIP use `--norm NONE`: matrix balancing flattens the enrichment the
pulldown creates. To aggregate on a SONAR-normalized map, name the stored
vector, for example `--norm SONAR_ADAPTIVE`.

Loops whose window runs off the end of a chromosome are skipped, and so are
loops whose anchors are further apart than `--band`. The log line reports
how many were dropped.

## Aggregation

| Option | Default | Meaning |
|---|---|---|
| `--no-oe` | off | Aggregate normalized observed instead of observed/expected |
| `--agg` | mean | `mean`, `median` or `geomean` |
| `--pseudocount` | 1 | For `geomean`; 0 drops empty pixels instead |
| `--style` | bullseye | `bullseye` scores the centre against the outer ring; `square` scores it against the border of the inscribed square |
| `--reweight e` | 0 | Scale each pixel by 10^(−e·(L_p+L_q)), the noise discount of its two bins, before aggregating |
| `--noise` | | Noise bedGraph for `--reweight`; computed from `--hic` if omitted |
| `--znorm` | off | Z-score each bullseye ring (a domain analysis option) |

Observed/expected is the default. Without it the distance decay stays in, so
loop sets with different anchor separations are not comparable.

## The bullseye

The bullseye transform re-plots the square window in polar form: rings are
Manhattan distance from the loop pixel. The two anchors lie 90° apart, which
is where they sit in the upper triangle of the map.

## Plot options

| Option | Default | Meaning |
|---|---|---|
| `--plot` | | Figure path. `.pdf` and `.svg` keep editable text; `.png` is a raster |
| `--plot_title` | loop file name | Heading |
| `--plot_min`, `--plot_max` | 0, window maximum | Colour scale; set both to compare plots |
| `--plot_width` | 3.4 | Width in inches |
| `--plot_dpi` | 300 | Resolution of a `.png` |

## Output

The scores are printed, and with `--out <prefix>` these files are written:

| File | Contents |
|---|---|
| `<prefix>_apa.tab` | The aggregate square matrix |
| `<prefix>_bullseye.tab` | The bullseye-transformed matrix |
| `<prefix>_square.tab` | The inscribed square (with `--style square`) |
| `<prefix>_summary.tsv` | `n_loops`, `centre`, `centre_3x3`, `outer`, `apa`, `apa_3x3` |
