# sonar loops

Loop calling. By default four callers run on the same map and their calls
are combined into one filtered list, the SONAR loops.

```bash
sonar loops --hic sample.hic --res 5000 --out loops.bedpe
```

## Callers

| `--caller` | What runs |
|---|---|
| `all` (default) | Every caller below, combined and filtered |
| `hiccups` | Port of HiCCUPS (Juicer Tools, CPU version) |
| `sip` | Port of SIP v1.6.1 |
| `mustache` | Port of Mustache |
| `sonar` | The SONAR detector: a donut (Poisson) test and an image local-maximum test |

Comma-separated combinations are accepted, for example
`--caller sip,mustache`. A subset, like `--legacy_union`, is written as the
callers' lists one after another: a loop found by two callers appears twice,
once per caller. The ports are
close to the reference implementations but not identical to them.

## How `--caller all` builds the list

1. All four callers run on the base normalization (`--norm`).
2. Calls within ±2 bins of each other are merged into one representative,
   tagged with the callers that found it.
3. Each representative is scored by a logistic model compiled into the
   binary (`p_unified`). Its features are the pixel's enrichment over the
   donut, lower-left, horizontal and vertical neighbourhoods, computed with
   three strengths of noise re-weighting, and which callers made the call.
4. The threshold is set per map so that 90% of the calls made by two or more
   callers are retained (`--vote_retention 0.9`). Single-caller calls that
   score above the same threshold are kept too.
5. Single-caller calls are moved, within 2 bins, onto the pixel with the
   highest noise-reweighted enrichment (`--recenter singletons`). A move is
   refused if it would land on another call or inside `--diag`.

`--ensemble rescue` gives an alternative list: every call made by at least
two callers, plus single-caller calls rescued by a second model.
`--legacy_union` writes the plain union of all callers.

## Main options

| Option | Default | Meaning |
|---|---|---|
| `--hic` | required | `.hic` only; cooler files are not read by this command |
| `--out` | required | Output file |
| `--res` | 10000 | Resolution in bp |
| `--norm` | auto | Base normalization: `auto` is the first of KR, SCALE, VC present |
| `--chroms` | all | Comma-separated chromosomes |
| `--threads` | all cores | Worker threads |
| `--band` | 200 | Maximum anchor separation, in bins. Applies to HiCCUPS, Mustache and the SONAR detector; the SIP port uses its own 2000-bin tiles and can return longer loops |
| `--diag` | 6 | Exclude pairs closer than this many bins. Applies to SIP and the SONAR detector; HiCCUPS uses its own minimum and can return a closer pair |
| `--dump_feats` | | Write every merged call, kept or not, with its features and score (`--caller all` only) |
| `--extra_calls name:path` | | Add another caller's list as a voter; repeatable |

## Ensemble options

| Option | Default | Meaning |
|---|---|---|
| `--ensemble` | unified | `unified` or `rescue` |
| `--vote_retention` | 0.9 | Fraction of multi-caller calls to retain when setting the threshold; 0 uses the model's fixed threshold |
| `--unified_t` | | Set the threshold directly; overrides `--vote_retention` |
| `--unified_model` | builtin | Model file, or `builtin` |
| `--recenter` | singletons | `singletons` or `off` |
| `--legacy_union` | off | Plain union of all callers |
| `--filter_noise` | 0 | Plain-union output only: drop calls whose noisiest anchor exceeds this multiple of the median noise |
| `--rescue_p`, `--rescue_noise_k`, `--rescue_model`, `--std_ref` | | Used by `--ensemble rescue` only |

## Per-caller options

| Option | Default | Caller | Meaning |
|---|---|---|---|
| `--hiccups_fdr` | 0.1 | HiCCUPS | Per-stratum FDR |
| `--hiccups_fdrsum` | 0.02 | HiCCUPS | The four per-stratum FDRs must sum below this |
| `--hiccups_t1`, `--hiccups_t2`, `--hiccups_t3` | 1.5, 1.75, 2 | HiCCUPS | Enrichment thresholds |
| `--sip_t` | 2800 | SIP | Maxima tolerance; lower is more permissive |
| `--mustache_pt` | 0.1 | Mustache | q-value threshold; higher is more permissive |
| `--mode` | union | SONAR detector | `maxima`, `donut` or `union` |
| `--donut_q` | 0.01 | SONAR detector | Benjamini–Hochberg q for the donut test |
| `--donut_p`, `--donut_w` | 2, 5 | SONAR detector | Peak and window half-widths, in bins |
| `--min_lambda` | 10 | SONAR detector | Minimum expected raw counts in the donut |
| `--enr_donut` | 0 | SONAR detector | Enrichment threshold; 0 calibrates it per map |
| `--enr_floor`, `--enr_ll`, `--enr_hv` | 2, 2, 1.5 | SONAR detector | Enrichment floors |
| `--fdr`, `--min_apscore` | 0.01, 1.2 | SONAR detector | Empirical FDR and minimum score on the maxima path |
| `--focal_only` | off | SONAR detector | Keep only calls that are also local maxima |

`sonar loops --help` lists the remaining tuning options with the
measurements behind their defaults.

## Output

A tab-separated, bedpe-like file with a `#` header line:

| Column | Meaning |
|---|---|
| `chrom start1 end1 chrom2 start2 end2` | The two anchors, one bin each |
| `source` | `vote:<callers>` for a call made by two or more callers, `single:<caller>` for one |
| `p_donut` | Donut Poisson p-value, where the call has one |
| `enr_min` | Smallest of the four neighbourhood enrichments |
| `lambda` | Expected value from the donut neighbourhood |
| `apscore`, `regional` | Peak scores from the image path |
| `paths` | SONAR detector path: 1 maxima, 2 donut, 3 both, 0 for calls from the other callers |
| `p_unified` | Model score (`--caller all` only) |

Columns that do not apply to a call are `NaN`.

With a single caller, `source` is that caller's name. With `--caller sonar`
it is `base_both`, `base_maxima`, `base_donut` or `sonar_extra`.

## Notes

- A chromosome name that is not in the file is reported as a warning and
  contributes no calls; the run still finishes and exits normally.
- With `--caller all`, rows are grouped by chromosome but not sorted by
  position. Single-caller and union output is sorted by position.

- `--band` is in bins: 200 bins is 1 Mb at 5 kb and 2 Mb at 10 kb.
- `--dump_feats` reports re-centred coordinates; its feature columns describe
  the caller's original pixel, which is also kept in `start1_orig` and
  `start2_orig`.
