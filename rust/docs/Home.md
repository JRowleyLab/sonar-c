# SONAR (Rust) documentation

`sonar` is a single binary for Hi-C and Micro-C maps. It measures per-bin
noise, builds noise-aware normalization vectors, calls loops with an ensemble
of callers, and draws aggregate peak analysis (APA) plots. It reads `.hic`
(versions 7, 8 and 9) directly.

| Command | `.hic` | `.cool` / `.mcool` |
|---|---|---|
| `norm`, `add-norm`, `run` | yes | yes |
| `loops`, `meta` | yes | no |

| Page | Contents |
|---|---|
| [Installation](Installation.md) | Requirements, building, HDF5, juicer_tools |
| [Quick start](Quick-start.md) | The four commands most analyses need |
| [sonar norm](sonar-norm.md) | Noise and density tracks, Global Noise Score |
| [sonar add-norm](sonar-add-norm.md) | SONAR normalization vectors in a `.hic` |
| [sonar loops](sonar-loops.md) | Loop calling and the ensemble |
| [sonar meta](sonar-meta.md) | APA scores and bullseye plots |
| [Other commands](Other-commands.md) | `run`, `blacklist`, `plot`, `bias-vectors` |
| [Output files](Output-files.md) | Every file each command writes |
| [Troubleshooting](Troubleshooting.md) | Common errors and what they mean |

Every command also documents itself: `sonar <command> --help` prints the full
option list, and `-h` prints a one-line-per-option summary.

The Python package `sonar-c` in the repository root is a separate
implementation with its own command line (`sonar-c ...`); see the top-level
README for it.
