# Code of the re-analysis after the fifth internal review (7.22 C1-C7)

The code that wrote `results/review5_reanalysis/` (post hoc descriptive values from stored outputs; no training or inference).
Each file is the form that ran in the operations workspace, with machine paths replaced (`docs/CODE_724_REVIEW5_DIFF.txt`;
SHA-256 of both forms in `docs/CODE_724_REVIEW5_SHA256.csv`). Outputs were written to `outputs/722/C/` and attached to the two
reports of 7.22; the results folder holds them byte for byte.

| File | Writes | Command (main environment) |
|---|---|---|
| `c1_b1_direct.py` | `c1_b1_direct.csv` | `python c1_b1_direct.py` |
| `c2_source_range.py` | `c2_source_range.csv`, `c2_outside_reference_hr.csv`, `c2_target_attained.csv` | `python c2_source_range.py` |
| `c3_level_free.py` | `c3_level_free.csv`, `c3_checks.csv` | `python c3_level_free.py` |
| `c3_sign_counts.py` | `c3_sign_counts.csv` | `python c3_sign_counts.py` (run once as an inline snippet; see below) |
| `c4_phase_bands.py` | `c4_phase_bands.csv` | `python c4_phase_bands.py` |
| `c5_holm.py` | `c5_holm.csv`, `c5_holm_summary.csv` | `python c5_holm.py` |
| `c6_e7_figure.py` | `c6_e7_figure.csv` | `python c6_e7_figure.py` |
| `c7_cost_ranges.py` | `c7_cost_ranges.csv` | `python c7_cost_ranges.py` |

`c3_sign_counts.py` was not a file: the counts were made by a short snippet run once with the work folder as current
directory (28 Nov 20:38 KST). Its text was recovered verbatim from the operations record; the published form only adds the
folder of the file to the two paths. Run on the stored `c3_level_free.csv`, it writes `c3_sign_counts.csv` byte for byte
(checked when this folder was prepared).

## C5: p values and Holm

- The test run stored only the point and the percentile interval of each confirmatory contrast, not the bootstrap replicates.
  `c5_holm.py` recomputes the replicate vector with the same draws and windows (crossed subject x seed bootstrap of
  `b1/boot.py`, B = 10,000, `default_rng(20261110)`, seeds 20261131-33 paired by index; windows valid for every key of both
  arms) and checks that the point and interval equal the stored ones (24 of 24 equal).
- Two-sided bootstrap p = 2 min(P(D* <= 0), P(D* >= 0)), the shares taken over the finite replicates D* of the contrast,
  capped at 1. A replicate exactly at 0 counts on both sides.
- Holm step-down over the 24 contrasts at 0.05: with the p sorted, adjusted p_(k) = max over j <= k of min(1, (24 - j + 1) p_(j)).
- Notation of 0: p = 0 means that none of the 10,000 finite replicates lies at or beyond 0 on the other side; it is the
  resolution limit of the bootstrap (p < 1/10,000), not an exact zero. In the CSV it is written 0 (`0.0`); in the report tables
  it was printed 0.0000. An adjusted p of 0 follows from p = 0 and has the same meaning.
