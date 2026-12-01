# Further contrasts from stored outputs

The code that wrote `results/stored_contrasts/`: descriptive values from stored predictions, readouts, manifests and contact
signals only (no training, no inference, no face pixels). Run with the main environment from this folder.

| File | Writes | Command |
|---|---|---|
| `c1_b1_direct.py` | `c1_b1_direct.csv` (low-HR training: resampling against recorded high HRs) | `python c1_b1_direct.py` |
| `c2_source_range.py` | `c2_source_range.csv`, `c2_outside_reference_hr.csv`, `c2_target_attained.csv` (source-frame range of the low-HR items) | `python c2_source_range.py` |
| `c3_level_free.py` | `c3_level_free.csv`, `c3_checks.csv` (level-independent measures of the alignment contrasts) | `python c3_level_free.py` |
| `c3_sign_counts.py` | `c3_sign_counts.csv` (signs of the values of `c3_level_free.csv`) | `python c3_sign_counts.py` |
| `c4_phase_bands.py` | `c4_phase_bands.csv` (band-matched phase error of the resampling variants) | `python c4_phase_bands.py` |
| `c5_holm.py` | `c5_holm.csv`, `c5_holm_summary.csv` (bootstrap p values and Holm adjustment of the 24 main comparisons) | `python c5_holm.py` |
| `c6_e7_figure.py` | `c6_e7_figure.csv` (data of Fig. 1(g)) | `python c6_e7_figure.py` |
| `c7_cost_ranges.py` | `c7_cost_ranges.csv` (range of the generation-time ratio, corrected editing over plain resampling) | `python c7_cost_ranges.py` |

## p values and Holm adjustment (`c5_holm.py`)

- The main evaluation stored the point and the percentile interval of each main comparison, not the bootstrap replicates.
  `c5_holm.py` recomputes the replicate vector with the same draws and windows (crossed subject x seed bootstrap of
  `b1/boot.py`, B = 10,000, `default_rng(20261110)`, seeds 20261131-33 paired by index; windows valid for every checkpoint
  of both variants) and checks that the point and interval equal the stored ones (24 of 24 equal).
- Two-sided bootstrap p = 2 min(P(D* <= 0), P(D* >= 0)), the shares taken over the finite replicates D* of the comparison,
  capped at 1. A replicate exactly at 0 counts on both sides.
- Holm step-down over the 24 comparisons at 0.05: with the p sorted, adjusted p_(k) = max over j <= k of
  min(1, (24 - j + 1) p_(j)).
- p = 0 means that none of the 10,000 finite replicates lies at or beyond 0 on the other side: the resolution limit of the
  bootstrap (p < 1/10,000), not an exact zero; it is written 0 (`0.0`) in the CSV. An adjusted p of 0 has the same meaning.
