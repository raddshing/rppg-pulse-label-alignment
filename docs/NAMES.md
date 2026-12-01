# Names in the paper and in the code

The paper names follow Supplementary Table S4 of the manuscript. In the code and in the results files, a training
variant is an *arm* written in parentheses, and a comparison is a difference of two arms (front arm minus back arm).

## Training variants (arms)

| Paper | Code | Definition (short) |
|---|---|---|
| No augmentation | `(0)` | Original chunks only |
| Own augmentation (RhythmFormer) | `(0B)` | RhythmFormer's own resampling augmentation |
| Oversampling | `(os)` | The two augmented slots of a batch filled with original chunks, drawn with probability 4/7 from those at or above 100 bpm |
| Delay-rule resampling | `(i)` | Time resampling of video and label by r; label shifted by tau(r - 1) source frames |
| Lag-preserving resampling | `(i-pc)` | Time resampling; label shifted by d(r - 1) source frames |
| Plain resampling | `(i-simple)` | Time resampling of video and label without a shift |
| Delay-rule editing | `(ii)` | Pulse-rate editing with the injection +g*(t - tau) |
| Corrected editing | `(ii-pc)` | Pulse-rate editing with the injection -g*(t - d) |
| Misaligned editing | `(ii-lag)` | Injection -g*(t - tau - T*/2): corrected orientation, phase error of the delay rule |
| Partially misaligned editing, alpha = 0.25, 0.5, 0.75 | `(ii-a0.25)`, `(ii-a0.5)`, `(ii-a0.75)` | Injection -g*(t - d - alpha(tau + T*/2 - d)); pool modes `lag_frac_0.25` etc. |
| Identity edit | `(sham-pc)` | Suppression and re-quantization without an HR change |
| Recording-wise errors | `(i-R)` | Lag-preserving resampling in low-HR training with the delay-rule phase error of a paired PURE recording |
| Bin-mean errors | `(i-M)` | As recording-wise errors, each item given the circular mean of its 5-bpm target bin (also trained on PURE) |
| Bin-centered errors | `(i-D)` | As recording-wise errors, each item given its deviation from that circular mean |
| Editing, bin-mean errors | `(ii-M)` | Corrected editing delayed further by the bin's circular mean of the phase error of misaligned editing (FactorizePhys, PURE) |
| Editing, bin-centered errors | `(ii-D)` | As above, delayed by the deviation from that mean |
| Forehead and cheeks only (Suppl. Table S3, note) | `(roi-pc)` | Corrected editing injected in forehead and cheeks only (earlier design comparison) |

Suffixes of an arm name the training setting:

| Paper | Suffix | Example |
|---|---|---|
| PURE training, first augmentation pool, seeds 20261131-20261133 | (none) | `(ii-pc)` |
| Three new seeds (20261148-20261150) on the second augmentation pool | files in `results/posthoc_P/` | `(ii-pc)` with `seeds = new` |
| PhysNet-Std (standardized instead of differenced labels) | `-std` | `(ii-pc-std)` |
| MCC loss (0.6-3.3 Hz) in place of the negative Pearson term | `-mcc` | `(ii-pc-mcc)`, `(ii-pc-std-mcc)` |
| Second training corpus, all UBFC-rPPG chunks | `-ubfc` | `(ii-pc-ubfc)` |
| Low-HR training (UBFC-rPPG chunks below 100 bpm; targets 100-140 bpm), "U-low" | `-b1low` | `(i-pc-b1low)` |
| Recorded high HRs: as many chunks drawn from all chunks of the same subjects, "U-full-m" | `-b1fullm` | `(0-b1fullm)` |

Other arm codes in the results files (for example `(ii-inv)`, `(i-pc-g80)`, `(ii-pc-g)`, `(ii-pc-g2)`, `(i-rfl)`) are
development variants that the paper does not report.

## Comparisons

| Paper | Code | Difference |
|---|---|---|
| Editing gain | `C1` | `(ii-pc)-(0)` |
| Editing correction | `C2` | `(ii-pc)-(ii)` |
| Resampling correction | `C3` | `(i-pc)-(i)` |
| Editing versus resampling | `C4` | `(ii-pc)-(i-pc)` |
| Misalignment cost | | `(ii-lag)-(ii-pc)` |
| Corrected editing minus plain resampling | | `(ii-pc)-(i-simple)` |
| Resampling gain (Table III) | | `(i-simple)-(0)` |
| Misaligned minus delay-rule editing (Table III) | | `(ii-lag)-(ii)` |
| Recorded high HRs (Table III) | | `(0-b1fullm)-(0-b1low)` |
| Resampling minus recorded high HRs (Table III) | | `(i-simple-b1low)-(0-b1fullm)` |
| Shared phase error (Table IV) | | `(i-M)-(i-pc)`; editing: `(ii-M)-(ii-pc)` |
| Varying phase error (Table IV) | | `(i-D)-(i-pc)`; editing: `(ii-D)-(ii-pc)` |
| Both (recording-wise, misaligned) (Table IV) | | `(i-R)-(i-pc)`; editing: `(ii-lag)-(ii-pc)` |
| Interaction (Table IV) | | `(i-R)-(i-M)-(i-D)+(i-pc)`; editing: `(ii-lag)-(ii-M)-(ii-D)+(ii-pc)` |

In the low-HR training files the arms carry their suffix, e.g. `(i-R-b1low)-(i-pc-b1low)`.

## Backbones, test sets and measures

| Paper | In the results files |
|---|---|
| PhysNet | `PhysNet` |
| FactorizePhys | `FactorizePhys (matched)`, `FPm`: FactorizePhys trained on the same chunks and pools as the other backbones ("matched") |
| RhythmFormer | `RhythmFormer` |
| MMPD-B (primary test set) | `MMPD-B`; `MMPD` with population `Qstar` in `results/test_run/` |
| MCD-test (test half of MCD-rPPG) | `MCD-rPPG test`; `MCD` with population `draft_rule` |
| VIPL-HR primary set (external) | `VIPL-HR`, population `primary`; secondary set: `secondary` |
| MMPD-A, MCD-dev (development) | `MMPD-A`, `MCD-dev` |
| Primary band 0.6-3.3 Hz; narrow band 0.75-2.5 Hz | layer `HAR`; layer `L0` |
| High-HR, low-HR, all-window MAE | `MAE_high`, `MAE_low`, `MAE_all` (reference at least 100 bpm, below 100 bpm, all windows) |
| Hit rate (readout within one bin, 3.515625 bpm) | `hit_high`; `hit_rate_high`, `hit_rate_low`, `hit_rate_all` |
| Rank correlation within high-HR windows | `spearman_high`, `kendall_high` |
| AUROC of the readout for high-HR references | `AUROC` |
| Readouts at half the reference HR; output SNR at the reference HR | `half_HR_rate_*`; `SNR_*` |
| Windows read near the 2.5-Hz key-frame frequency | `line_*` |
| Mean signed error | `signed_error_high`, `signed_error_low`, `signed_error_all` |
| 95% interval | `ci_lo`, `ci_hi` (percentile interval of the crossed bootstrap over subjects and seeds, 10,000 resamples) |
