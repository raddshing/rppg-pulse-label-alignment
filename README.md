# Pulse–Label Alignment in Heart-Rate Range Augmentation for Remote Photoplethysmography

Code and aggregate results of the paper.

On difficult cross-dataset videos, remote photoplethysmography (rPPG) networks underestimate high heart rates (HRs), which
are rare in their training data. HR range augmentation supplies them, provided the augmented pulse stays aligned with its
label. A delay rule fitted by signed correlation can mistake a negative polarity of the facial pulse for a half-period
delay and then gives augmented pulses a phase error that grows with the ratio of the new to the original HR. We audited and
corrected polarity and delay on the training corpus and compared aligned and misaligned pulse-rate editing and time
resampling with PhysNet, FactorizePhys and RhythmFormer, trained on PURE (and, as a second training corpus, UBFC-rPPG) and
tested on MMPD, MCD-rPPG and VIPL-HR, the last not used during development. This repository holds the editor, the audits,
the generation of the augmentation pools and labels, the training settings, the HR readout and evaluation with the crossed
bootstrap, and the aggregate results behind every table and figure of the paper.

## What is in this repository

| Path | Contents |
|---|---|
| `audit/` | Pulse-rate editor as used for the pools (`editor_pc.py`: notch at f0 and 2f0, injection with polarity s and delay d, stochastic rounding; `editor_frac.py`: partially misaligned injection; `editor_a12.py`: injections that split the phase error), its validity check (`a2_validity_ubfc.py`), the delay audit (`a3_i_lag.py`) and the inference server of the pool checks |
| `src/`, `vendor/st8_6ebbc9cd/` | Code of the first experiments, as archived: editor (`st9e/editor.py`, masks, notch, calibration in the model input view), time resampling (`st9e/temporal.py`, `st9e/generator.py`), training chunks, target plans and pools (`st9g/`, `st30g/`, `st12c/`), training (`st9t/`, `st30t/`, `st12c/`), HR readout (`eval/`, `st11x/`), MCD-rPPG windows (`st5c/`), MMPD signal-defect map (`st3/c4.py`). `vendor/` is the snapshot imported by the later code |
| `train/` | Pool generation and label shifts of the later experiments (`gen_pool.py`, `gen_p2.py` second pool, `gen_pool_frac.py`, `gen_ubfc.py`, `gen_ubfc_ii.py`, `gen_pool_a12.py`), training wrappers of rPPG-Toolbox (`train_704.py`, `train_704r.py`, `train_pc.py`, `train_ubfc.py`, `train_e4.py` oversampling), the MCC loss (`mcc_loss.py`, `rhythm_mcc.py`) |
| `eval5/` | Evaluation: windows, reference HR and its verification (`stage1_reference.py`), predicted waveforms of every checkpoint (`stage2_predict.py`, `server.py`), readout and analysis (`stage3_check.py`, `stage3_analyze.py`), recording-level scores (`benchmark.py`), VIPL-HR (`vipl.py`, `vipl_c.py`, `vipl_a8.py`) |
| `evaluation/`, `b1/` | Crossed bootstrap over subjects and seeds (10,000 resamples, `default_rng(20261110)`) and the metric functions |
| `tools/` | Analyses of the stored outputs, audits across corpora, design and checks of each experiment (`a9_eval/`, `a9_8/`, `a10/`, `a11/`, `a12/`, `posthoc70*/`, `reaggregation/`, `stored_contrasts/`, `label_phase_and_bands/`, `postexercise_counts/`, `exercise_strata/`), figure data, `make_tables.py` (tables of the paper from `results/`), `make_checkpoint_index.py`, `splits/mmpd_split.py` |
| `results/` | Aggregate results (`results/README.md`) |
| `settings/` | Pool and training settings of the archived runs |
| `docs/` | `NAMES.md` (names in the paper and in the code), `PAPER_MAP.md` and `PAPER_MAP_VALUES.csv` (each number of the paper: file and line), `SEEDS.csv` |
| `requirements/` | Package lists of the two Python environments (versions pinned) |
| `config/paths.example.json` | Paths of a machine (copy to `config/paths.json`) |

Not in this repository: data of any dataset, values per window, recording or subject identifiers, face pixels or anything
derived from them (crops, edited videos, augmentation pools), model checkpoints, and the files of rPPG-Toolbox.

## Data

PURE, UBFC-rPPG, MMPD, MCD-rPPG and VIPL-HR must be obtained from their providers under their licences; none of them is
distributed here. Place them in `data/` (not committed), copy `config/paths.example.json` to `config/paths.json` and set
`pure_raw`, `ubfc2_raw` (UBFC-rPPG DATASET_2), `mmpd_raw`, `mcd_raw` and the programs. The modules in `src/` also read
`PULSE_EDIT_ROOT` (default: the repository root), `PULSE_EDIT_CACHE` (default `cache/`) and `PULSE_EDIT_MMPD_ROOT`.

* PURE: training on subjects 01-08 (all their recordings).
* MMPD: split by subject into MMPD-A (development, 11 subjects) and MMPD-B (test, 22) by skin type:
  `python tools/splits/mmpd_split.py <MMPD root>` writes `config/mmpd_split.csv`, read by the code (rule in the script).
* MCD-rPPG: split by subject into a development and a test half, using reference signals and metadata only: the subjects
  are divided into those with and those without a time-supported reference window of at least 100 bpm; within each group
  they are ordered by the SHA-256 of the UTF-8 subject ID and assigned alternately to the development and the test half.
  The code reads the list of recordings with their half from `config/mcd_split_recordings.csv`
  (columns `recording_id, subject_id, state, split`).
* VIPL-HR: the original zip files; primary set: recordings of the two visible-light cameras with frame times; secondary
  set: smartphone; the exclusion rules are applied by `eval5/vipl.py a`.

## Environment

Two Python environments were used on Linux x86_64 with NVIDIA RTX 3090 GPUs:

| Environment | Used for | Python | Package list |
|---|---|---|---|
| main | audits, pool generation, readouts, references, bootstrap and all analyses, figure data | 3.11 | `requirements/main.txt` |
| repro | training and inference (rPPG-Toolbox code) | 3.8 | `requirements/repro.txt` |

`pip install -r requirements/<name>.txt` into an environment of that Python version (CUDA builds of torch from the PyTorch
index). rPPG-Toolbox at commit `b7500b8` is expected in `third_party/rPPG-Toolbox/`; the training code changes only the
parts named in the wrappers (`train/train_pc.py`: batches of two original chunks and two pool items, fixed step counts,
the last checkpoint; the MCC loss in place of the negative Pearson term where stated). Bit-for-bit agreement of checkpoints
and predictions was obtained on this hardware and software only; FactorizePhys standardizes its outputs over the inference
batch, so its batching matters. Seeds and random keys: `docs/SEEDS.csv`.

## Reproduction order

`python` is the main environment, `python_repro` the repro environment; every command is run from the repository root.

1. **Data preparation.** Splits (above); PURE training chunks (`src/st9g/originals.py`, `src/st30g/fpm_originals.py`,
   `src/st12c/rhythm_originals.py`); UBFC-rPPG chunk lists and pool plans (`tools/t709b_ubfc_manifests.py`; low-HR training:
   `tools/a10/b1_plan.py`, `tools/a10/b1_ufullm_v2.py`).
2. **Audits.** Polarity and delay on PURE (`audit/a3_i_lag.py`) and across corpora (`tools/audit_cross.py`,
   `tools/audit_cross_summary.py`), harmonic phase (`tools/posthoc703/`), waveform of the contact signal
   (`tools/a12/polarity.py`); editor validity in the model input view (`audit/a2_validity_ubfc.py`,
   `tools/t709b_validity_report.py`; decision rule `vendor/st8_6ebbc9cd/src/st9e/brange.py`). A self-contained audit of any
   corpus (videos and contact signals in, one row of Table S2 out) with a checklist: `tools/pulse_audit/`.
3. **Augmentation pools and labels** (four items per chunk, targets 70-140 bpm, shared by the seeds). PURE:
   `src/st9g/target_plan.py`, `src/st9g/pool.py`, `src/st30g/pool_A.py`, `src/st12c/rhythm_pool.py` (first experiments);
   corrected and misaligned editing and the resampling variants `python -B -s train/gen_pool.py <PhysNet|FPm|RhythmFormer>
   <modes> <out>`; second pool `train/gen_p2.py`; partially misaligned editing `train/gen_pool_frac.py FPm
   lag_frac_0.25,lag_frac_0.5,lag_frac_0.75 <out>`; editing with bin-mean or bin-centered errors `train/gen_pool_a12.py FPm
   a12_M,a12_D <out>`. UBFC-rPPG: `train/gen_ubfc.py`, `train/gen_ubfc_ii.py`, `tools/a10/gen_b1.py`; labels with PURE's
   phase errors `tools/a11/t1_design.py`, `tools/a11/t1_labels_v2.py`, bin-centered errors `tools/a12/id_design.py`,
   `tools/a12/e1_labels.py`. Checks before training: `tools/p2_label_check.py`, `tools/a12/e2_pool_check.py`,
   `tools/a12/e1_input_check.py`, `tools/ubfc_tensor_check.py`.
4. **Training** (batch of four: two original chunks and two pool items; PhysNet 5,580, RhythmFormer 4,470, FactorizePhys
   1,490 steps; the last checkpoint). PURE: `OPS2_ARM=<i|ii> python_repro -B -s train/train_704.py <backbone> <seed>
   <pool manifest> <out>` (RhythmFormer with the MCC term: `train/train_704r.py`; oversampling: `train/train_e4.py`; first
   experiments: `src/st9t/train.py`, `src/st30t/train.py`, `src/st12c/rhythm_train_v2.py` with `settings/`). UBFC-rPPG:
   `train/train_ubfc.py` (all chunks), `tools/a10/train_b1.py <backbone> <seed> U_low|U_full_m <manifest> <out>` (low-HR
   training).
5. **Inference.** List the checkpoints (`backbone, arm, seed, path`) and run `python tools/make_checkpoint_index.py <list>
   checkpoints/`. Windows and references: `python -B -s eval5/stage1_reference.py --dataset MMPD|MCD ...`; predicted
   waveforms: `python_repro -B -s eval5/stage2_predict.py --dataset MMPD|MCD --manifest checkpoints/manifest.csv
   --checkpoint-index checkpoints/checkpoint_index.csv ...` (`--help` lists the inputs: subject list, MMPD input plans or
   MCD-rPPG recording list, `--vendor vendor/st8_6ebbc9cd`); VIPL-HR: `eval5/vipl.py a` then `b`; UBFC-rPPG as a test set:
   `tools/a11/i1_infer.py main <out>`. Inference is deterministic; a repeat pass gives identical files.
6. **Analysis.** Readout (one 10-s window, 300 samples at 30 Hz; detrending, band-pass 0.6-3.3 Hz, 512-point periodogram,
   highest peak), reference verification and the crossed bootstrap: `eval5/stage3_check.py`, `eval5/stage3_analyze.py`
   (main comparisons), `eval5/vipl_c.py` (VIPL-HR), `tools/analysis_704.py` and `tools/analysis_704b.py p|r` (settings, new
   seeds), `tools/a9_eval/a9_groups.py`, `tools/a10/b1_groups.py`, `tools/a11/t1_eval.py`, `tools/a11/i1_analysis.py`,
   `tools/a12/e_eval.py`; recording-level metrics and all variants `tools/a12/std_metrics.py`, `tools/a12/all_arms.py`;
   analyses of the stored outputs `tools/posthoc701/` ... `tools/posthoc703/`, `tools/a9_8/`, `tools/reaggregation/`,
   `tools/stored_contrasts/`, `tools/label_phase_and_bands/`, `tools/postexercise_counts/`, `tools/exercise_strata/`.
7. **Tables.** `python tools/make_tables.py` rebuilds Tables I-IV and S1-S6 from `results/` (standard library only).

The tools write to `outputs/` and `cache/` under the repository root (not committed); output folder names in the scripts
(for example `outputs/704/`, `cache/a12/`) are those of the runs that produced the results.

### Environment variables

The scripts read these variables (names as in the runs that produced the results; unset means the default):

| Variable | Read by | Meaning |
|---|---|---|
| `OPS2_ARM` | `train/train_704.py`, `train/train_pc.py` | Augmented stream of a training run: `ii` (editing pool, default) or `i` (time-resampling pool); the pool manifest argument gives the variant |
| `OPS2_704_ARM` | `train/train_704.py` | `0`: no augmentation (four original chunks per step, no pool) |
| `OPS2_704_LOSS` | `train/train_704.py` | `mcc`: MCC loss (0.6-3.3 Hz) in place of the negative Pearson term; unset or `pearson`: unchanged |
| `OPS2_LABEL_REPR` | `train/train_704.py`, `train/u8_store.py` | `std_cumsum`: PhysNet-Std (standardized instead of differenced labels) |
| `OPS2_LOSS` | `train/train_pc.py` | `rf_author`: PhysNet trained with the RhythmFormer authors' loss (development loss swap) |
| `OPS2_LR_FACTOR` | `train/train_pc.py` | Factor applied to the learning rate (replicate runs of the development diagnostics) |
| `OPS2_PARTIAL_POOL` | `train/train_pc.py` | `1`: only the pool items that the sampler draws exist (equivalence check) |
| `OPS2_DATA_WORKERS` | `train/train_pc.py`, `train/train_704.py` | Data-loader workers (default 4) |
| `OPS2_THREADS` | training and inference | `one` (default): one BLAS/OpenMP thread; `default`: library default |
| `OPS2_WORKERS` | pool generation, audits | Worker processes |
| `OPS2_POOL_COMPRESS` | `train/u8_store.py` | Storage of the uint8 pool items: `0` (none), `1`, `delta-zlib` |
| `OPS2_UBFC_NOTCH` | `audit/a2_validity_ubfc.py` | Notch of the UBFC-rPPG editor check: `source` (f0, 2f0) or `target` (also f*, 2f*) |
| `OPS2_GPU` | `audit/infer_client.py` | GPU of the inference server |
| `OPS2_CUDNN_DETERMINISTIC` | `audit/infer_server.py` | `1` (default): deterministic cuDNN; `0` only for the batch check |
| `OPS2_DIAG_MD_INFERENCE` | `audit/infer_server.py` | FactorizePhys FSAM at inference on (`1`) or off (`0`); diagnostic only |
| `OPS2_OUT1B` | `b1/analyze.py` | Folder of the development readouts |
| `OPS2_MCD_CACHE`, `OPS2_RULE4_COND` | `tools/rule4_infer.py` | Output folder and condition of the re-encoding diagnostic (rule 4) |
| `OPS2_KEYFRAME_OUT`, `OPS2_BLUR_*`, `OPS2_LAB_ITEMS`, `OPS2_IPC_VALIDATE` | development diagnostics | Output folders, input lists and test subsets of these diagnostics |
| `OPS2_ALERT` | `tools/p2_label_check.py` | File to which a failed label check is appended |

## Names and numbers

* `docs/NAMES.md`: the names of the paper (Supplementary Table S4) and those of the code and the results files, e.g.
  corrected editing = `(ii-pc)`, editing gain = `C1` = `(ii-pc)-(0)`.
* `docs/PAPER_MAP.md`, `docs/PAPER_MAP_VALUES.csv`: every number of the tables, figures and text and the file and line
  that hold it.

## Citation

```bibtex
@article{pulse_label_alignment,
  title   = {Pulse--Label Alignment in Heart-Rate Range Augmentation for Remote Photoplethysmography},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {[Year]},
  note    = {[To be completed]}
}
```

## Licence

Code: MIT (`LICENSE`), except third-party code (everything under `vendor/` that comes from third parties and the files
listed in `LICENSE`), which keeps the licence of its source. The datasets keep the licences and terms of their providers.
