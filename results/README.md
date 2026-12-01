# Aggregate results

Every file here holds aggregate values only: means, differences, intervals, counts and rates over windows, recordings,
subjects or seeds. There are no window-level values, no recording or subject identifiers and no signals. Names of variants,
comparisons and measures: `docs/NAMES.md`; which file and line holds each number of the paper: `docs/PAPER_MAP.md` and
`docs/PAPER_MAP_VALUES.csv`; the tables of the paper are rebuilt from these files by `python tools/make_tables.py`.

Common columns. `point`: estimate; `ci_lo`, `ci_hi`: 95% percentile interval of the crossed bootstrap over subjects and seeds
(10,000 resamples, seed 20261110); `windows`, `subjects`: the windows and subjects of the comparison (windows with valid
predictions from all checkpoints involved); `metric`: see `docs/NAMES.md`; `seeds`: number of training seeds averaged. In
`results/test_run/` the column `grade` is a descriptive label of the interval (`eval5/stage3_analyze.py`) and `values_only`
marks values reported without a label.

| Folder | Contents | Code |
|---|---|---|
| `test_run/` | Main evaluation of the PURE-trained variants (three seeds) on MMPD-B (`MMPD-B/`) and MCD-test (`MCD-test/`): arms, the four main comparisons (`confirmatory.csv`), further comparisons (`secondary.csv`), sensitivity analyses, references at or above 120 bpm, HR bins, recording-level scores (`benchmark.csv`), constant predictors; `saved_output_analyses/`: analyses of the stored predictions (hit rate and half-HR readouts, level corrections fitted on development data, output SNR, motion conditions, within-subject pairs, Bonferroni-adjusted intervals, RhythmFormer's own augmentation) | `eval5/`, `tools/posthoc701/`, `tools/posthoc702/`, `tools/posthoc703/` |
| `vipl/` | External set VIPL-HR: primary set (`primary_c1/`), secondary checkpoints and settings (`secondary_checkpoints_c2/`), pulse wave at 60 Hz as reference (`A8_sensitivity/`), recordings excluded by the predefined rules and the check of the pulse-wave rate (`stage_a/`), windows with predictions from every checkpoint (`common_support.csv`) | `eval5/vipl.py`, `eval5/vipl_c.py`, `eval5/vipl_a8.py` |
| `posthoc_704/` | PhysNet-Std and MCC loss (Fig. 3(b)); development and test sets | `tools/analysis_704.py` |
| `posthoc_R/` | RhythmFormer with the MCC term | `tools/analysis_704b.py r` |
| `posthoc_P/` | Three new seeds on the second augmentation pool, and all six seeds (Suppl. Table S1) | `tools/analysis_704b.py p` |
| `a9/` | UBFC-rPPG as a second training corpus, all chunks (`e1_*`; Table III, top); new seeds and own augmentation on VIPL-HR (`e2e3/`); oversampling, second pool and partially misaligned editing (`e467/`: E4, E6, E7); analyses of the stored predictions on VIPL-HR and of the edited pulse (`item8/`) | `train/gen_ubfc*.py`, `train/train_ubfc.py`, `train/train_e4.py`, `train/gen_pool_frac.py`, `tools/a9_eval/`, `tools/a9_8/` |
| `a10/` | Low-HR training on UBFC-rPPG (chunks below 100 bpm) and recorded high HRs (Table III, middle); training sets (`B1_training_sets.csv`) | `tools/a10/` |
| `a11/` | PURE's phase errors imposed in low-HR training: recording-wise and bin-mean errors (`t1/`); the PURE checkpoints evaluated on UBFC-rPPG (`i1/`) | `tools/a11/` |
| `a12/` | Bin-centered errors (low-HR training, PhysNet and FactorizePhys, six seeds) and the split of the phase error of editing (FactorizePhys, PURE, six seeds): Table IV (`eval/`); design tables of the labels and pools (`design/`); checks of the labels and pools before training (`checks/`) | `tools/a12/`, `train/gen_pool_a12.py`, `audit/editor_a12.py` |
| `supplement/` | Recording-level metrics (Suppl. Table S5), RMSE and correlation of Table I (`std_window_*`), all PURE-trained variants (Suppl. Table S6), waveform of the contact signal (Suppl. Table S2, last rows) | `tools/a12/std_metrics.py`, `tools/a12/all_arms.py`, `tools/a12/polarity.py` |
| `audit/` | Polarity and delay of the facial pulse relative to the contact signal (PURE and three further corpora, harmonic phase), phase of the injected pulse of the pool items, editor validity checks | `audit/`, `tools/audit_cross*.py`, `tools/posthoc703/` |
| `figures/` | Data of Fig. 1(e), 1(f), 3 and 4 (Fig. 1(g): `stored_contrasts/c6_e7_figure.csv`) | `tools/export_697.py`, `tools/vipl_fig4.py` |
| `dev_diagnostics/` | Diagnostics on the development sets (MMPD-A, MCD-dev): key-frame line, loss swap, label distributions, blur, frame spectra, re-encoding, PhysNet-Std, replicates | `tools/rule*.py`, `tools/blur_*.py`, `tools/keyframe_*.py`, `tools/frame_spectra.py`, `tools/replicate_*.py` |
| `reaggregation/` | Re-aggregations of stored outputs: seed signs, generation cost per pool item, lag slope of the pool items, misaligned minus delay-rule editing with UBFC-rPPG training, the UBFC-rPPG editor check with d = 1 | `tools/reaggregation/` |
| `stored_contrasts/` | Further contrasts from stored outputs: low-HR training against recorded high HRs, source range of the low-HR items, level-free measures, phase error by band, Holm adjustment, data of Fig. 1(g), ranges of generation cost | `tools/stored_contrasts/` |
| `label_phase_and_bands/` | Label phases by target band and their bin fit, metrics at or above 120 bpm, label conditions, direct contrasts, Holm adjustment and subjects weighted equally, output phase, the rPPG-Toolbox reference value on UBFC-rPPG | `tools/label_phase_and_bands/` |
| `postexercise_counts/` | High-HR windows from recordings after exercise (or during walking) per test set | `tools/postexercise_counts/` |
| `exercise_strata/` | Main comparisons within the recordings before and after exercise | `tools/exercise_strata/` |
