"""Collects the aggregate outputs of tools/label_phase_and_bands/ (outputs/724/A, outputs/724/B) into the result files of
results/label_phase_and_bands/ and the report bundle: the three backbone groups concatenated, integer counts written as
integers, the point-only checks in their own files; values unchanged (no rounding). Server-only per-recording files are
not read. Writes outputs/724/results/*.csv (refuses to overwrite).
"""
import json
import sys
from pathlib import Path

import pandas as pd

W = Path(__file__).resolve().parents[2]
A, B = W / 'outputs' / '724' / 'A', W / 'outputs' / '724' / 'B'
OUT = W / 'outputs' / '724' / 'results'
GROUPS = ('T1_PhysNet', 'T1_FPm', 'T1_RhythmFormer')


def ints(d, cols):
    for c in cols:
        if c in d:
            d[c] = d[c].astype('Int64')
    return d


def main():
    if OUT.exists():
        sys.exit(f'{OUT} exists')
    out = {}
    a1 = pd.concat([pd.read_csv(A / 'a1' / g / 'a1_band_metrics.csv') for g in GROUPS], ignore_index=True)
    chk = a1[a1.metric.eq('check')]
    out['a1_band_metrics.csv'] = ints(a1[~a1.metric.eq('check')].copy(), ['seeds', 'paired_windows', 'windows', 'subjects'])
    out['a1_checks.csv'] = ints(chk[['dataset', 'backbone', 'name', 'contrast', 'seeds', 'paired_windows']].assign(
        check='the two bands together (every high-HR window) reproduce the m_all point values of MAE, hit rate, signed error '
              'and Spearman on the same windows', passed=chk.point.eq(1.0).to_numpy()), ['seeds', 'paired_windows'])
    lab = A / 'labels'
    out['a2_label_phase_bands.csv'] = pd.read_csv(lab / 'a2_bands.csv')
    out['a2_label_checks_copied.csv'] = pd.read_csv(lab / 'a2_checks_copied.csv')
    out['a3_bin_fit.csv'] = pd.read_csv(lab / 'a3_fit.csv')
    out['a3_recording_components.csv'] = pd.read_csv(lab / 'a3_recording_components.csv')
    out['a3_deviation.csv'] = pd.read_csv(lab / 'a3_deviation.csv')
    out['a23_item_checks.csv'] = pd.read_csv(lab / 'a23_item_checks.csv')
    s = A / 'summary'
    out['a4_conditions.csv'] = pd.read_csv(s / 'a4_conditions.csv')
    out['a4_counts.csv'] = pd.read_csv(s / 'a4_counts.csv')
    a45 = pd.concat([pd.read_csv(A / 'a45' / g / 'a45_contrasts.csv') for g in GROUPS], ignore_index=True)
    a5 = a45[a45.item.eq('A5') & a45.metric.isin(['MAE_high', 'hit_high', 'MAE_all'])]
    out['a5_direct_contrasts.csv'] = a5.drop(columns=['item', 'experiment']).reset_index(drop=True)
    out['a6_subject_equal.csv'] = pd.read_csv(s / 'a6_subject_equal.csv')
    out['a6_holm.csv'] = pd.read_csv(s / 'a6_holm.csv')
    out['a7_output_phase_sample.csv'] = pd.read_csv(s / 'a7_output_phase_sample.csv')
    rows = []
    for p in ('ours', 'toolbox'):
        j = json.loads((B / f'b1_{p}.json').read_text())
        rows.append(dict(path=p, module=j['module'], location_key=j['location_key'], location=j['location'], sha256=j['sha256'],
                         scipy=j['scipy'], numpy=j['numpy'], call_arguments=json.dumps(j['call_arguments']),
                         filter_order=j['filter_order'], filter_type=j['filter_type'], filtfilt=j['filtfilt'],
                         filter_cutoff_hz=' - '.join(f'{x:g}' for x in j['filter_cutoff_hz']),
                         filter_cutoff_normalised=' - '.join(f'{x:g}' for x in j['filter_calls'][0]['Wn_normalised']),
                         fft_search_hz='; '.join(' - '.join(f'{x:g}' for x in r) for r in j['fft_search_hz']),
                         wrapped_call_equals_plain_call=j['wrapped_equals_plain']))
    out['b1_import_paths.csv'] = pd.DataFrame(rows)
    out['b2_b3_recording_mae.csv'] = pd.concat([pd.read_csv(B / f'b2_{p}.csv') for p in ('ours', 'toolbox')], ignore_index=True)
    out['b2_b3_recording_mae.csv'] = ints(out['b2_b3_recording_mae.csv'], ['recordings', 'recordings_error_gt_3bpm',
                                                                         'recordings_without_largest', 'seeds'])
    for k in ('a1_band_metrics.csv', 'a6_subject_equal.csv', 'a6_holm.csv'):
        assert not out[k].filter(regex='recording_id|subject_id|window_id').shape[1], k
    OUT.mkdir(parents=True)
    for k, d in out.items():
        d.to_csv(OUT / k, index=False)
        print(k, len(d))


if __name__ == '__main__':
    main()
