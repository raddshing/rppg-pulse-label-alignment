"""OPS2 7.22b B.4: pipeline check of I-1 from stored outputs (no new inference): recording-level MAE of PhysNet (0) on
UBFC-rPPG, beside the rPPG-Toolbox PURE -> UBFC-rPPG value (PhysNet, FFT, MAE 0.98 bpm).

Predictions: the stored rule-4 waveforms of the as-distributed UBFC videos (cache/rule4/waveforms/distributed/rule4,
30 fps frame units: frame k at k / 30 s, the toolbox convention), PhysNet (0) seeds 20261131-33 (st9t_PhysNet_0_*, the
confirmatory checkpoints). Reference: the contact PPG of the same frames (ground_truth.txt line 1, frames 0 .. len - 1 of
the stored waveform), DiffNormalized as the toolbox PhysNet label (src.st9g.preprocess.diff_normalize_label).
Recording HR: rPPG-Toolbox (main project copy, read only) evaluation/post_process.calculate_metric_per_video (fs 30, diff_flag True, bandpass
0.75-2.5 Hz, FFT), on prediction and label alike; MAE over the 42 recordings per seed and the mean over seeds.
Writes outputs/722/B/i1_pipeline_check.csv (refuses to overwrite). Run in the repro environment.
"""
import os
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
V = W / 'vendor' / 'st8_6ebbc9cd'
sys.path.insert(0, str(V))
sys.path.insert(0, str(Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['october_project']) / 'third_party' / 'rPPG-Toolbox'))  # read only (evaluation/post_process.py); 7.23f: machine path, see config/paths.example.json
os.environ.setdefault('ST9_NAMESPACE', 'st9g')
from evaluation.post_process import calculate_metric_per_video  # noqa: E402
from src.st9g.preprocess import diff_normalize_label  # noqa: E402

RAW = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['ubfc2_raw'])  # 7.23f: machine path, see config/paths.example.json
WAVE = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
OUT = W / 'outputs' / '722' / 'B' / 'i1_pipeline_check.csv'


def main():
    if OUT.exists():
        sys.exit(f'{OUT} exists')
    rids = sorted(os.listdir(RAW), key=lambda x: int(x[7:]))
    rows = []
    for s in (20261131, 20261132, 20261133):
        err = []
        for rid in rids:
            z = np.load(WAVE / f'{rid}.npz', allow_pickle=True)
            p = np.asarray(z[f'st9t_PhysNet_0_{s}'], np.float64)
            ppg = np.asarray([float(x) for x in (RAW / rid / 'ground_truth.txt').read_text().splitlines()[0].split()])
            y = diff_normalize_label(ppg)[:len(p)]
            hl, hp, _, _ = calculate_metric_per_video(p, y, fs=30, diff_flag=True, use_bandpass=True, hr_method="FFT")  # returns label HR, prediction HR, SNR, MACC
            err.append(abs(hp - hl))
        rows.append(dict(backbone='PhysNet', arm='(0)', seed=s, recordings=len(err), recording_MAE_bpm=float(np.mean(err)),
                         recording_MAE_median_bpm=float(np.median(err)), recordings_error_gt_3bpm=int((np.array(err) > 3).sum())))
    rows.append(dict(backbone='PhysNet', arm='(0)', seed='mean of seeds', recordings=len(rids),
                     recording_MAE_bpm=float(np.mean([r['recording_MAE_bpm'] for r in rows]))))
    rows.append(dict(backbone='PhysNet', arm='rPPG-Toolbox PURE -> UBFC-rPPG (published)', seed='', recordings='',
                     recording_MAE_bpm=0.98))
    import csv
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
