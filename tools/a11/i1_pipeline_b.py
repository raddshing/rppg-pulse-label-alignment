"""OPS2 7.23 5.3 (b): the UBFC-rPPG recordings on which PhysNet (0) (seeds 20261131-33, stored rule-4 waveforms, 30-fps frame
units) errs by more than 3 bpm at recording level (rPPG-Toolbox calculate_metric_per_video, FFT; as tools/a11/i1_pipeline_check.py),
described without recording IDs: per seed the count; per recording-seed cell the prediction / reference ratio class (~0.5:
|q - 0.5| < 0.08; ~2: |q - 2| < 0.15; other); per recording the reference HR band of the recording and the share of its
frame-unit windows (rule-4 windows) that are verified (no defect, three estimators agree); the same two for the other
recordings. Writes outputs/723/B/i1_pipeline_b.csv (refuses to overwrite). Repro environment."""
import csv
import os
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'vendor' / 'st8_6ebbc9cd'))
sys.path.insert(0, str(Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['october_project']) / 'third_party' / 'rPPG-Toolbox'))  # 7.23f: machine path, see config/paths.example.json
os.environ.setdefault('ST9_NAMESPACE', 'st9g')
from evaluation.post_process import calculate_metric_per_video  # noqa: E402
from src.st9g.preprocess import diff_normalize_label  # noqa: E402

RAW = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['ubfc2_raw'])  # 7.23f: machine path, see config/paths.example.json
WAVE = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
OUT = W / 'outputs' / '723' / 'B' / 'i1_pipeline_b.csv'
BANDS = [('< 80', 0, 80), ('80-100', 80, 100), ('100-120', 100, 120), ('>= 120', 120, 1e9)]


def main():
    if OUT.exists():
        sys.exit('exists')
    rids = sorted(os.listdir(RAW), key=lambda x: int(x[7:]))
    win = {}
    for r in csv.DictReader(open(W / 'cache' / 'a11' / 'i1' / 'windows_frame_units.csv', newline='')):
        win.setdefault(r['recording_id'], []).append(r['verified'] == 'True')
    cells = {}
    for s in (20261131, 20261132, 20261133):
        for rid in rids:
            p = np.asarray(np.load(WAVE / f'{rid}.npz', allow_pickle=True)[f'st9t_PhysNet_0_{s}'], np.float64)
            ppg = np.asarray([float(x) for x in (RAW / rid / 'ground_truth.txt').read_text().splitlines()[0].split()])
            hl, hp, _, _ = calculate_metric_per_video(p, diff_normalize_label(ppg)[:len(p)], fs=30, diff_flag=True,
                                                       use_bandpass=True, hr_method='FFT')
            cells[(rid, s)] = (hl, hp)
    bad = {rid for (rid, s), (hl, hp) in cells.items() if abs(hp - hl) > 3}
    rows = []
    for s in (20261131, 20261132, 20261133):
        cl = {'~0.5': 0, '~2': 0, 'other': 0}
        for rid in rids:
            hl, hp = cells[(rid, s)]
            if abs(hp - hl) > 3:
                q = hp / hl
                cl['~0.5' if abs(q - .5) < .08 else '~2' if abs(q - 2) < .15 else 'other'] += 1
        rows.append(dict(part='per seed', group=f'seed {s}', recordings_error_gt_3bpm=sum(cl.values()),
                         ratio_about_half=cl['~0.5'], ratio_about_2=cl['~2'], ratio_other=cl['other'],
                         below_reference=sum(cells[(r, s)][1] < cells[(r, s)][0] - 3 for r in rids),
                         above_reference=sum(cells[(r, s)][1] > cells[(r, s)][0] + 3 for r in rids)))
    for grp, members in (('recordings with an error > 3 bpm in at least one seed', bad),
                         ('in all three seeds', {r for r in bad if all(abs(cells[(r, s)][1] - cells[(r, s)][0]) > 3
                                                                       for s in (20261131, 20261132, 20261133))}),
                         ('other recordings', set(rids) - bad)):
        hl = np.array([cells[(r, 20261131)][0] for r in members])
        vs = np.array([np.mean(win[r]) for r in members])
        rows.append(dict(part='per recording', group=grp, recordings=len(members),
                         **{f'reference_HR_{n}': int(((hl >= lo) & (hl < hi)).sum()) for n, lo, hi in BANDS},
                         verified_window_share_median=float(np.median(vs)), verified_window_share_min=float(vs.min()),
                         recordings_all_windows_verified=int((vs == 1).sum())))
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
