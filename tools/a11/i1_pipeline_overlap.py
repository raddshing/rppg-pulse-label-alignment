"""OPS2 7.23b 2 / A11 9e: recordings on which the released rPPG-Toolbox PhysNet weights (our UBFC-rPPG path, stored waveforms of
tools/a11/i1_toolbox.py) err by more than 3 bpm at recording level, against those of our PhysNet (0) seeds (stored rule-4
waveforms); counts only, no recording IDs; recording HR as tools/a11/i1_pipeline_check.py. Writes outputs/723/B/i1_pipeline_overlap.csv."""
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
OUT = W / 'outputs' / '723' / 'B' / 'i1_pipeline_overlap.csv'


def hr(folder, key, rid):
    p = np.asarray(np.load(folder / f'{rid}.npz', allow_pickle=True)[key], np.float64)
    ppg = np.asarray([float(x) for x in (RAW / rid / 'ground_truth.txt').read_text().splitlines()[0].split()])
    hl, hp, _, _ = calculate_metric_per_video(p, diff_normalize_label(ppg)[:len(p)], fs=30, diff_flag=True, use_bandpass=True,
                                               hr_method='FFT')
    return hl, hp


def main():
    if OUT.exists():
        sys.exit('exists')
    rids = sorted(os.listdir(RAW), key=lambda x: int(x[7:]))
    tb = {r: hr(W / 'cache' / 'a11' / 'i1_toolbox' / 'waveforms' / 'distributed' / 'rule4',
                'rPPG-Toolbox_b7500b8_PURE_PhysNet_DiffNormalized', r) for r in rids}
    ours = {s: {r: hr(W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4', f'st9t_PhysNet_0_{s}', r) for r in rids}
            for s in (20261131, 20261132, 20261133)}
    bad_tb = {r for r, (l, p) in tb.items() if abs(p - l) > 3}
    bad = {s: {r for r, (l, p) in o.items() if abs(p - l) > 3} for s, o in ours.items()}
    err = sorted(abs(p - l) for r, (l, p) in tb.items() if r in bad_tb)
    rows = [dict(quantity='recordings with an error > 3 bpm, released weights', value=len(bad_tb)),
            dict(quantity='of these, also > 3 bpm for our PhysNet (0) seed 20261131 / 20261132 / 20261133',
                 value=' / '.join(str(len(bad_tb & bad[s])) for s in bad)),
            dict(quantity='of these, > 3 bpm for at least one of our seeds', value=len(bad_tb & set().union(*bad.values()))),
            dict(quantity='errors of these recordings, released weights (bpm, ascending)', value='; '.join(f'{e:.1f}' for e in err)),
            dict(quantity='recording MAE of the released weights without the largest error (bpm)',
                 value=f"{(sum(abs(p - l) for l, p in tb.values()) - max(err)) / len(rids):.2f}")]
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['quantity', 'value'])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
