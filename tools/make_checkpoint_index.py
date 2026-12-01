"""Manifest and checkpoint index of trained checkpoints, for the inference entry points (eval5/stage2_predict.py,
eval5/vipl.py b, tools/a11/i1_infer.py) and the scripts that read checkpoints/manifest.csv.

Input: a CSV with columns backbone, arm, seed, path (one trained checkpoint per row; backbone PhysNet, RhythmFormer or
FactorizePhys-matched; arm as in docs/NAMES.md, e.g. (ii-pc)). Writes OUT/manifest.csv (kind, backbone, arm, seed, n,
sha256) and OUT/checkpoint_index.csv (set, backbone, arm, seed, path, run_id, source); the SHA-256 is computed from each
file, and stage2_predict.py checks it again before loading. run_id is the name of the checkpoint's folder unless the input
gives a column run_id (the run name stored in the checkpoint, which the inference server compares).

Usage: python tools/make_checkpoint_index.py CHECKPOINTS.csv OUT [--set exploratory]
"""
import argparse
import csv
import hashlib
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints'), ap.add_argument('out'), ap.add_argument('--set', default='exploratory')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.checkpoints, newline='')))
    keys = [(r['backbone'], r['arm'], r['seed']) for r in rows]
    assert len(keys) == len(set(keys)), 'a (backbone, arm, seed) appears twice'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man, idx = [], []
    for r in rows:
        man.append(dict(kind='checkpoint', backbone=r['backbone'], arm=r['arm'], seed=r['seed'], n='', sha256=sha256(r['path'])))
        idx.append(dict(set=a.set, backbone=r['backbone'], arm=r['arm'], seed=r['seed'], path=r['path'],
                        run_id=r.get('run_id') or Path(r['path']).parent.name, source='tools/make_checkpoint_index.py'))
    for name, data in (('manifest.csv', man), ('checkpoint_index.csv', idx)):
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    print(f'{len(rows)} checkpoints -> {out}/manifest.csv, {out}/checkpoint_index.csv')


if __name__ == '__main__':
    main()
