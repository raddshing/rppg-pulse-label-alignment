"""OPS2 7.26a 3a: MCD-rPPG ECG files of the MCD-dev recordings (read only; db.csv rows of non-dev subjects dropped before use).
Per dev recording (front FullHD webcam rows of the main project's split): ECG file present, JSON parse (first object and any
trailing data), sampling frequency, samples, leads, finite values, time vector (dataX). Aggregates only.
Writes outputs/726a/mcd_ecg_files.csv (one row per count) and prints it. Usage: python3 -B mcd_ecg_scan.py"""
import collections
import csv
import json
import math
from pathlib import Path

W = Path(__file__).resolve().parents[2]  # repository root
M = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['mcd_raw'])  # read-only original
SPLIT = W / 'config' / 'mcd_split_recordings.csv'  # MCD-rPPG split by recording (README, data preparation)
OUT = W / 'outputs' / '726a'


def dev_rows():
    dev = {r['recording_id']: r for r in csv.DictReader(SPLIT.open(newline='')) if r['split'] == 'MCD-dev'}
    subs = {r['subject_id'] for r in dev.values()}
    out = []
    for r in csv.DictReader((M / 'db.csv').open(newline='')):
        if r['patient_id'] not in subs:
            continue  # non-dev row dropped before any use
        rid = f"{r['patient_id']}_{r['step']}"
        if rid in dev and r['view'] == 'front' and r['camera'] == 'FullHDwebcam':
            out.append(r)
    assert len(out) == len(dev) == 404, (len(out), len(dev))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = collections.Counter()
    usable, subj = 0, set()
    for r in dev_rows():
        c[f"state {r['step']}"] += 1
        if not r['ecg']:
            c['ECG column empty'] += 1
            continue
        p = M / r['ecg']
        if not p.exists():
            c['ECG file missing'] += 1
            continue
        c['ECG file present'] += 1
        s = p.read_text()
        d, end = json.JSONDecoder().raw_decode(s)
        rest = s[end:].strip()
        c[f'trailing data after the first JSON object: {bool(rest)}'] += 1
        if rest:
            try:
                d2, _ = json.JSONDecoder().raw_decode(rest)
                c['trailing data is a second JSON object with keys ' + ','.join(sorted(d2))] += 1
                c[f"second object same as first: {d2 == d}"] += 1
            except ValueError:
                c['trailing data not JSON'] += 1
        c['keys ' + ','.join(sorted(d))] += 1
        c[f"frequency (Hz) {d.get('frequency')}"] += 1
        x = d['dataX']
        c[f'samples {len(x)}'] += 1
        c[f"leads {len(d['data'])}"] += 1
        c['lead titles ' + ','.join(str(l['title']) for l in d['data'])] += 1
        c[f"lead lengths equal to dataX: {all(len(l['values']) == len(x) for l in d['data'])}"] += 1
        for l in d['data']:
            c[f"lead {l['title']}: {len(l['values'])} samples"] += 1
            c[f"lead {l['title']}: all zero {not any(v != 0 for v in l['values'])}"] += 1
        if rest:
            c[f"second object: frequency {d2.get('frequency')}, samples {len(d2['dataX'])}"] += 1
        fin = all(isinstance(v, (int, float)) and math.isfinite(v) for l in d['data'] for v in l['values'])
        c[f'all values finite: {fin}'] += 1
        nz = sum(any(v != 0 for v in l['values']) for l in d['data'])
        c[f'leads not all zero: {nz}'] += 1
        c[f'dataX first {x[0]}, step {round(x[1] - x[0], 9)}, last {x[-1]}'] += 1
        steps = {round(b - a, 9) for a, b in zip(x, x[1:])}
        c[f'dataX uniform steps: {len(steps) == 1}'] += 1
        if fin and nz == len(d['data']) == 12:
            usable += 1
            subj.add(r['patient_id'])
    c['recordings with 12 finite, not-all-zero leads'] = usable
    c['subjects with such a recording'] = len(subj)
    rows = [dict(quantity=k, count=v) for k, v in sorted(c.items())]
    with open(OUT / 'mcd_ecg_files.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['quantity', 'count'], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        print(x['count'], x['quantity'])


if __name__ == '__main__':
    main()
