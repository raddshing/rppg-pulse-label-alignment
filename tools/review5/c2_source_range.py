"""OPS2 7.22 C.2 (stored manifests and contact PPG only; no face pixels, no model): source-frame range of the B1 U-low items.

Per item of the B1 family-(i) pools (cache/b1_719/pools/<backbone>_i-pc_all_manifest.csv; the clip is shared by (i),
(i-pc), (i-simple)): source positions s_j = source_start + j * scale (j = 0 .. chunk_length - 1; scale = target / reference
HR; generator train/gen_ubfc.py), source frames used = floor(min s) .. ceil(max s) (linear interpolation of neighbouring
frames). Start chunk = the U-low chunk of the item, frames start_frame .. start_frame + chunk_length - 1.
Reported per list (PhysNet; RhythmFormer/FactorizePhys, whose items and positions are equal):
  items with a source frame outside the start chunk (share), source frames outside the start chunk / all source frames;
  reference HR of the outside frames: the reference HR (300-frame context, HAR) of the chunk of the A9 item 1 list that holds
  the frame (cache/ubfc709/plan/<list>_originals.csv: every chunk of the 42 recordings with a reference); frames in no
  chunk of that list (chunks left out of the list, or the recording tail) are 'undeterminable';
  items whose outside frames touch a chunk with reference HR >= 100 bpm or an undeterminable frame (share);
  target HR attained after generation: achieved_context_HR of the manifests (the generator's 300-frame context HR of the
  label, per arm) against the target: |difference| <= 3.515625 bpm (one periodogram bin, the hit rule) and <= 5 bpm.
Writes outputs/722/C/c2_source_range.csv, c2_outside_reference_hr.csv, c2_target_attained.csv (refuses to overwrite).
"""
import csv
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'C'
GRID = 3.515625
LISTS = {'PhysNet': 'PhysNet', 'RhythmFormer/FactorizePhys': 'RhythmFormer'}


def read(p):
    with open(p, newline='') as f:
        return [r for r in csv.DictReader(f) if str(r.get('generation_excluded', 'False')) != 'True']


def write(p, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def q(a, x):
    return float(np.quantile(a, x)) if len(a) else ''


def main():
    names = ['c2_source_range.csv', 'c2_outside_reference_hr.csv', 'c2_target_attained.csv']
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    rng_rows, hr_rows, att_rows = [], [], []
    for lname, b in LISTS.items():
        chunks = read(W / 'cache' / 'ubfc709' / 'plan' / f'{b}_originals.csv')
        ref = {}  # recording -> per-frame reference HR (nan = in no chunk of the list)
        cls = {}
        for c in chunks:
            n = int(c['frame_count'])
            a = ref.setdefault(c['recording_id'], np.full(n, np.nan))
            k = cls.setdefault(c['recording_id'], np.full(n, '', dtype=object))
            s, L = int(c['start_frame']), int(c['chunk_length'])
            a[s:s + L] = float(c['reference_HR'])
            k[s:s + L] = c['reference_class']
        items = read(W / 'cache' / 'b1_719' / 'pools' / f'{b}_i-pc_all_manifest.csv')
        out_items = touch = 0
        frames_all = frames_out = 0
        out_hr, out_undet, touched_classes = [], 0, {}
        for r in items:
            L, s0 = int(r['chunk_length']), int(r['start_frame'])
            pos = float(r['source_start']) + np.arange(L) * float(r['scale'])
            lo, hi = int(np.floor(pos.min())), int(np.ceil(pos.max()))
            fr = np.arange(lo, hi + 1)
            outside = fr[(fr < s0) | (fr > s0 + L - 1)]
            frames_all += len(fr)
            frames_out += len(outside)
            if len(outside):
                out_items += 1
                h = ref[r['recording_id']][outside]
                out_hr += list(h[np.isfinite(h)])
                out_undet += int((~np.isfinite(h)).sum())
                if (np.isfinite(h) & (h >= 100)).any() or (~np.isfinite(h)).any():
                    touch += 1
                for c_ in set(cls[r['recording_id']][outside]):
                    touched_classes[c_ or 'undeterminable'] = touched_classes.get(c_ or 'undeterminable', 0) + 1
        oh = np.array(out_hr)
        rng_rows.append(dict(list=lname, items=len(items), items_outside_start_chunk=out_items,
                             share_items_outside=out_items / len(items), source_frames=frames_all,
                             source_frames_outside=frames_out, share_frames_outside=frames_out / frames_all,
                             items_touching_ge100_or_undeterminable=touch, share_items_touching=touch / len(items),
                             outside_frames_in_chunks_ge100=int((oh >= 100).sum()), outside_frames_undeterminable=out_undet,
                             items_by_touched_chunk_class='; '.join(f'{k}: {v}' for k, v in sorted(touched_classes.items()))))
        hr_rows.append(dict(list=lname, outside_frames=frames_out, with_reference=len(oh), undeterminable=out_undet,
                            minimum=float(oh.min()) if len(oh) else '', q10=q(oh, .1), q25=q(oh, .25), median=q(oh, .5),
                            q75=q(oh, .75), q90=q(oh, .9), maximum=float(oh.max()) if len(oh) else '',
                            share_ge100=float((oh >= 100).mean()) if len(oh) else '',
                            **{f'n_{lo}_{lo + 10}': int(((oh >= lo) & (oh < lo + 10)).sum()) for lo in range(40, 160, 10)}))
        for arm, f in (('(i)', 'i'), ('(i-pc)', 'i-pc'), ('(i-simple)', 'i-simple')):
            for bb in ([b] if b == 'PhysNet' else ['RhythmFormer', 'FPm']):
                rs = read(W / 'cache' / 'b1_719' / 'pools' / f'{bb}_{f}_all_manifest.csv')
                d = np.array([float(r['achieved_context_HR']) - float(r['target_HR']) for r in rs
                              if r['achieved_context_HR'] not in ('', 'nan')])
                att_rows.append(dict(list=lname, backbone=bb, arm=arm, items=len(rs), with_achieved_HR=len(d),
                                     within_one_bin=int((np.abs(d) <= GRID + 1e-6).sum()),
                                     share_within_one_bin=float((np.abs(d) <= GRID + 1e-6).mean()),
                                     within_5bpm=int((np.abs(d) <= 5).sum()), share_within_5bpm=float((np.abs(d) <= 5).mean()),
                                     median_abs_difference=float(np.median(np.abs(d))),
                                     q90_abs_difference=float(np.quantile(np.abs(d), .9)),
                                     max_abs_difference=float(np.abs(d).max())))
    write(OUT / 'c2_source_range.csv', rng_rows)
    write(OUT / 'c2_outside_reference_hr.csv', hr_rows)
    write(OUT / 'c2_target_attained.csv', att_rows)
    for rr in rng_rows + hr_rows + att_rows:
        print(rr)


if __name__ == '__main__':
    main()
