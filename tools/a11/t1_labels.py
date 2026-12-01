"""OPS2 7.22b A.3: labels of the T-1 arms and the pre-training manipulation checks (contact PPG only, no pixels, no model).

For every item of an item plan written by tools/a11/t1_design.py (cache/a11/plan/item_plan_<corpus>_<pool>_<b>.csv) and its
(i-pc) row (the manifests of t1_design.MANIFEST), the generator rule of the pool, unchanged except the added shift:
  source positions s_j: shifted_start(start_frame, length, n, r, tau) (the (i) positions; the clip is the (i-pc) clip);
  label positions s_j + d (r - 1) + e, e = extra shift in source frames (0 for (i-pc); c T0 for (i-R); mu_b T0 / 360 deg
  for (i-M)); edge hold: positions clipped to [0, n - 1] before np.interp on the contact signal (UBFC: ground_truth.txt
  line 1; PURE: the frozen loader, a1_common.contact); the generator stops an item whose positions leave the signal by more
  than 3 frames: such items are counted here (none is written).
  stored label: UBFC and the FactorizePhys/second-pool PURE items: raw float64 label (u8_store.save_array .npy);
  PURE first-pool PhysNet/RhythmFormer: the preprocessed float32 label (diff_normalize_label / standardized_label), as
  train/gen_i_pc.py stored the (i-pc) labels.
Checks per item: (1) e = 0 reproduces the (i-pc) label byte for byte (file SHA-256 of the stored form against the (i-pc)
record: the raw-label file SHA of the upload record where one exists, and the loader-label SHA of the manifest);
(2) same item: clip path, target, pool index and order equal the (i-pc) row; edge-hold samples per arm counted;
(3) achieved phase: angle of sum_t w_t (y_t - mean) exp(-i 2 pi f* t) of the new raw label against the (i-pc) raw label,
w Hann, f* = h* / 1800 cycles per frame, minus the design phase (wrapped); (4) HR readout: the generator's 300-frame
context HR (common_hr 'HAR') with the new shift against the (i-pc) value of the manifest.
Usage: t1_labels.py CORPUS POOL BACKBONE ARM [--write]   ARM iR | iM (UBFC), iM (PURE)
  --write stores the labels under cache/a11/pools/<corpus>_<pool>/<backbone>/<arm>/<recording>/ and a training manifest
  cache/a11/pools/<corpus>_<pool>_<backbone>_<arm>_manifest.csv (refuses to overwrite).
Appends one row per run to outputs/722/A/t1_checks_labels.csv and the shift/edge rows to t1_shifts.csv.
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'audit'))
sys.path.insert(0, str(W / 'train'))
sys.path.insert(0, str(W / 'tools' / 'a11'))
import a1_common as A  # noqa: E402  (shifted_start, contact, common_hr, pure_index, vendor path)
from src.st9g.preprocess import diff_normalize_label, standardized_label  # noqa: E402
import t1_design as T  # noqa: E402

OUT = W / 'outputs' / '722' / 'A'
POOLS = W / 'cache' / 'a11' / 'pools'
EDGE_STOP = 3.0
UPLOAD = {('UBFC', 'B1'): 'cache/ops/upload/B1_UBFC_{b}_i/B1_UBFC_{b}_i-pc_manifest.csv',
          ('PURE', 'second'): 'cache/ops/upload/P2_{b}_i/P2_{b}_i_manifest.csv',
          ('PURE', 'first'): {'FPm': 'cache/ops/upload/FPm_i-pc_704regen/FPm_i-pc_704regen_manifest.csv'}}


def npy_bytes(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def model_label(b, raw, length):
    y = diff_normalize_label(raw) if b == 'PhysNet' else standardized_label(raw)
    return np.ascontiguousarray(y[:length], dtype=np.float32)


def stored(corpus, pool, b, raw, length):
    """(bytes of the stored label file, loader label)."""
    y = model_label(b, raw, length)
    if corpus == 'PURE' and pool == 'first' and b in ('PhysNet', 'RhythmFormer'):
        return npy_bytes(np.ascontiguousarray(y, dtype=np.float32)), y
    return npy_bytes(np.asarray(raw, dtype=np.float64)), y


def phase_at(x, f):
    x = np.asarray(x, float) - np.mean(x)
    t = np.arange(len(x))
    return np.angle(np.sum(np.hanning(len(x)) * x * np.exp(-2j * np.pi * f * t)))


def upload_sha(corpus, pool, b):
    p = UPLOAD.get((corpus, pool))
    if isinstance(p, dict):
        p = p.get(b)
    if not p or not (W / p.format(b=b)).exists():
        return {}
    out = {}
    for r in csv.DictReader(open(W / p.format(b=b), newline='')):
        if r.get('mode') not in (None, '', 'd'):  # the second-pool upload manifest holds the three label modes
            continue
        key = (r['chunk_id'], r['augmentation_index'])
        assert key not in out
        out[key] = r.get('ops2_rawlabel_file_sha256_upload', '')
    return out


def contact_of(corpus, r, cache):
    rid = r['recording_id']
    if rid not in cache:
        if corpus == 'UBFC':
            with open(r['ground_truth_path']) as f:
                gt = np.asarray([float(x) for x in f.readline().split()])
            n = int(r['frame_count'])
            assert len(gt) == n
        else:
            row = A.pure_index()[rid]
            gt = A.contact(row, 'PURE', None)
            n = int(row['frame_count'])
        cache[rid] = (gt, n)
    return cache[rid]


def main():
    corpus, pool, b, arm = sys.argv[1:5]
    write = '--write' in sys.argv
    assert (corpus, pool) in T.MANIFEST and arm in (('iR', 'iM') if corpus == 'UBFC' else ('iM',))
    pc = T.items(corpus, pool, b)
    plan = list(csv.DictReader(open(T.PLAN / f'item_plan_{corpus}_{pool}_{b}.csv', newline='')))
    assert len(plan) == len(pc)
    up = upload_sha(corpus, pool, b)
    d = T.D[corpus]
    shaf = 'ops2_label_sha256'
    achf = 'achieved_context_HR' if corpus == 'UBFC' else 'achieved_context_HR_new'
    pathf = 'input_path' if (corpus == 'PURE' and pool == 'first' and b != 'FPm') else 'ops2_view_path'
    cache, rows = {}, []
    n_zero_file = n_zero_file_checked = n_zero_loader = 0
    same_item = True
    edge_pc = edge_new = edge_items_pc = edge_items_new = beyond_stop = 0
    max_extra = max_total = 0.0
    dphase, hr_equal, hr_diff, src_ok = [], 0, [], 0
    hr_ctx_edge, hr_item_edge = [], []
    folder_root = POOLS / f'{corpus}_{pool}' / b / arm
    if write:
        mp = POOLS / f'{corpus}_{pool}_{b}_{arm}_manifest.csv'
        assert not mp.exists(), mp
    for k, (r, p) in enumerate(zip(pc, plan)):
        assert (r['chunk_id'], r['augmentation_index'], r['pool_index']) == (p['chunk_id'], p['augmentation_index'], p['pool_index'])
        same_item &= r['recording_id'] == p['recording_id']
        gt, n = contact_of(corpus, r, cache)
        length = int(r['chunk_length'])
        h, h0 = float(r['target_HR']), float(r['reference_HR'])
        scale = h / h0
        tau = int(float(T.tau_of(r)))
        positions, plan_s = A.shifted_start(int(r['start_frame']), length, n, scale, tau)
        assert positions is not None
        src_ok += float(plan_s['source_start']) == float(r['source_start'])
        sourcepos = positions[0]
        t0 = 1800.0 / h0
        design = float(p['phi_iR_deg']) if arm == 'iR' else float(p['mu_iM_deg'])
        extra = float(p['c_iR_cycles']) * t0 if arm == 'iR' else float(p['mu_iM_deg']) / 360.0 * t0
        grid = np.arange(n)
        labels = {}
        for name, e in (('pc', 0.0), ('new', extra)):
            shift = d * (scale - 1) + e
            lp = sourcepos + shift
            outside = max(0.0, float(-lp.min()), float(lp.max() - (n - 1)))
            held = int(((lp < 0) | (lp > n - 1)).sum())
            raw = np.interp(np.clip(lp, 0, n - 1), grid, gt)
            ctx, _ = A.shifted_start(plan_s['source_start'] + (length - 300) * scale / 2, 300, n, scale, tau)
            ach = A.common_hr(np.interp(np.clip(ctx[0] + shift, 0, n - 1), grid, gt), 'HAR') if ctx is not None else np.nan
            cp = ctx[0] + shift if ctx is not None else np.zeros(1)
            labels[name] = dict(raw=raw, shift=shift, outside=outside, held=held, achieved=ach,
                                ctx_held=int(((cp < 0) | (cp > n - 1)).sum()))
        fb, y = stored(corpus, pool, b, labels['pc']['raw'], length)
        n_zero_loader += sha(npy_bytes(y)) == r[shaf]
        key = (r['chunk_id'], r['augmentation_index'])
        if up.get(key):
            n_zero_file_checked += 1
            n_zero_file += sha(fb) == up[key]
        elif corpus == 'PURE' and pool == 'first' and b != 'FPm':
            n_zero_file_checked += 1
            n_zero_file += sha(fb) == r[shaf]
        edge_pc += labels['pc']['held']
        edge_new += labels['new']['held']
        edge_items_pc += labels['pc']['held'] > 0
        edge_items_new += labels['new']['held'] > 0
        beyond_stop += labels['new']['outside'] > EDGE_STOP
        max_extra = max(max_extra, abs(extra))
        max_total = max(max_total, abs(labels['new']['shift']))
        f = h / 1800.0
        ach_ph = np.degrees(phase_at(labels['new']['raw'], f) - phase_at(labels['pc']['raw'], f))
        dphase.append(float(T.wrap_deg(ach_ph - design)))
        a_pc = float(r[achf]) if r.get(achf) not in (None, '') else np.nan
        a_new = labels['new']['achieved']
        if np.isfinite(a_pc) and np.isfinite(a_new):
            hr_equal += a_new == a_pc
            hr_diff.append(a_new - a_pc)
            hr_ctx_edge.append(labels['new']['ctx_held'] > 0)
            hr_item_edge.append(labels['new']['held'] > 0)
        if write and labels['new']['outside'] <= EDGE_STOP:
            nb, ny = stored(corpus, pool, b, labels['new']['raw'], length)
            folder = folder_root / r['recording_id']
            folder.mkdir(parents=True, exist_ok=True)
            c_, k_ = r['chunk_order'], r['augmentation_index']
            if corpus == 'PURE' and pool == 'first' and b != 'FPm':
                path = folder / f'c{c_}_k{k_}_label.npy'
                col = 'ops2_label_path'
            else:
                path = folder / f'c{c_}_k{k_}_rawlabel_{arm}.npy'
                col = 'ops2_rawlabel_path'
            assert not path.exists()
            path.write_bytes(nb)
            rows.append(dict(r, **{col: str(path), shaf: sha(npy_bytes(ny)), 'arm': {'iR': '(i-R)', 'iM': '(i-M)'}[arm],
                                   'mode': arm, 'label_shift_source_frames_new': labels['new']['shift'],
                                   'a11_extra_shift_source_frames': extra, 'a11_design_phase_deg': design,
                                   'edge_hold_samples': labels['new']['held'], 'edge_hold_max_frames': labels['new']['outside'],
                                   achf: a_new, 'a11_label_file_sha256': sha(nb)}))
    dp = np.array(dphase)
    hd = np.array(hr_diff)
    rec = dict(corpus=corpus, pool=pool, backbone=b, arm={'iR': '(i-R)', 'iM': '(i-M)'}[arm], items=len(pc),
               source_start_equals_manifest=src_ok,
               zero_shift_loader_label_sha_equal=n_zero_loader,
               zero_shift_stored_file_sha_checked=n_zero_file_checked, zero_shift_stored_file_sha_equal=n_zero_file,
               same_item_order_target_clip=bool(same_item),
               edge_hold_items_pc=edge_items_pc, edge_hold_samples_pc=edge_pc,
               edge_hold_items_new=edge_items_new, edge_hold_samples_new=edge_new, items_beyond_3_frames_new=beyond_stop,
               max_abs_extra_shift_frames=max_extra, max_abs_total_shift_frames=max_total,
               achieved_minus_design_median_deg=float(np.median(dp)), achieved_minus_design_q05_deg=float(np.quantile(dp, .05)),
               achieved_minus_design_q25_deg=float(np.quantile(dp, .25)), achieved_minus_design_q75_deg=float(np.quantile(dp, .75)),
               achieved_minus_design_q95_deg=float(np.quantile(dp, .95)), achieved_minus_design_max_abs_deg=float(np.abs(dp).max()),
               achieved_minus_design_mean_abs_deg=float(np.abs(dp).mean()),
               context_HR_compared=len(hd), context_HR_equal=hr_equal,
               context_HR_max_abs_difference=float(np.abs(hd).max()) if len(hd) else '',
               context_HR_within_1bpm=int((np.abs(hd) <= 1).sum()), context_HR_within_3bpm=int((np.abs(hd) <= 3).sum()),
               context_HR_unequal_with_context_edge_hold=int(((hd != 0) & np.array(hr_ctx_edge, bool)).sum()),
               context_HR_unequal_with_item_edge_hold=int(((hd != 0) & np.array(hr_item_edge, bool)).sum()),
               context_items_edge_hold_new=int(np.sum(hr_ctx_edge)),
               written=len(rows) if write else '')
    p = OUT / 't1_checks_labels.csv'
    new = not p.exists()
    with p.open('a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec))
        if new:
            w.writeheader()
        w.writerow(rec)
    if write:
        T.write(POOLS / f'{corpus}_{pool}_{b}_{arm}_manifest.csv', rows)
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
