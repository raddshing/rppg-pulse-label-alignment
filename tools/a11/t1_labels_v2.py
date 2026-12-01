"""OPS2 7.23 1-2 (A11): labels of the T-1 arms with the one-cycle swap, and the pre-training checks with the A11 criteria
(contact PPG only, no pixels, no model). tools/a11/t1_labels.py (7.22) is kept unchanged; this is its second version.

Per item (item plans of tools/a11/t1_design.py; the (i-pc) rows of t1_design.MANIFEST), the generator rule of the pool:
source positions s_j = shifted_start(start_frame, length, n, r, tau)[0] (the (i) positions; the clip is the (i-pc) clip);
label positions s_j + d (r - 1) + e with
  (i-R): e = c T0, c = (tau_k - 2)(h* - h0_k) / 1800 cycles (unwrapped), T0 = 1800 / h0 of the item;
  (i-M): e = mu_b / 360 T0.
One-cycle swap (7.23 1, A11 2d): when the design positions leave the contact signal [0, n - 1], the item takes c - sgn(c)
((i-M): mu_b - sgn(mu_b) 360 deg), i.e. one source period T0 the other way, if that reduces the part outside the signal:
the largest distance outside (frames), and for equal distance the number of samples outside. Edge hold then as the
generator: positions clipped to [0, n - 1] before np.interp; positions more than 3 frames outside are not allowed.
Stored label: UBFC and FactorizePhys / second-pool PURE items: raw float64 label (.npy as u8_store.save_array);
PURE first-pool PhysNet / RhythmFormer: preprocessed float32 label (diff_normalize_label / standardized_label), as
train/gen_i_pc.py stored the (i-pc) labels.
Checks (A11 item 4, 7.23 2) per corpus, pool, backbone and arm:
  zero-shift reproduction (e = 0 gives the (i-pc) label byte for byte: loader-label SHA-256 of the manifest, and the
  stored-file SHA-256 of the upload record where one exists); same items (clip, target, pool index, order);
  distribution ((i-R), key [20261162, 2]: after the swap, targets 100-120 and 120-140 bpm, mean |phi| within 5 deg and R
  within 0.05 of PURE (i), first pool, same list); achieved phase (angle of the Hann-windowed DFT at f* = h*/1800 of the
  new raw label against the (i-pc) raw label, minus the design phase: median within 1 deg and >= 90% of items within 10 deg);
  edge (0 items more than 3 frames outside; items with edge hold at most those of (i-pc) + 1% of the items);
  HR (context HR = the generator's 300-frame context HR, common_hr 'HAR'): share within 3.515625 bpm of the target within
  3 percentage points of (i-pc); share equal to (i-pc) >= share of the existing (i) equal to (i-pc) minus 3 points
  (outputs/722/A/t1_reference_i_vs_pc.csv).
Usage (main environment): t1_labels_v2.py CORPUS POOL BACKBONE ARM [--write]
  --write (only if every check passes) stores the labels under cache/a11/pools/<corpus>_<pool>/<backbone>/<arm>/<recording>/
  and the training manifest cache/a11/pools/<corpus>_<pool>_<backbone>_<arm>_manifest.csv (refuses to overwrite).
Appends one row to outputs/723/A/t1_checks_v2.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'tools' / 'a11'))
import t1_labels as L1  # noqa: E402  (a1_common, stored(), phase_at(), upload_sha(), contact_of(), npy_bytes, sha)
import t1_design as T  # noqa: E402

A = L1.A
OUT = W / 'outputs' / '723' / 'A'
POOLS = W / 'cache' / 'a11' / 'pools'
GRID = 3.515625
EDGE_STOP = 3.0


def ref_equal_share(corpus, pool, lname):
    for r in csv.DictReader(open(W / 'outputs' / '722' / 'A' / 't1_reference_i_vs_pc.csv', newline='')):
        if r['corpus'] == corpus and r['pool'] == pool and r['list'] == lname:
            return float(r['share_equal'])
    raise KeyError((corpus, pool, lname))


def positions_info(sourcepos, shift, n):
    lp = sourcepos + shift
    return lp, max(0.0, float(-lp.min()), float(lp.max() - (n - 1))), int(((lp < 0) | (lp > n - 1)).sum())


def main():
    corpus, pool, b, arm = sys.argv[1:5]
    write = '--write' in sys.argv
    assert (corpus, pool) in T.MANIFEST and arm in (('iR', 'iM') if corpus == 'UBFC' else ('iM',))
    lname = T.LIST_OF[b]
    pc = T.items(corpus, pool, b)
    plan = list(csv.DictReader(open(T.PLAN / f'item_plan_{corpus}_{pool}_{b}.csv', newline='')))
    assert len(plan) == len(pc)
    up = L1.upload_sha(corpus, pool, b)
    d = T.D[corpus]
    shaf = 'ops2_label_sha256'
    achf = 'achieved_context_HR' if corpus == 'UBFC' else 'achieved_context_HR_new'
    first_float = corpus == 'PURE' and pool == 'first' and b != 'FPm'
    cache, items = {}, []
    zero_loader = zero_file = zero_file_checked = 0
    same = True
    for r, p in zip(pc, plan):
        assert (r['chunk_id'], r['augmentation_index'], r['pool_index']) == (p['chunk_id'], p['augmentation_index'], p['pool_index'])
        same &= r['recording_id'] == p['recording_id']
        gt, n = L1.contact_of(corpus, r, cache)
        length = int(r['chunk_length'])
        h, h0 = float(r['target_HR']), float(r['reference_HR'])
        scale, tau, t0 = h / h0, int(float(T.tau_of(r))), 1800.0 / h0
        positions, plan_s = A.shifted_start(int(r['start_frame']), length, n, scale, tau)
        assert positions is not None and float(plan_s['source_start']) == float(r['source_start'])
        sourcepos = positions[0]
        grid = np.arange(n)
        cyc = float(p['c_iR_cycles']) if arm == 'iR' else float(p['mu_iM_deg']) / 360.0
        design_deg = float(T.wrap_deg(360.0 * cyc))
        lp, out_d, held_d = positions_info(sourcepos, d * (scale - 1) + cyc * t0, n)
        swapped = False
        if held_d > 0 and cyc != 0:
            alt = cyc - np.sign(cyc)
            lp2, out2, held2 = positions_info(sourcepos, d * (scale - 1) + alt * t0, n)
            if (out2, held2) < (out_d, held_d):
                cyc, lp, out_d, held_d, swapped = alt, lp2, out2, held2, True
        shift = d * (scale - 1) + cyc * t0
        raw = np.interp(np.clip(lp, 0, n - 1), grid, gt)
        lp0, out0, held0 = positions_info(sourcepos, d * (scale - 1), n)
        raw0 = np.interp(np.clip(lp0, 0, n - 1), grid, gt)
        fb0, y0 = L1.stored(corpus, pool, b, raw0, length)
        zero_loader += L1.sha(L1.npy_bytes(y0)) == r[shaf]
        key = (r['chunk_id'], r['augmentation_index'])
        if up.get(key):
            zero_file_checked += 1
            zero_file += L1.sha(fb0) == up[key]
        elif first_float:
            zero_file_checked += 1
            zero_file += L1.sha(fb0) == r[shaf]
        ctx, _ = A.shifted_start(plan_s['source_start'] + (length - 300) * scale / 2, 300, n, scale, tau)
        ach = A.common_hr(np.interp(np.clip(ctx[0] + shift, 0, n - 1), grid, gt), 'HAR') if ctx is not None else np.nan
        f = h / 1800.0
        dph = float(T.wrap_deg(np.degrees(L1.phase_at(raw, f) - L1.phase_at(raw0, f)) - design_deg))
        a_pc = float(r[achf]) if r.get(achf) not in (None, '') else np.nan
        items.append(dict(r=r, raw=raw, shift=shift, cyc=cyc, design=design_deg, swapped=swapped, out=out_d, held=held_d,
                          held_pc=held0, out_pc=out0, ach=ach, ach_pc=a_pc, dph=dph, h=h, length=length))
    N = len(items)
    dp = np.array([x['dph'] for x in items])
    hr_ok = [x for x in items if np.isfinite(x['ach']) and np.isfinite(x['ach_pc'])]
    eq_share = float(np.mean([x['ach'] == x['ach_pc'] for x in hr_ok]))
    tgt_new = float(np.mean([abs(x['ach'] - x['h']) <= GRID + 1e-9 for x in hr_ok]))
    tgt_pc = float(np.mean([abs(x['ach_pc'] - x['h']) <= GRID + 1e-9 for x in hr_ok]))
    ref = ref_equal_share(corpus, pool, lname)
    edge_new = sum(x['held'] > 0 for x in items)
    edge_pc = sum(x['held_pc'] > 0 for x in items)
    beyond = sum(x['out'] > EDGE_STOP for x in items)
    checks = dict(zero_shift=zero_loader == N and zero_file == zero_file_checked, same_items=bool(same),
                  achieved_phase=abs(float(np.median(dp))) <= 1.0 and float(np.mean(np.abs(dp) <= 10.0)) >= 0.90,
                  edge=beyond == 0 and edge_new - edge_pc <= 0.01 * N,
                  hr_target=abs(tgt_new - tgt_pc) <= 0.03, hr_equal=eq_share >= ref - 0.03)
    dist = {f'{nm}_{k}': '' for nm, _, _ in T.BANDS[:2] for k in ('mean_abs_diff_deg', 'R_diff')}
    checks['distribution'] = None  # (i-R) only
    if arm == 'iR':
        hh = np.array([x['h'] for x in items])
        ph = T.wrap_deg(360.0 * np.array([x['cyc'] for x in items]))
        pr = T.items('PURE', 'first', T.LISTS[lname][0])
        hp, php = T.phase_i('PURE', pr)
        ok = True
        for nm, lo, hi in T.BANDS[:2]:
            s, q = T.stats(hh, ph, lo, hi), T.stats(hp, php, lo, hi)
            da, dr = s['mean_abs_phase_deg'] - q['mean_abs_phase_deg'], s['resultant_length'] - q['resultant_length']
            dist[f'{nm}_mean_abs_diff_deg'], dist[f'{nm}_R_diff'] = da, dr
            ok &= abs(da) <= 5 and abs(dr) <= 0.05
        checks['distribution'] = bool(ok)
    rec = dict(corpus=corpus, pool=pool, backbone=b, list=lname, arm={'iR': '(i-R)', 'iM': '(i-M)'}[arm], items=N,
               swapped_items=sum(x['swapped'] for x in items),
               zero_shift_loader_label_sha_equal=zero_loader, zero_shift_stored_file_sha_checked=zero_file_checked,
               zero_shift_stored_file_sha_equal=zero_file, same_item_order_target_clip=bool(same),
               edge_hold_items_pc=edge_pc, edge_hold_items_new=edge_new, edge_hold_items_allowed=edge_pc + 0.01 * N,
               items_beyond_3_frames_new=beyond, max_abs_total_shift_frames=max(abs(x['shift']) for x in items),
               achieved_minus_design_median_deg=float(np.median(dp)),
               share_within_10deg=float(np.mean(np.abs(dp) <= 10.0)), achieved_minus_design_q05_deg=float(np.quantile(dp, .05)),
               achieved_minus_design_q95_deg=float(np.quantile(dp, .95)), achieved_minus_design_max_abs_deg=float(np.abs(dp).max()),
               context_HR_compared=len(hr_ok), share_context_HR_within_bin_of_target_new=tgt_new,
               share_context_HR_within_bin_of_target_pc=tgt_pc, share_context_HR_equal_pc=eq_share,
               reference_share_i_equal_pc=ref, **dist, **{f'pass_{k}': (v if v is not None else '') for k, v in checks.items()},
               all_passed=all(v for v in checks.values() if v is not None))
    written = 0
    if write:
        assert rec['all_passed'], 'checks not passed; nothing written'
        mp = POOLS / f'{corpus}_{pool}_{b}_{arm}_manifest.csv'
        assert not mp.exists(), mp
        rows = []
        for x in items:
            r = x['r']
            nb, ny = L1.stored(corpus, pool, b, x['raw'], x['length'])
            folder = POOLS / f'{corpus}_{pool}' / b / arm / r['recording_id']
            folder.mkdir(parents=True, exist_ok=True)
            c_, k_ = r['chunk_order'], r['augmentation_index']
            path = folder / (f'c{c_}_k{k_}_label.npy' if first_float else f'c{c_}_k{k_}_rawlabel_{arm}.npy')
            col = 'ops2_label_path' if first_float else 'ops2_rawlabel_path'
            assert not path.exists()
            path.write_bytes(nb)
            rows.append(dict(r, **{col: str(path), shaf: L1.sha(L1.npy_bytes(ny)), 'arm': rec['arm'], 'mode': arm,
                                   'label_shift_source_frames_new': x['shift'], 'a11_cycles': x['cyc'],
                                   'a11_design_phase_deg': x['design'], 'a11_one_cycle_swap': x['swapped'],
                                   'edge_hold_samples': x['held'], 'edge_hold_max_frames': x['out'], achf: x['ach'],
                                   'a11_label_file_sha256': L1.sha(nb)}))
        T.write(mp, rows)
        written = len(rows)
    rec['written'] = written
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / 't1_checks_v2.csv'
    new = not p.exists()
    with p.open('a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rec))
        if new:
            w.writeheader()
        w.writerow(rec)
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
