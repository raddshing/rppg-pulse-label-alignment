"""OPS2 7.26a 1 (A12 design): pre-training label checks of U-low (i-D), contact PPG only (no pixels, no model, no label file
written). The per-item steps are those of tools/a11/t1_labels_v2.py (A11 7.23, unchanged), with arm iD added:
  (i-D): label shift e = phi_D / 360 T0 (phi_D of cache/a12/plan/item_plan_UBFC_B1_<b>_iD.csv, tools/a12/id_design.py);
  one-cycle swap (A11 2d): when the design positions leave the contact signal [0, n - 1], the item takes phi_D - sgn(phi_D) 360
  deg if that reduces the part outside the signal (largest distance, then number of samples); edge hold as the generator.
Checks as t1_labels_v2 (zero-shift reproduction against the (i-pc) loader-label SHA-256 and stored files; same items; achieved
phase minus design: median within 1 deg and >= 90% within 10 deg; edge; context HR), and for (i-D) the bin property after the
swap (5-bpm circular mean 0, R_b of (i-R)).
Reproduction of the reimplementation: the same loop is also run for the A11 arms (i-R) and (i-M) of UBFC B1 and every field is
compared with the recorded row of outputs/723/A/t1_checks_v2.csv.
Writes outputs/726a/iD_label_checks.csv and iD_label_reproduction.csv (refuse to overwrite).
7.26b: run(..., keep=True) also returns the per-item records (tools/a12/e1_labels.py writes the labels). Usage (main environment):
id_labels.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'tools' / 'a11'))
sys.path.insert(0, str(W / 'tools' / 'a12'))
import t1_labels as L1  # noqa: E402
import t1_labels_v2 as V2  # noqa: E402  (ref_equal_share, positions_info, GRID, EDGE_STOP)
import t1_design as T  # noqa: E402
import id_design as D  # noqa: E402

A = L1.A
OUT = W / 'outputs' / '726a'


def run(b, arm, keep=False):
    corpus, pool = 'UBFC', 'B1'
    lname = T.LIST_OF[b]
    pc = T.items(corpus, pool, b)
    if arm == 'iD':
        plan = D.read(D.PLAN / f'item_plan_UBFC_B1_{b}_iD.csv')
    else:
        plan = list(csv.DictReader(open(T.PLAN / f'item_plan_{corpus}_{pool}_{b}.csv', newline='')))
    assert len(plan) == len(pc)
    up = L1.upload_sha(corpus, pool, b)
    d = T.D[corpus]
    shaf, achf = 'ops2_label_sha256', 'achieved_context_HR'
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
        cyc = {'iR': lambda: float(p['c_iR_cycles']), 'iM': lambda: float(p['mu_iM_deg']) / 360.0,
               'iD': lambda: float(p['phi_iD_deg']) / 360.0}[arm]()
        design_deg = float(T.wrap_deg(360.0 * cyc))
        lp, out_d, held_d = V2.positions_info(sourcepos, d * (scale - 1) + cyc * t0, n)
        swapped = False
        if held_d > 0 and cyc != 0:
            alt = cyc - np.sign(cyc)
            lp2, out2, held2 = V2.positions_info(sourcepos, d * (scale - 1) + alt * t0, n)
            if (out2, held2) < (out_d, held_d):
                cyc, lp, out_d, held_d, swapped = alt, lp2, out2, held2, True
        shift = d * (scale - 1) + cyc * t0
        raw = np.interp(np.clip(lp, 0, n - 1), grid, gt)
        lp0, out0, held0 = V2.positions_info(sourcepos, d * (scale - 1), n)
        raw0 = np.interp(np.clip(lp0, 0, n - 1), grid, gt)
        fb0, y0 = L1.stored(corpus, pool, b, raw0, length)
        zero_loader += L1.sha(L1.npy_bytes(y0)) == r[shaf]
        key = (r['chunk_id'], r['augmentation_index'])
        if up.get(key):
            zero_file_checked += 1
            zero_file += L1.sha(fb0) == up[key]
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
    tgt_new = float(np.mean([abs(x['ach'] - x['h']) <= V2.GRID + 1e-9 for x in hr_ok]))
    tgt_pc = float(np.mean([abs(x['ach_pc'] - x['h']) <= V2.GRID + 1e-9 for x in hr_ok]))
    ref = V2.ref_equal_share(corpus, pool, lname)
    edge_new = sum(x['held'] > 0 for x in items)
    edge_pc = sum(x['held_pc'] > 0 for x in items)
    beyond = sum(x['out'] > V2.EDGE_STOP for x in items)
    checks = dict(zero_shift=zero_loader == N and zero_file == zero_file_checked, same_items=bool(same),
                  achieved_phase=abs(float(np.median(dp))) <= 1.0 and float(np.mean(np.abs(dp) <= 10.0)) >= 0.90,
                  edge=beyond == 0 and edge_new - edge_pc <= 0.01 * N,
                  hr_target=abs(tgt_new - tgt_pc) <= 0.03, hr_equal=eq_share >= ref - 0.03)
    extra = {}
    if arm == 'iD':  # bin property after the swap: the wrapped phase is the design phase, so bin means stay 0
        hh = np.array([x['h'] for x in items])
        ph = T.wrap_deg(360.0 * np.array([x['cyc'] for x in items]))
        phR = np.array([float(p['phi_iR_deg']) for p in plan])
        worst_mu = worst_dR = 0.0
        for lo, hi in D.BINS5:
            m = (hh >= lo) & (hh < hi)
            mu, R = T.circ(ph[m])
            worst_mu, worst_dR = max(worst_mu, abs(mu)), max(worst_dR, abs(R - T.circ(phR[m])[1]))
        extra = dict(max_abs_bin_mean_after_swap_deg=worst_mu, max_abs_bin_R_difference_to_iR=worst_dR,
                     max_abs_wrapped_minus_design_deg=float(np.abs(T.wrap_deg(ph - np.array([x['design'] for x in items]))).max()))
        checks['bin_property'] = worst_mu < 1e-6 and worst_dR < 1e-12
    rec = dict(corpus=corpus, pool=pool, backbone=b, list=lname, arm={'iR': '(i-R)', 'iM': '(i-M)', 'iD': '(i-D)'}[arm], items=N,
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
               reference_share_i_equal_pc=ref, **extra, **{f'pass_{k}': v for k, v in checks.items()},
               all_passed=all(checks.values()))
    return (rec, items) if keep else rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n in ('iD_label_checks.csv', 'iD_label_reproduction.csv'):
        assert not (OUT / n).exists(), n
    old = {(r['backbone'], r['arm']): r for r in csv.DictReader(open(W / 'outputs' / '723' / 'A' / 't1_checks_v2.csv', newline=''))
           if r['corpus'] == 'UBFC' and r['pool'] == 'B1'}
    recs, repro = [], []
    for b in D.BACKBONES:
        for arm in ('iR', 'iM', 'iD'):
            rec = run(b, arm)
            print(rec, flush=True)
            if arm == 'iD':
                recs.append(rec)
                continue
            o = old[(b, rec['arm'])]
            for k, v in rec.items():
                if k not in o or k.startswith('pass_') and o[k] == '':
                    continue
                ov = o[k]
                if isinstance(v, (bool, np.bool_)):
                    eq = str(bool(v)) == ov
                elif isinstance(v, (int, float, np.floating, np.integer)):
                    eq = abs(float(v) - float(ov)) <= 1e-9 * max(1.0, abs(float(ov)))
                else:
                    eq = str(v) == ov
                repro.append(dict(backbone=b, arm=rec['arm'], field=k, recorded_723=ov, recomputed=v, equal=eq))
    D.write(OUT / 'iD_label_checks.csv', recs)
    D.write(OUT / 'iD_label_reproduction.csv', repro)
    print('reproduction fields', len(repro), 'unequal', sum(not r['equal'] for r in repro))
    for r in repro:
        if not r['equal']:
            print('  UNEQUAL', r)


if __name__ == '__main__':
    main()
