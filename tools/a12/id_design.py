"""OPS2 7.26a 1 (A12 design): U-low (i-D), the dispersion-only arm. Training data only (pool manifests and the A11 T-1 item
plans; no pixels, no model, no label file written).

Item phase of (i-D) (7.26a 1): phi_D = wrap(phi_k - mu_b) to (-180, 180] deg, where phi_k is the item's (i-R) phase
(cache/a11/plan/item_plan_UBFC_B1_<b>.csv, phi_iR_deg = wrap(360 c), c = (tau_k - 2)(h* - h0_k) / 1800, key [20261162, 2])
and mu_b the circular mean of the (i-R) phases of the item's 5-bpm target bin, same list. Label shift d (r - 1) +
phi_D T0 / 360 source frames (UBFC: d = 1, T0 = 1800 / h0). Hence every bin of (i-D) has circular mean 0 and the
resultant length R_b of (i-R).
mu_b is recomputed here from the 5-bpm bins and compared with the (i-M) value of the plan (mu_iM_deg; A11 merged no bin).
Lists: PhysNet; RhythmFormer/FactorizePhys (shared items and targets; the plan files of RhythmFormer and FPm are compared).
Phases of (i) (UBFC B1 manifest tau_rec, d = 1), (i-R), (i-M) and (i-D) by band (100-120, 120-140, 100-140 bpm) and by 5-bpm
bin: items, mean |phi|, median |phi|, resultant length R, circular mean.
Writes outputs/726a/iD_bands.csv, iD_bins5.csv, iD_design_checks.csv (refuses to overwrite) and the server-only plans
cache/a12/plan/item_plan_UBFC_B1_<b>_iD.csv. Usage: python3 -B id_design.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'tools' / 'a11'))
import t1_design as T  # noqa: E402  (items, phase_i, wrap_deg, circ, stats, BANDS, LISTS, PLAN)

OUT = W / 'outputs' / '726a'
PLAN = W / 'cache' / 'a12' / 'plan'
BINS5 = [(lo, lo + 5) for lo in range(100, 140, 5)]
BACKBONES = ('PhysNet', 'RhythmFormer', 'FPm')


def read(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def write(p, rows):
    assert not Path(p).exists(), p
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def bin_of(h):
    out = np.full(len(h), -1)
    for i, (lo, hi) in enumerate(BINS5):
        out[(h >= lo) & (h < hi)] = i
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLAN.mkdir(parents=True, exist_ok=True)
    for n in ('iD_bands.csv', 'iD_bins5.csv', 'iD_design_checks.csv'):
        assert not (OUT / n).exists(), n
    checks, bands, bins = [], [], []
    plans = {}
    for b in BACKBONES:
        pc = T.items('UBFC', 'B1', b)
        plan = read(T.PLAN / f'item_plan_UBFC_B1_{b}.csv')
        assert len(plan) == len(pc)
        assert all((r['chunk_id'], r['augmentation_index'], r['pool_index']) == (p['chunk_id'], p['augmentation_index'], p['pool_index'])
                   for r, p in zip(pc, plan))
        plans[b] = (pc, plan)
    # the two backbones of the RhythmFormer/FactorizePhys list share items, targets and (i-R)/(i-M) plans
    k = lambda p: (p['chunk_id'], p['augmentation_index'], p['phi_iR_deg'], p['mu_iM_deg'], p['c_iR_cycles'])
    same = [k(p) for p in plans['RhythmFormer'][1]] == [k(p) for p in plans['FPm'][1]]
    checks.append(dict(check='RhythmFormer and FactorizePhys plans: same items, (i-R) cycles, (i-R) phases and (i-M) means',
                       value=len(plans['FPm'][1]), passed=same))
    for b in BACKBONES:
        lname = T.LIST_OF[b]
        pc, plan = plans[b]
        h = np.array([float(r['target_HR']) for r in pc])
        assert ((h >= 100) & (h < 140)).all()
        phR = np.array([float(p['phi_iR_deg']) for p in plan])
        muM = np.array([float(p['mu_iM_deg']) for p in plan])
        c = np.array([float(p['c_iR_cycles']) for p in plan])
        checks.append(dict(check=f'{b}: plan (i-R) phase = wrap(360 c)', value=float(np.abs(T.wrap_deg(360 * c) - phR).max()),
                           passed=bool(np.abs(T.wrap_deg(360 * c) - phR).max() < 1e-9)))
        bi = bin_of(h)
        mu = np.empty(len(h))
        for i, (lo, hi) in enumerate(BINS5):
            m = bi == i
            mu[m] = T.circ(phR[m])[0]
        dmu = np.abs(T.wrap_deg(mu - muM)).max()
        checks.append(dict(check=f'{b}: 5-bpm circular mean of (i-R) = (i-M) plan mean (no bin merged)', value=float(dmu),
                           passed=bool(dmu < 1e-9)))
        phD = T.wrap_deg(phR - mu)
        assert np.all(np.abs(phD) <= 180)
        hi_, phi_i = T.phase_i('UBFC', pc)
        assert np.array_equal(hi_, h)
        plans[b] = (pc, plan, h, phi_i, phR, muM, phD, mu)
        rows = [dict(chunk_id=p['chunk_id'], augmentation_index=p['augmentation_index'], pool_index=p['pool_index'],
                     recording_id=p['recording_id'], pure_recording=p['pure_recording'], target_HR=r['target_HR'],
                     phi_iR_deg=float(a), mu_b_deg=float(m), phi_iD_deg=float(d))
                for r, p, a, m, d in zip(pc, plan, phR, mu, phD)]
        write(PLAN / f'item_plan_UBFC_B1_{b}_iD.csv', rows)
        # per-bin properties of (i-D)
        for i, (lo, hi) in enumerate(BINS5):
            m = bi == i
            muR, RR = T.circ(phR[m])
            muD, RD = T.circ(phD[m])
            checks.append(dict(check=f'{b} {lo}-{hi}: (i-D) circular mean 0 and R_b equal to (i-R)', value=f'{muD:.2e} deg, dR {RD - RR:.1e}',
                               passed=bool(abs(muD) < 1e-6 and abs(RD - RR) < 1e-12)))
    for lname, bbs in T.LISTS.items():
        pc, plan, h, phi_i, phR, muM, phD, mu = plans[bbs[0]]
        for arm, ph in (('(i)', phi_i), ('(i-R)', phR), ('(i-M)', muM), ('(i-D)', phD)):
            for n, lo, hi in T.BANDS:
                bands.append(dict(list=lname, arm=arm, targets=n, **T.stats(h, ph, lo, hi)))
            if arm in ('(i-R)', '(i-D)', '(i)'):
                for lo, hi in BINS5:
                    bins.append(dict(list=lname, arm=arm, targets=f'{lo}-{hi}', **T.stats(h, ph, lo, hi)))
    write(OUT / 'iD_bands.csv', bands)
    write(OUT / 'iD_bins5.csv', bins)
    write(OUT / 'iD_design_checks.csv', checks)
    print('checks', len(checks), 'failed', sum(not c['passed'] for c in checks))
    for c in checks:
        if not c['passed']:
            print('  FAILED', c)
    for r in bands:
        print(r['list'], r['arm'], r['targets'], f"n {r['items']}", f"mean|phi| {r['mean_abs_phase_deg']:.1f}",
              f"R {r['resultant_length']:.2f}", f"mu {r['circular_mean_deg']:.1f}")


if __name__ == '__main__':
    main()
