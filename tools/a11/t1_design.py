"""OPS2 7.22 A / 7.22b A (T-1 design calculation; training data only, no pixels, no model).

Phase of an item's (i) label against its (i-pc) label at the target frequency (A10 formula, signed):
    phi = wrap(2 pi (tau - d)(h* - h0) / 1800)      [= wrap(2 pi (tau - d)(r - 1) / T0), T0 = 1800 / h0, r = h* / h0]
PURE: tau = pool tau of the recording, d = 2; UBFC (B1): tau = tau_rec of the recording, d = 1 (frame units).
Pools: PURE first pool (cache/pools_i/<bb>_i_d_all_manifest.csv, seeds 20261131-33), PURE second pool
(cache/pools_p2/<bb>_p2_i-pc_manifest.csv, seeds 20261148-50), B1 U-low (cache/b1_719/pools/<bb>_i-pc_all_manifest.csv).
Lists: PhysNet; RhythmFormer/FactorizePhys (the two backbones share items and targets; checked).

Arms (7.22b A.1):
  (i-R)  each U-low recording j (31, sorted by subject number) gets PURE training recording
         P[numpy.random.default_rng([20261162, a]).choice(47, 31, replace=False)[j]] (P = the 47 first-pool recordings
         sorted by recording ID; a = 0, the next value a + 1 if the distribution check fails, at most 3 changes);
         the same assignment on both lists. Item (target h*) of recording j: c = (tau_k - 2)(h* - h0_k) / 1800 cycles,
         tau_k = pool tau of the assigned PURE recording, h0_k = median reference HR of its chunks in the first pool of
         the same list; label shift = 1 (r - 1) + c T0 source frames, T0 = 1800 / h0 of the UBFC item (unwrapped).
  (i-M)  UBFC: per list and 5 bpm target bin, circular mean mu_b and resultant length R_b of the wrapped (i-R) phases;
         every item of the bin gets mu_b (principal angle): shift = 1 (r - 1) + mu_b T0 / (2 pi).
         PURE: per pool (first, second) and list, the same from that pool's (i) phases; shift = 2 (r - 1) + mu_b T0 / (2 pi).
         Merge rule (R_b < 0.3): the group with the smallest R below 0.3 is merged with its neighbouring group of larger R
         (equal: the lower one), recomputed, repeated until every group has R >= 0.3.
Distribution check (7.22b A.3): targets 100-120 and 120-140 bpm, both lists: |mean |phi|(i-R) - mean |phi|(PURE (i), first
pool, same list)| <= 5 deg and |R(i-R) - R(PURE (i))| <= 0.05.
Writes outputs/722/A/{t1_phase_bins.csv, t1_assignment_attempts.csv, t1_assignment_summary.csv, t1_iM_groups.csv,
t1_checks_design.csv} and server-only cache/a11/plan/{iR_assignment.csv, item_plan_<corpus>_<pool>_<backbone>.csv}
(refuses to overwrite).
"""
import csv
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '722' / 'A'
PLAN = W / 'cache' / 'a11' / 'plan'
KEY_R = 20261162
BINS5 = [(lo, lo + 5) for lo in range(70, 140, 5)]
BANDS = [('100-120', 100, 120), ('120-140', 120, 140), ('100-140', 100, 140)]
LISTS = {'PhysNet': ['PhysNet'], 'RhythmFormer/FactorizePhys': ['RhythmFormer', 'FPm']}
LIST_OF = {'PhysNet': 'PhysNet', 'RhythmFormer': 'RhythmFormer/FactorizePhys', 'FPm': 'RhythmFormer/FactorizePhys'}
MANIFEST = {('PURE', 'first'): 'cache/pools_i/{b}_i_d_all_manifest.csv',
            ('PURE', 'second'): 'cache/pools_p2/{b}_p2_i-pc_manifest.csv',
            ('UBFC', 'B1'): 'cache/b1_719/pools/{b}_i-pc_all_manifest.csv'}
D = {'PURE': 2, 'UBFC': 1}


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


def wrap_deg(x):
    return np.degrees(np.angle(np.exp(1j * np.radians(x))))


def circ(ph_deg):
    z = np.exp(1j * np.radians(np.asarray(ph_deg, float))).mean()
    return float(np.degrees(np.angle(z))), float(abs(z))


def stats(h, ph, lo, hi):
    m = (h >= lo) & (h < hi)
    if not m.any():
        return dict(items=0, circular_mean_deg='', resultant_length='', mean_abs_phase_deg='', median_abs_phase_deg='')
    mu, R = circ(ph[m])
    return dict(items=int(m.sum()), circular_mean_deg=mu, resultant_length=R, mean_abs_phase_deg=float(np.abs(ph[m]).mean()),
                median_abs_phase_deg=float(np.median(np.abs(ph[m]))))


def bin_rows(label, h, ph, lo_all=70):
    out = [dict(label, targets='all', **stats(h, ph, -1e9, 1e9))]
    out += [dict(label, targets=f'{lo}-{hi}', **stats(h, ph, lo, hi)) for lo, hi in BINS5 if hi > lo_all]
    out += [dict(label, targets=n, **stats(h, ph, lo, hi)) for n, lo, hi in BANDS]
    return out


def items(corpus, pool, b):
    return read(W / MANIFEST[(corpus, pool)].format(b=b))


def tau_of(r):
    return float(r.get('ops2_tau_rec') or r['tau_rec'])


def phase_i(corpus, rs):
    h = np.array([float(r['target_HR']) for r in rs])
    h0 = np.array([float(r['reference_HR']) for r in rs])
    tau = np.array([tau_of(r) for r in rs])
    return h, wrap_deg(360.0 * (tau - D[corpus]) * (h - h0) / 1800.0)


def subject_number(rid):
    return int(''.join(ch for ch in rid if ch.isdigit()))


def merge_groups(h, ph, bins):
    """Groups of adjacent 5 bpm bins with R >= 0.3 (rule in the module docstring); [(lo, hi, mu, R, n, merged_from)]."""
    groups = [[lo, hi] for lo, hi in bins if ((h >= lo) & (h < hi)).any()]

    def ev(g):
        m = (h >= g[0]) & (h < g[1])
        mu, R = circ(ph[m])
        return mu, R, int(m.sum())
    while True:
        vals = [ev(g) for g in groups]
        low = [i for i, v in enumerate(vals) if v[1] < 0.3]
        if not low or len(groups) == 1:
            break
        i = min(low, key=lambda i: vals[i][1])
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        j = max(nb, key=lambda j: (vals[j][1], -j))
        a, b = sorted((i, j))
        groups[a:b + 1] = [[groups[a][0], groups[b][1]]]
    return [(g[0], g[1], *ev(g)) for g in groups]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLAN.mkdir(parents=True, exist_ok=True)
    names = ['t1_phase_bins.csv', 't1_assignment_attempts.csv', 't1_assignment_summary.csv', 't1_iM_groups.csv',
             't1_checks_design.csv']
    for n in names:
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    checks, bins, groups_out = [], [], []
    # pools and the shared-items check of the two backbones of a list
    data = {}
    for (corpus, pool) in MANIFEST:
        for b in ('PhysNet', 'RhythmFormer', 'FPm'):
            data[(corpus, pool, b)] = items(corpus, pool, b)
        key = lambda r: (r['chunk_id'], r['augmentation_index'], r['target_HR'], r['reference_HR'], str(tau_of(r)))
        same = sorted(map(key, data[(corpus, pool, 'RhythmFormer')])) == sorted(map(key, data[(corpus, pool, 'FPm')]))
        checks.append(dict(check=f'{corpus} {pool}: RhythmFormer and FactorizePhys items, targets, reference HR and tau equal',
                           value=len(data[(corpus, pool, 'FPm')]), passed=same))
    # PURE (i) and B1 (i) phases
    for (corpus, pool) in MANIFEST:
        for lname, bbs in LISTS.items():
            h, ph = phase_i(corpus, data[(corpus, pool, bbs[0])])
            bins += bin_rows(dict(corpus=corpus, pool=pool, list=lname, arm='(i)'), h, ph)
    # (i-R) assignment
    ulow = {}
    for lname, bbs in LISTS.items():
        for r in data[('UBFC', 'B1', bbs[0])]:
            ulow[r['recording_id']] = r['subject_id']
    U = sorted(ulow, key=subject_number)
    P = sorted({r['recording_id'] for r in data[('PURE', 'first', 'PhysNet')]})
    assert len(U) == 31 and len(P) == 47, (len(U), len(P))
    tau_k = {}
    for b in ('PhysNet', 'RhythmFormer', 'FPm'):
        for r in data[('PURE', 'first', b)]:
            assert tau_k.setdefault(r['recording_id'], tau_of(r)) == tau_of(r)
    h0_k = {}
    for lname, bbs in LISTS.items():
        ch = {}
        for r in data[('PURE', 'first', bbs[0])]:
            ch.setdefault(r['recording_id'], {})[r['chunk_id']] = float(r['reference_HR'])
        h0_k[lname] = {k: float(np.median(list(v.values()))) for k, v in ch.items()}
    pure_ref = {}
    for lname, bbs in LISTS.items():
        h, ph = phase_i('PURE', data[('PURE', 'first', bbs[0])])
        pure_ref[lname] = {n: stats(h, ph, lo, hi) for n, lo, hi in BANDS}
    attempts, chosen = [], None
    for a in range(4):
        perm = np.random.default_rng([KEY_R, a]).choice(len(P), len(U), replace=False)
        assign = {u: P[int(perm[j])] for j, u in enumerate(U)}
        ok_all, res = True, {}
        for lname, bbs in LISTS.items():
            rs = data[('UBFC', 'B1', bbs[0])]
            h = np.array([float(r['target_HR']) for r in rs])
            k = [assign[r['recording_id']] for r in rs]
            c = np.array([(tau_k[x] - 2) * (hh - h0_k[lname][x]) / 1800.0 for x, hh in zip(k, h)])
            ph = wrap_deg(360.0 * c)
            res[lname] = (h, ph, c)
            for n, lo, hi in BANDS[:2]:
                s, p = stats(h, ph, lo, hi), pure_ref[lname][n]
                d_abs = s['mean_abs_phase_deg'] - p['mean_abs_phase_deg']
                d_R = s['resultant_length'] - p['resultant_length']
                ok = abs(d_abs) <= 5 and abs(d_R) <= 0.05
                ok_all &= ok
                attempts.append(dict(attempt=a, key=f'[{KEY_R}, {a}]', list=lname, targets=n, items=s['items'],
                                     iR_mean_abs_phase_deg=s['mean_abs_phase_deg'], PURE_i_mean_abs_phase_deg=p['mean_abs_phase_deg'],
                                     difference_deg=d_abs, iR_resultant_length=s['resultant_length'],
                                     PURE_i_resultant_length=p['resultant_length'], difference_R=d_R, within_5deg_005=ok))
        if ok_all:
            chosen = (a, assign, res)
            break
    checks.append(dict(check='(i-R) distribution check (100-120 and 120-140 bpm, both lists, +-5 deg and +-0.05)',
                       value=f'key [{KEY_R}, {chosen[0]}] passed' if chosen else 'no key of 4 passed', passed=chosen is not None))
    write(OUT / 't1_assignment_attempts.csv', attempts)
    if chosen is None:
        write(OUT / 't1_checks_design.csv', checks)
        sys.exit('(i-R) distribution check failed with 4 keys; report before training')
    a, assign, res = chosen
    # server-only assignment (recording IDs) and the aggregate summary for reports
    write(PLAN / 'iR_assignment.csv', [dict(ubfc_recording=u, pure_recording=assign[u], tau_k=tau_k[assign[u]],
                                            h0_k_PhysNet=h0_k['PhysNet'][assign[u]],
                                            h0_k_RhythmFormer_FactorizePhys=h0_k['RhythmFormer/FactorizePhys'][assign[u]],
                                            key=f'[{KEY_R}, {a}]') for u in U])
    cnt = {p: 0 for p in P}
    for u in U:
        cnt[assign[u]] += 1
    taus = np.array([tau_k[assign[u]] for u in U])
    summ = [dict(quantity='key used', value=f'[{KEY_R}, {a}]'),
            dict(quantity='UBFC U-low recordings (one per subject)', value=len(U)),
            dict(quantity='PURE first-pool training recordings', value=len(P)),
            dict(quantity='PURE recordings assigned once', value=sum(v == 1 for v in cnt.values())),
            dict(quantity='PURE recordings assigned more than once', value=sum(v > 1 for v in cnt.values())),
            dict(quantity='PURE recordings not assigned', value=sum(v == 0 for v in cnt.values())),
            dict(quantity='PURE subjects among the assigned recordings', value=len({assign[u][:2] for u in U}))]
    for nm, arr in [('tau_k of the assigned recordings (frames)', taus)] + [
            (f'h0_k of the assigned recordings, {ln} list (bpm)', np.array([h0_k[ln][assign[u]] for u in U])) for ln in LISTS] + [
            ('tau of all 47 PURE recordings (frames)', np.array([tau_k[p] for p in P]))] + [
            (f'h0_k of all 47 PURE recordings, {ln} list (bpm)', np.array([h0_k[ln][p] for p in P])) for ln in LISTS]:
        summ.append(dict(quantity=nm, value='', minimum=float(arr.min()), q25=float(np.quantile(arr, .25)),
                         median=float(np.median(arr)), q75=float(np.quantile(arr, .75)), maximum=float(arr.max()),
                         mean=float(arr.mean())))
    vals, nums = np.unique(taus, return_counts=True)
    summ.append(dict(quantity='tau_k values of the assigned recordings: count per value',
                     value='; '.join(f'{int(v)}: {n}' for v, n in zip(vals, nums))))
    write(OUT / 't1_assignment_summary.csv', summ)
    # (i-R) and UBFC (i-M) phases; PURE (i-M)
    plan_rows = {}
    for lname, bbs in LISTS.items():
        h, ph, c = res[lname]
        bins += bin_rows(dict(corpus='UBFC', pool='B1', list=lname, arm='(i-R)'), h, ph, lo_all=100)
        g = merge_groups(h, ph, [x for x in BINS5 if x[0] >= 100])
        mu = np.empty(len(h))
        for lo, hi, m, R, n in g:
            sel = (h >= lo) & (h < hi)
            mu[sel] = m
            groups_out.append(dict(corpus='UBFC', pool='B1', list=lname, source='(i-R) wrapped phases', group=f'{lo}-{hi}',
                                   merged=hi - lo > 5, items=n, mu_deg=m, resultant_length=R))
        bins += bin_rows(dict(corpus='UBFC', pool='B1', list=lname, arm='(i-M)'), h, mu, lo_all=100)
        for b in bbs:
            rs = data[('UBFC', 'B1', b)]
            assert np.array_equal(np.array([float(r['target_HR']) for r in rs]), h)
            plan_rows[('UBFC', 'B1', b)] = [dict(chunk_id=r['chunk_id'], augmentation_index=r['augmentation_index'],
                                                 pool_index=r['pool_index'], recording_id=r['recording_id'],
                                                 pure_recording=assign[r['recording_id']], c_iR_cycles=float(cc),
                                                 phi_iR_deg=float(p), mu_iM_deg=float(m))
                                            for r, cc, p, m in zip(rs, c, ph, mu)]
    for pool in ('first', 'second'):
        for lname, bbs in LISTS.items():
            h, ph = phase_i('PURE', data[('PURE', pool, bbs[0])])
            g = merge_groups(h, ph, BINS5)
            mu = np.empty(len(h))
            for lo, hi, m, R, n in g:
                sel = (h >= lo) & (h < hi)
                mu[sel] = m
                groups_out.append(dict(corpus='PURE', pool=pool, list=lname, source='(i) wrapped phases', group=f'{lo}-{hi}',
                                       merged=hi - lo > 5, items=n, mu_deg=m, resultant_length=R))
            bins += bin_rows(dict(corpus='PURE', pool=pool, list=lname, arm='(i-M)'), h, mu)
            for b in bbs:
                rs = data[('PURE', pool, b)]
                hb, phb = phase_i('PURE', rs)
                assert np.array_equal(hb, h) and np.array_equal(phb, ph)
                plan_rows[('PURE', pool, b)] = [dict(chunk_id=r['chunk_id'], augmentation_index=r['augmentation_index'],
                                                     pool_index=r['pool_index'], recording_id=r['recording_id'],
                                                     phi_i_deg=float(p), mu_iM_deg=float(m)) for r, p, m in zip(rs, ph, mu)]
    for (corpus, pool, b), rows in plan_rows.items():
        p = PLAN / f'item_plan_{corpus}_{pool}_{b}.csv'
        assert not p.exists()
        write(p, rows)
    write(OUT / 't1_phase_bins.csv', bins)
    write(OUT / 't1_iM_groups.csv', groups_out)
    write(OUT / 't1_checks_design.csv', checks)
    for c in checks:
        print(c)
    for x in attempts:
        print(x)


if __name__ == '__main__':
    main()
