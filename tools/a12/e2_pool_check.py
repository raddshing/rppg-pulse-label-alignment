"""OPS2 7.26b 3 (A12 E2): checks of the generated (ii-M) and (ii-D) pools against the 7.26a design (contact PPG and manifests
only; no pixels, no model). The checks of tools/a12/pure2x2_design.py, now on the generated pools:
  - the seven columns (target, context start, context offset, reference HR, tau, rounding key, recording) of every item equal
    to the (ii-lag) first-pool manifest, same 2384 items; model label SHA-256 equal to the (ii-pc) item's (same label);
    every stored view file present;
  - per item delay of the generator (audit/editor_a12.delay_of) equal to the design plan (cache/a12/plan/
    item_plan_PURE_first_FPm_2x2.csv, delay_M / delay_D; max |difference| <= 1e-9 frames); delay range;
  - achieved phase: angle of the Hann-windowed DFT at f* of the (ii-pc) injected wave minus that of the arm's injected wave
    (audit/editor_a12.injection_wave, the generator's function), minus the design phase (median within 1 deg, >= 90% within
    10 deg); positions inside the 330-sample context (editor_a12 raises otherwise);
  - bins: the realized (ii-D) phases wrap(360 (delay - d) / T*) have circular mean 0 and the R_b of (ii-lag) in all 14 bins;
    the realized (ii-M) phases equal mu_b.
Writes outputs/726b/e2_pool_checks.csv (refuses to overwrite); exit 1 if any check fails.
Usage (main environment): e2_pool_check.py POOL_ROOT
"""
import csv
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'audit'))
sys.path.insert(0, str(W / 'tools' / 'a11'))
import editor_a12 as EA  # noqa: E402
E = EA.E
import t1_design as T  # noqa: E402
from t1_labels import phase_at  # noqa: E402

OUT = W / 'outputs' / '726b' / 'e2_pool_checks.csv'
PLAN = W / 'cache' / 'a12' / 'plan' / 'item_plan_PURE_first_FPm_2x2.csv'
FIELDS = ('target_HR', 'context_start', 'context_offset', 'reference_HR', 'ops2_tau_rec', 'rounding_h', 'recording_id')


def read(p):
    return [r for r in csv.DictReader(open(p, newline='')) if r.get('generation_excluded', 'False') != 'True']


def main():
    root = Path(sys.argv[1])
    assert not OUT.exists(), OUT
    key = lambda r: (r['chunk_id'], r['augmentation_index'])
    lag = {key(r): r for r in read(W / 'cache' / 'pools' / 'FPm_lag_shift_all_manifest.csv')}
    pc = {key(r): r for r in read(W / 'cache' / 'pools' / 'FPm_polarity_explicit_all_manifest.csv')}
    plan = {key(r): r for r in read(PLAN)}
    checks = []
    man = {m: {key(r): r for r in read(root / f'FPm_{m}_all_manifest.csv')} for m in EA.MODES}
    for m, rows in man.items():
        same = set(rows) == set(lag) and all(tuple(rows[k][f] for f in FIELDS) == tuple(lag[k][f] for f in FIELDS) for k in lag)
        checks.append(dict(check=f'{m}: same 2384 items and seven columns as (ii-lag)', value=len(rows), passed=bool(same and len(rows) == 2384)))
        lab = sum(rows[k]['ops2_label_sha256'] == pc[k]['ops2_label_sha256'] for k in rows)
        checks.append(dict(check=f'{m}: model label SHA-256 equal to (ii-pc)', value=f'{lab}/{len(rows)}', passed=lab == len(rows)))
        ex = sum(Path(rows[k]['ops2_view_path']).is_file() for k in rows)
        checks.append(dict(check=f'{m}: stored view files present', value=f'{ex}/{len(rows)}', passed=ex == len(rows)))
    col = {'a12_M': 'delay_M', 'a12_D': 'delay_D'}
    ks = sorted(lag)
    h = np.array([float(lag[k]['target_HR']) for k in ks])
    tau = np.array([int(lag[k]['ops2_tau_rec']) for k in ks])
    Ts = 1800.0 / h
    delay = {m: np.array([EA.delay_of(hh, tt, m) for hh, tt in zip(h, tau)]) for m in EA.MODES}
    for m in EA.MODES:
        dd = float(np.abs(delay[m] - np.array([float(plan[k][col[m]]) for k in ks])).max())
        checks.append(dict(check=f'{m}: generator delay equal to the design plan (max |difference| <= 1e-9 frames)', value=f'{dd:.2e}',
                           passed=dd <= 1e-9))
        checks.append(dict(check=f'{m}: delay range (frames)', value=f'{delay[m].min():.3f} to {delay[m].max():.3f}', passed=True))
    design = {'a12_M': np.array([float(plan[k]['mu_b_deg']) for k in ks]), 'a12_D': np.array([float(plan[k]['phi_D_deg']) for k in ks])}
    cache, dev = {}, {m: [] for m in EA.MODES}
    for j, k in enumerate(ks):
        r = lag[k]
        rid = r['recording_id']
        if rid not in cache:
            cache[rid] = E.contact(E.pure_index()[rid], 'PURE', None)
        gt = cache[rid]
        cs, h0, tgt, tk = int(r['context_start']), float(r['reference_HR']), float(r['target_HR']), int(r['ops2_tau_rec'])
        f = tgt / 1800.0
        a0 = phase_at(EA.injection_wave(gt, cs, h0, tgt, tk, 'polarity_explicit')[2], f)
        for m in EA.MODES:
            wv = EA.injection_wave(gt, cs, h0, tgt, tk, m)[2]
            dev[m].append(float(T.wrap_deg(np.degrees(a0 - phase_at(wv, f)) - design[m][j])))
    for m in EA.MODES:
        dp = np.array(dev[m])
        checks.append(dict(check=f'{m}: achieved minus design phase at f* (median within 1 deg, >= 90% within 10 deg); context inside',
                           value=f'median {np.median(dp):.3f} deg, within 10 deg {np.mean(np.abs(dp) <= 10):.4f}, max |.| {np.abs(dp).max():.2f}',
                           passed=bool(abs(np.median(dp)) <= 1 and np.mean(np.abs(dp) <= 10) >= .9)))
    phL = T.wrap_deg(360.0 * (tau + Ts / 2 - EA.E.D_FRAMES) / Ts)
    real = {m: T.wrap_deg(360.0 * (delay[m] - EA.E.D_FRAMES) / Ts) for m in EA.MODES}
    worst_mu = worst_dr = worst_m = 0.0
    for lo, hi, mu in EA.MU:
        sel = (h >= lo) & (h < hi)
        muD, RD = T.circ(real['a12_D'][sel])
        worst_mu, worst_dr = max(worst_mu, abs(muD)), max(worst_dr, abs(RD - T.circ(phL[sel])[1]))
        worst_m = max(worst_m, float(np.abs(T.wrap_deg(real['a12_M'][sel] - mu)).max()))
    checks.append(dict(check='(ii-D) realized phases: circular mean 0 and R_b of (ii-lag) in all 14 bins', value=f'max |mean| {worst_mu:.1e} deg, max |dR| {worst_dr:.1e}',
                       passed=worst_mu < 1e-6 and worst_dr < 1e-9))
    checks.append(dict(check='(ii-M) realized phases equal mu_b of the bin', value=f'max |difference| {worst_m:.1e} deg', passed=worst_m < 1e-6))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['check', 'value', 'passed'], lineterminator='\n')
        w.writeheader()
        w.writerows(checks)
    for c in checks:
        print(('ok    ' if c['passed'] else 'FAILED'), c['check'], c['value'], flush=True)
    sys.exit(0 if all(c['passed'] for c in checks) else 1)


if __name__ == '__main__':
    main()
