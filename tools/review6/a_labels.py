"""OPS2 7.24 A2 and A3 (sixth internal review; training-item records only: no pixels, no model, no new labels).
Definitions in docs/REVIEW6_ANALYSES.txt (written before these values were computed). tools/a11/t1_design.py is imported
unchanged (items, phase_i, stats, circ, wrap_deg, bins, bands, lists).

Item phase phi (deg) of the label against its (i-pc) label at the target frequency:
  (i-R), (i-M): a11_design_phase_deg of the label manifests of the written A11 labels
    (cache/a11/pools/<corpus>_<pool>_<backbone>_<arm>_manifest.csv); list PhysNet from the PhysNet manifest, list
    RhythmFormer/FactorizePhys from the FactorizePhys manifest (the RhythmFormer manifest, where it exists, must give the
    same items, targets and phases);
  (i): t1_design.phase_i on the (i-pc) pool items of t1_design.MANIFEST (list's first backbone, as t1_design).
A2  per arm, pool and list, target bands 100-120, 120-140, 100-140 bpm: items, mean |phi|, R, circular mean, the values
    printed in the T-1 design (results/a11/t1/t1_design_values.txt) and the differences; shares of items with 60 <= |phi| <= 120 and |phi| >= 150 deg;
    the achieved-minus-design phase of the label checks (outputs/723/A/t1_checks_v2.csv), copied.
A3  bin fit mu_b = phi0 + 360 f dt (f = bin centre / 1800 cycles per frame; unwrapped bin values, OLS, unweighted) for the
    (i-M) arms (item values) and for B1 (i) (bin circular means); the same fit of the bin values printed in the design
    document; (i-R) recording components (tau_k - 2, theta_k) and B1 (i) recording components (tau_rec - 1, theta);
    deviations wrap(phi - mu_b) of (i-R), B1 (i) and PURE (i) items, per band R and mean |deviation|.
Writes outputs/724/A/labels/{a2_bands,a2_checks_copied,a3_fit,a3_recording_components,a3_deviation,a23_item_checks}.csv
(refuses to overwrite). Usage: a_labels.py (any environment with numpy and pandas).
"""
import csv
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'tools' / 'a11'))
import t1_design as T  # noqa: E402

OUT = W / 'outputs' / '724' / 'A' / 'labels'
POOLS = W / 'cache' / 'a11' / 'pools'
PLAN = W / 'cache' / 'a11' / 'plan'
FILEB = {'PhysNet': 'PhysNet', 'RhythmFormer/FactorizePhys': 'FPm'}
POOLNAME = {('UBFC', 'B1'): 'UBFC B1', ('PURE', 'first'): 'PURE first', ('PURE', 'second'): 'PURE second'}


def design_doc():
    env = {'GIT_OPTIONAL_LOCKS': '0', 'PATH': '/usr/bin:/bin'}
    txt = (W / 'results' / 'a11' / 't1' / 't1_design_values.txt').read_text()  # public version: the lines of the T-1 design
    bands, bins = {}, {}
    for line in txt.splitlines():
        m = re.match(r'\s+(UBFC B1|PURE first|PURE second) (\(i\)|\(i-R\)|\(i-M\)), (PhysNet|RhythmFormer/FactorizePhys): (.*)$', line)
        if m and 'bpm' in m[4]:
            for b in re.finditer(r'(\d+-\d+) bpm (-?[\d.]+) / (-?[\d.]+) / (-?[\d.]+) \(n (\d+)\)', m[4]):
                bands[(m[1], m[2], m[3], b[1])] = dict(mean_abs=float(b[2]), R=float(b[3]), mean=float(b[4]), n=int(b[5]))
        m = re.match(r'\s+\(i-M\) (UBFC B1|PURE first|PURE second), (PhysNet|RhythmFormer/FactorizePhys): (.*)$', line)
        if m:
            bins[(m[1], m[2])] = [(int(b[1]), int(b[2]), float(b[3])) for b in re.finditer(r'(\d+)-(\d+) (-?[\d.]+) deg', m[3])]
    return bands, bins


def manifest(corpus, pool, b, arm):
    p = POOLS / f'{corpus}_{pool}_{b}_{arm}_manifest.csv'
    return pd.read_csv(p, usecols=['chunk_id', 'augmentation_index', 'pool_index', 'recording_id', 'target_HR',
                                    'reference_HR', 'a11_design_phase_deg', 'a11_cycles'])


def arm_items(corpus, pool, lname, arm, checks):
    """(h, phi, recording, reference HR, tau) of the items of one arm, pool and list."""
    if arm == '(i)':
        rs = T.items(corpus, pool, T.LISTS[lname][0])
        h, ph = T.phase_i(corpus, rs)
        return pd.DataFrame(dict(h=h, phi=ph, rec=[r['recording_id'] for r in rs], h0=[float(r['reference_HR']) for r in rs],
                                 tau=[T.tau_of(r) for r in rs], key=[(r['chunk_id'], r['augmentation_index']) for r in rs]))
    a = {'(i-R)': 'iR', '(i-M)': 'iM'}[arm]
    m = manifest(corpus, pool, FILEB[lname], a)
    if lname != 'PhysNet' and (POOLS / f'{corpus}_{pool}_RhythmFormer_{a}_manifest.csv').exists():
        r = manifest(corpus, pool, 'RhythmFormer', a)
        same = (len(r) == len(m) and (r[['chunk_id', 'augmentation_index', 'target_HR', 'a11_design_phase_deg']].to_numpy() ==
                                      m[['chunk_id', 'augmentation_index', 'target_HR', 'a11_design_phase_deg']].to_numpy()).all())
        checks.append(dict(check=f'{POOLNAME[(corpus, pool)]} {arm}: RhythmFormer and FactorizePhys manifests give the same items, '
                                 'targets and design phases', value=len(m), passed=bool(same)))
    pc = T.items(corpus, pool, T.LISTS[lname][0] if lname == 'PhysNet' else 'FPm')
    same = [(x['chunk_id'], str(x['augmentation_index'])) for x in pc] == list(zip(m.chunk_id, m.augmentation_index.astype(str)))
    checks.append(dict(check=f'{POOLNAME[(corpus, pool)]} {arm} {lname}: manifest items = (i-pc) pool items, same order',
                       value=len(m), passed=bool(same)))
    return pd.DataFrame(dict(h=m.target_HR.to_numpy(float), phi=m.a11_design_phase_deg.to_numpy(float), rec=m.recording_id,
                             h0=m.reference_HR.to_numpy(float), tau=np.nan, key=list(zip(m.chunk_id, m.augmentation_index.astype(str)))))


def fit(centres, mu_deg):
    f = np.asarray(centres, float) / 1800.0
    y = np.degrees(np.unwrap(np.radians(np.asarray(mu_deg, float))))
    X = np.c_[np.ones(len(f)), 360.0 * f]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return dict(phi0_deg=float(T.wrap_deg(beta[0])), dt_frames=float(beta[1]), residual_RMS_deg=float(np.sqrt(np.mean(res ** 2))),
                bins=len(f), residual_max_abs_deg=float(np.abs(res).max()))


def bin_of(h, lo_all):
    out = np.full(len(h), -1)
    for i, (lo, hi) in enumerate(T.BINS5):
        out[(h >= lo) & (h < hi) & (lo >= lo_all)] = i
    return out


def main():
    names = ['a2_bands.csv', 'a2_checks_copied.csv', 'a3_fit.csv', 'a3_recording_components.csv', 'a3_deviation.csv',
             'a23_item_checks.csv']
    for n in names:
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    doc_bands, doc_bins = design_doc()
    checks, a2, fits, comps, dev = [], [], [], [], []
    sets = [('UBFC', 'B1', '(i)'), ('UBFC', 'B1', '(i-R)'), ('UBFC', 'B1', '(i-M)'), ('PURE', 'first', '(i)'),
            ('PURE', 'first', '(i-M)'), ('PURE', 'second', '(i)'), ('PURE', 'second', '(i-M)')]
    items = {}
    for corpus, pool, arm in sets:
        for lname in T.LISTS:
            d = arm_items(corpus, pool, lname, arm, checks)
            items[(corpus, pool, arm, lname)] = d
            for band, lo, hi in T.BANDS:
                s = T.stats(d.h.to_numpy(), d.phi.to_numpy(), lo, hi)
                x = np.abs(d.phi[(d.h >= lo) & (d.h < hi)].to_numpy())
                doc = doc_bands.get((POOLNAME[(corpus, pool)], arm, lname, band), {})
                a2.append(dict(corpus=corpus, pool=pool, arm=arm, list=lname, band=band, items=s['items'],
                               mean_abs_phase_deg=s['mean_abs_phase_deg'], resultant_length=s['resultant_length'],
                               circular_mean_deg=s['circular_mean_deg'],
                               share_abs_phase_60_120=float(np.mean((x >= 60) & (x <= 120))),
                               share_abs_phase_ge_150=float(np.mean(x >= 150)),
                               design_doc_items=doc.get('n'), design_doc_mean_abs_phase_deg=doc.get('mean_abs'),
                               design_doc_resultant_length=doc.get('R'), design_doc_circular_mean_deg=doc.get('mean'),
                               diff_mean_abs_phase_deg=s['mean_abs_phase_deg'] - doc['mean_abs'] if doc else np.nan,
                               diff_resultant_length=s['resultant_length'] - doc['R'] if doc else np.nan,
                               diff_circular_mean_deg=float(T.wrap_deg(s['circular_mean_deg'] - doc['mean'])) if doc else np.nan,
                               items_equal_design_doc=(s['items'] == doc.get('n')) if doc else None))
    # A3: (i-M) bin fits from the item values, and the same fit of the printed bin values
    mu = {}
    for corpus, pool, arm in sets:
        if arm != '(i-M)':
            continue
        for lname in T.LISTS:
            d = items[(corpus, pool, arm, lname)]
            lo_all = 100 if corpus == 'UBFC' else 70
            bi = bin_of(d.h.to_numpy(), lo_all)
            assert (bi >= 0).all()
            cen, val = [], []
            for i in sorted(set(bi)):
                v = d.phi[bi == i].unique()
                assert len(v) == 1, (corpus, pool, lname, i)
                cen.append(T.BINS5[i][0] + 2.5)
                val.append(float(v[0]))
            mu[(corpus, pool, lname)] = dict(zip([c - 2.5 for c in cen], val))
            base = dict(corpus=corpus, pool=pool, arm='(i-M)', list=lname)
            fits.append(dict(base, source='item values (label manifests)', **fit(cen, val)))
            db = doc_bins[(POOLNAME[(corpus, pool)], lname)]
            fits.append(dict(base, source='bin values printed in the T-1 design', **fit([a + 2.5 for a, _, _ in db], [m for _, _, m in db])))
            checks.append(dict(check=f'{POOLNAME[(corpus, pool)]} (i-M) {lname}: printed bin values = item values rounded to 0.1 deg',
                               value=len(db), passed=bool(len(db) == len(val) and all(abs(round(v, 1) - m) < 1e-9 or abs(v - m) <= 0.05 + 1e-9
                                                                                      for v, (_, _, m) in zip(val, db)))))
    for lname in T.LISTS:
        d = items[('UBFC', 'B1', '(i)', lname)]
        bi = bin_of(d.h.to_numpy(), 100)
        d = d[bi >= 0]
        bi = bi[bi >= 0]
        cen, val, own = [], [], {}
        for i in sorted(set(bi)):
            m_, R_ = T.circ(d.phi[bi == i])
            cen.append(T.BINS5[i][0] + 2.5)
            val.append(m_)
            own[T.BINS5[i][0]] = m_
        mu[('UBFC', 'B1 (i) own bins', lname)] = own
        fits.append(dict(corpus='UBFC', pool='B1', arm='(i)', list=lname, source='bin circular means of the item phases', **fit(cen, val)))
    # (i-R) and B1 (i) recording components
    asg = pd.read_csv(PLAN / 'iR_assignment.csv')
    assert len(asg) == 31
    for lname, col in (('PhysNet', 'h0_k_PhysNet'), ('RhythmFormer/FactorizePhys', 'h0_k_RhythmFormer_FactorizePhys')):
        dl = asg.tau_k.to_numpy(float) - 2
        th = T.wrap_deg(-360.0 * dl * asg[col].to_numpy(float) / 1800.0)
        cm, R = T.circ(th)
        comps.append(dict(corpus='UBFC', pool='B1', arm='(i-R)', list=lname, recordings=len(asg), component='delay tau_k - 2 (frames)',
                          mean=float(dl.mean()), sd=float(dl.std(ddof=1)), minimum=float(dl.min()), maximum=float(dl.max())))
        comps.append(dict(corpus='UBFC', pool='B1', arm='(i-R)', list=lname, recordings=len(asg),
                          component='intercept theta_k = -360 (tau_k - 2) h0_k / 1800 (deg, wrapped)', mean=float(th.mean()),
                          sd=float(th.std(ddof=1)), minimum=float(th.min()), maximum=float(th.max()), circular_mean_deg=cm,
                          resultant_length=R))
        d = items[('UBFC', 'B1', '(i)', lname)]
        g = d.groupby('rec').agg(tau=('tau', 'first'), taus=('tau', 'nunique'), h0=('h0', 'median')).reset_index()
        assert (g.taus == 1).all()
        dl = g.tau.to_numpy(float) - 1
        th = T.wrap_deg(-360.0 * dl * g.h0.to_numpy(float) / 1800.0)
        cm, R = T.circ(th)
        comps.append(dict(corpus='UBFC', pool='B1', arm='(i)', list=lname, recordings=len(g), component='delay tau_rec - 1 (frames)',
                          mean=float(dl.mean()), sd=float(dl.std(ddof=1)), minimum=float(dl.min()), maximum=float(dl.max())))
        comps.append(dict(corpus='UBFC', pool='B1', arm='(i)', list=lname, recordings=len(g),
                          component='intercept theta = -360 (tau_rec - 1) h0 / 1800 (deg, wrapped; h0 = median chunk reference HR)',
                          mean=float(th.mean()), sd=float(th.std(ddof=1)), minimum=float(th.min()), maximum=float(th.max()),
                          circular_mean_deg=cm, resultant_length=R))
    # deviations from mu_b
    for (corpus, pool, arm, ref) in [('UBFC', 'B1', '(i-R)', ('UBFC', 'B1')), ('UBFC', 'B1', '(i)', ('UBFC', 'B1')),
                                     ('UBFC', 'B1', '(i)', ('UBFC', 'B1 (i) own bins')), ('PURE', 'first', '(i)', ('PURE', 'first')),
                                     ('PURE', 'second', '(i)', ('PURE', 'second'))]:
        for lname in T.LISTS:
            d = items[(corpus, pool, arm, lname)]
            m = mu[(ref[0], ref[1], lname)]
            lo_b = np.floor(d.h.to_numpy() / 5) * 5
            ok = np.array([x in m for x in lo_b])
            dd = d[ok].assign(dev=T.wrap_deg(d.phi[ok].to_numpy() - np.array([m[x] for x in lo_b[ok]])))
            for band, lo, hi in T.BANDS:
                x = dd[(dd.h >= lo) & (dd.h < hi)]
                cm, R = T.circ(x.dev) if len(x) else (np.nan, np.nan)
                dev.append(dict(corpus=corpus, pool=pool, arm=arm, list=lname,
                                reference=('(i-M) mu_b of the same pool and list' if 'own' not in ref[1] else 'own 5 bpm bin circular means'),
                                band=band, items=len(x), resultant_length=R, circular_mean_deg=cm,
                                mean_abs_deviation_deg=float(np.abs(x.dev).mean()) if len(x) else np.nan))
    chk = pd.read_csv(W / 'outputs' / '723' / 'A' / 't1_checks_v2.csv')
    chk = chk[chk.written.astype(int) > 0][['corpus', 'pool', 'backbone', 'arm', 'items', 'achieved_minus_design_median_deg',
                                              'share_within_10deg', 'achieved_minus_design_q05_deg', 'achieved_minus_design_q95_deg']]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(a2).to_csv(OUT / 'a2_bands.csv', index=False)
    chk.to_csv(OUT / 'a2_checks_copied.csv', index=False)
    pd.DataFrame(fits).to_csv(OUT / 'a3_fit.csv', index=False)
    pd.DataFrame(comps).to_csv(OUT / 'a3_recording_components.csv', index=False)
    pd.DataFrame(dev).to_csv(OUT / 'a3_deviation.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT / 'a23_item_checks.csv', index=False)
    for c in checks:
        print(c)
    print(pd.DataFrame(fits).to_string())


if __name__ == '__main__':
    main()
