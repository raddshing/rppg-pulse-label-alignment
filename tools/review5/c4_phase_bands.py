"""OPS2 7.22 C.4 (manifests only; post hoc, no tiers): band-matched f* phase error of the time-resampling arm (i) and of the
edit arms (ii)/(ii-lag), each against its aligned arm, on targets 100-120, 120-140 and 100-140 bpm.

  (i) vs (i-pc):          phi = wrap(2 pi (tau - d)(h* - h0) / 1800)                     (A10 formula)
  (ii), (ii-lag) vs (ii-pc): phi = wrap(2 pi (h*/60)(tau + T*/2 - d) / 30), T* = 1800 / h*  (A9 E7 / 7.15 formula; (ii) and
                           (ii-lag) have the same fundamental phase error)
PURE: tau = pool tau of the recording (audit/a1_common.tau_table), d = 2; items: first pool (i) (cache/pools_i/<b>_i_d_all_
manifest.csv) and the first (ii-pc) pool (cache/pools/<b>_polarity_explicit_all_manifest.csv; the items of (ii), (ii-lag)).
E1: the A9 item 1 plans cache/ubfc709/plan/<b>_items.csv (one plan for families (i) and (ii)), tau_rec, d = 1.
B1: cache/b1_719/pools/<b>_i-pc_all_manifest.csv (U-low), tau_rec, d = 1.
Lists: PhysNet; RhythmFormer/FactorizePhys (items equal on both backbones; checked).
Per cell: items, mean |phi|, median |phi|, resultant length R and circular mean of the signed phi.
Writes outputs/722/C/c4_phase_bands.csv (refuses to overwrite).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'audit'))
OUT = W / 'outputs' / '722' / 'C' / 'c4_phase_bands.csv'
BANDS = [('100-120', 100, 120), ('120-140', 120, 140), ('100-140', 100, 140)]
LISTS = {'PhysNet': ['PhysNet'], 'RhythmFormer/FactorizePhys': ['RhythmFormer', 'FPm']}


def ph_i(h, h0, tau, d):
    return np.angle(np.exp(1j * 2 * np.pi * (tau - d) * (h - h0) / 1800.0))


def ph_ii(h, tau, d):
    return np.angle(np.exp(1j * 2 * np.pi * (h / 60) * (tau + (1800.0 / h) / 2 - d) / 30))


def load(p):
    d = pd.read_csv(p)
    if 'generation_excluded' in d:
        d = d[~d.generation_excluded.astype(str).eq('True')]
    return d


def cells(label, h, ph):
    out = []
    for name, lo, hi in BANDS:
        m = (h >= lo) & (h < hi)
        z = np.exp(1j * ph[m]).mean()
        out.append(dict(label, targets=name, items=int(m.sum()), mean_abs_phase_deg=float(np.degrees(np.abs(ph[m])).mean()),
                        median_abs_phase_deg=float(np.median(np.degrees(np.abs(ph[m])))), resultant_length=float(abs(z)),
                        circular_mean_deg=float(np.degrees(np.angle(z)))))
    return out


def main():
    if OUT.exists():
        sys.exit('exists')
    import a1_common as AC
    taus = {k: float(v['tau_rec']) for k, v in AC.tau_table().items()}
    rows, checks = [], []
    for lname, bbs in LISTS.items():
        sets = {}
        for b in bbs:
            fi = load(W / 'cache' / 'pools_i' / f'{b}_i_d_all_manifest.csv')
            fii = load(W / 'cache' / 'pools' / f'{b}_polarity_explicit_all_manifest.csv')
            e1 = load(W / 'cache' / 'ubfc709' / 'plan' / f'{b}_items.csv')
            b1 = load(W / 'cache' / 'b1_719' / 'pools' / f'{b}_i-pc_all_manifest.csv')
            sets[b] = (fi, fii, e1, b1)
        if len(bbs) == 2:
            for k, (x, y) in enumerate(zip(sets[bbs[0]], sets[bbs[1]])):
                cols = ['chunk_id', 'augmentation_index', 'target_HR']
                same = x[cols].astype(str).sort_values(cols).values.tolist() == y[cols].astype(str).sort_values(cols).values.tolist()
                checks.append(same)
        fi, fii, e1, b1 = sets[bbs[0]]
        assert (fi.tau_rec.astype(float).to_numpy() == fi.recording_id.map(taus).to_numpy()).all()
        h = fi.target_HR.to_numpy(float)
        rows += cells(dict(corpus='PURE', pool='first pool', list=lname, arm='(i) vs (i-pc)', d=2), h,
                      ph_i(h, fi.reference_HR.to_numpy(float), fi.tau_rec.to_numpy(float), 2))
        h = fii.target_HR.to_numpy(float)
        rows += cells(dict(corpus='PURE', pool='first (ii-pc) pool', list=lname, arm='(ii), (ii-lag) vs (ii-pc)', d=2), h,
                      ph_ii(h, fii.recording_id.map(taus).to_numpy(float), 2))
        h = e1.target_HR.to_numpy(float)
        rows += cells(dict(corpus='UBFC-rPPG', pool='E1 (A9 item 1)', list=lname, arm='(i) vs (i-pc)', d=1), h,
                      ph_i(h, e1.reference_HR.to_numpy(float), e1.tau_rec.to_numpy(float), 1))
        rows += cells(dict(corpus='UBFC-rPPG', pool='E1 (A9 item 1)', list=lname, arm='(ii), (ii-lag) vs (ii-pc)', d=1), h,
                      ph_ii(h, e1.tau_rec.to_numpy(float), 1))
        h = b1.target_HR.to_numpy(float)
        rows += cells(dict(corpus='UBFC-rPPG', pool='B1 (U-low)', list=lname, arm='(i) vs (i-pc)', d=1), h,
                      ph_i(h, b1.reference_HR.to_numpy(float), b1.tau_rec.to_numpy(float), 1))
    assert all(checks), checks
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
