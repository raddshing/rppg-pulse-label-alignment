"""OPS2 7.26b 1b: absolute MAE of every PURE training arm named in the manuscript (seeds 20261131-33, first pool), from stored
readouts only. Arms: (0), (i), (i-pc), (i-simple), (ii), (ii-pc), (ii-lag) of the three backbones; RhythmFormer (0B);
(sham-pc) (PhysNet, FactorizePhys); (roi-pc) (PhysNet); (os) (E4, three backbones); (ii-alpha) (E7, FactorizePhys,
alpha 0.25/0.5/0.75); (i-M) on the first PURE pool (A11 T-1, three backbones). Label and loss settings (PhysNet-Std, MCC)
are settings of these arms, not arms, and are not listed.
Frames (unchanged evaluation code): the A9 E3 frames (tools/a9_eval/a9_e2e3.py; test-run and VIPL-HR readouts), the E467
frames (tools/a9_eval/a9_groups.frames) and the T-1 frames (tools/a11/t1_eval.frames); test sets MMPD-B (Q*), MCD-rPPG test
half (draft rule), VIPL-HR (primary set), HAR band; windows as Table I: the confirmatory support, the key's own valid windows,
then the windows valid for every key of the arm (a9_common.arm_windows). Per seed: MAE of the high-HR, low-HR and all
windows; mean and sample SD over the three seeds.
Check: the seed mean equals the stored arm point where the arm has a stored row (test-run arms.csv, VIPL-HR stage (c1)
arms.csv, A9 8g_arms.csv, E3_arms.csv, outputs/a9_eval/E467/run/arms.csv, results/a11/t1/t1_arms.csv).
Writes outputs/726b/item1/all_arms_{per_seed,summary,reproduction}.csv (refuse to overwrite). Usage (main environment):
all_arms.py
"""
import glob
import io
import subprocess
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'tools' / 'a9_eval'))
sys.path.insert(0, str(W / 'tools' / 'a11'))
import a9_e2e3 as E  # noqa: E402
import a9_groups as G  # noqa: E402
import t1_eval as T1  # noqa: E402  (imported before AB is changed: it keeps AB's default stage-2 folders)
from a9_e2e3 import A, AB, C, np, pd  # noqa: E402

OUT = W / 'outputs' / '726b' / 'item1'
SEEDS = [20261131, 20261132, 20261133]
NAMES = {'MMPD': 'MMPD-B', 'MCD': 'MCD-rPPG test', 'VIPL': 'VIPL-HR'}
BASE = ('(0)', '(i)', '(i-pc)', '(i-simple)', '(ii)', '(ii-pc)', '(ii-lag)')


def pub(path):
    r = subprocess.run(['git', '-C', str(W / 'cache' / 'public_main'), 'show', f'public-main:{path}'], capture_output=True, check=True,
                       env={'GIT_OPTIONAL_LOCKS': '0', 'PATH': '/usr/bin:/bin'})
    return pd.read_csv(io.BytesIO(r.stdout))


def stored_points():
    """(test set, backbone, arm, metric) -> stored point, from every stored arm table that has the arm."""
    out = {}
    def add(df, ds_col, bb_col, arm_col, filt=None):
        if filt is not None:
            df = df[filt(df)]
        for r in df.itertuples(index=False):
            d = r._asdict()
            ds = {'MMPD': 'MMPD-B', 'MCD': 'MCD-rPPG test'}.get(d[ds_col], d[ds_col])
            out.setdefault((ds, d[bb_col], d[arm_col], d['metric']), float(d['point']))
    for p, pop in (('results/test_run/MMPD-B/arms.csv', 'Qstar'), ('results/test_run/MCD-test/arms.csv', 'draft_rule')):
        add(pub(p), 'dataset', 'backbone', 'strategy', lambda d, pop=pop: d.analysis.eq('primary') & d.layer.eq('HAR') & d.population.eq(pop))
    add(pub('results/vipl/primary_c1/arms.csv'), 'dataset', 'backbone', 'strategy', lambda d: d.analysis.eq('primary') & d.layer.eq('HAR') & d.population.eq('primary'))
    add(pub('results/a9/item8/8g_arms.csv'), 'dataset', 'backbone', 'strategy', lambda d: d.population.eq('primary'))
    add(pub('results/a9/e2e3/E3_arms.csv'), 'dataset', 'backbone', 'arm', lambda d: d.kind.eq('arm'))
    for p in glob.glob(str(W / 'outputs' / 'a9_eval' / 'E467' / 'run' / '*arms*.csv')):
        d = pd.read_csv(p)
        if {'dataset', 'backbone', 'arm', 'metric', 'point'} <= set(d.columns):
            add(d, 'dataset', 'backbone', 'arm')
    t1 = pub('results/a11/t1/t1_arms.csv')
    if 'corpus' in t1:
        t1 = t1[t1.corpus.eq('PURE')]
    if 'seeds' in t1:
        t1 = t1[t1.seeds.astype(str).eq('3')]
    add(t1, 'dataset', 'backbone', 'arm')
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n in ('all_arms_per_seed.csv', 'all_arms_summary.csv', 'all_arms_reproduction.csv'):
        assert not (OUT / n).exists(), n
    A.setup()
    sources = []
    AB.CHECK = E.CACHE / 'test_check'
    AB.stage2_folders = E.test_folders
    f0 = {ds: AB.load('test', ds)[0] for ds in ('MMPD', 'MCD')}
    old, _, _, _ = C.vipl_frame()
    new, _ = E.vipl_new_frame()
    f0['VIPL'] = C.SA.restrict(pd.concat([old, new], ignore_index=True).pipe(C.primary)).drop_duplicates(['key', 'window_id', 'layer'])
    plan = []
    for bb in ('PhysNet', 'FactorizePhys (matched)', 'RhythmFormer'):
        arms = list(BASE) + (['(0B)'] if bb == 'RhythmFormer' else []) + (['(sham-pc)'] if bb != 'RhythmFormer' else []) + \
            (['(roi-pc)'] if bb == 'PhysNet' else [])
        plan += [('test run / A9 E3', f0, bb, a) for a in arms]
    f467, _ = G.frames('E467')
    os_arms = sorted({a for f in f467.values() for a in f.strategy.unique() if 'os' in a})
    al_arms = sorted({a for f in f467.values() for a in f.strategy.unique() if a.startswith('(ii-a')})
    print('E467 arms', os_arms, al_arms, flush=True)
    for bb in ('PhysNet', 'FactorizePhys (matched)', 'RhythmFormer'):
        plan += [('A9 E4', f467, bb, a) for a in os_arms]
    plan += [('A9 E7', f467, 'FactorizePhys (matched)', a) for a in al_arms]
    per = []
    for src, fr, bb, arm in plan:
        for ds, f in fr.items():
            g = AB.sel(f, bb, arm, SEEDS)
            if g is None:
                continue
            g, nw = C.arm_windows(g, SEEDS)
            for sd in SEEDS:
                x = g[g.seed.eq(sd)]
                e = (x.predicted_HR - x.reference_HR).abs()
                per.append(dict(source=src, test_set=NAMES[ds], backbone=bb, arm=arm, seed=sd, windows=nw,
                                windows_high=int(x.set.eq('high').sum()), MAE_high=float(e[x.set.eq('high')].mean()),
                                MAE_low=float(e[x.set.eq('low')].mean()), MAE_all=float(e.mean())))
    for g_, bb in (('T1_PhysNet', 'PhysNet'), ('T1_FPm', 'FactorizePhys (matched)'), ('T1_RhythmFormer', 'RhythmFormer')):
        fr = T1.frames(g_)
        for ds, f in fr.items():
            g = AB.sel(f, bb, '(i-M)', SEEDS)
            if g is None:
                print('no (i-M)', g_, ds, sorted(f[f.backbone.eq(bb)].strategy.unique()), flush=True)
                continue
            g, nw = C.arm_windows(g, SEEDS)
            for sd in SEEDS:
                x = g[g.seed.eq(sd)]
                e = (x.predicted_HR - x.reference_HR).abs()
                per.append(dict(source='A11 T-1 (first pool)', test_set=NAMES[ds], backbone=bb, arm='(i-M)', seed=sd, windows=nw,
                                windows_high=int(x.set.eq('high').sum()), MAE_high=float(e[x.set.eq('high')].mean()),
                                MAE_low=float(e[x.set.eq('low')].mean()), MAE_all=float(e.mean())))
    per = pd.DataFrame(per)
    per.to_csv(OUT / 'all_arms_per_seed.csv', index=False)
    rows, rep = [], []
    st = stored_points()
    for (src, ts, bb, arm, nw), g in per.groupby(['source', 'test_set', 'backbone', 'arm', 'windows'], sort=False):
        row = dict(source=src, test_set=ts, backbone=bb, arm=arm, windows=nw, windows_high=int(g.windows_high.iloc[0]), seeds=len(g))
        for m in ('MAE_high', 'MAE_low', 'MAE_all'):
            row[f'{m}_mean'], row[f'{m}_sd'] = float(g[m].mean()), float(g[m].std(ddof=1))
            ref = st.get((ts, bb, arm, m))
            if ref is not None:
                rep.append(dict(test_set=ts, backbone=bb, arm=arm, metric=m, recomputed=row[f'{m}_mean'], stored=ref,
                                equal=bool(abs(row[f'{m}_mean'] - ref) < 1e-9)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'all_arms_summary.csv', index=False)
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / 'all_arms_reproduction.csv', index=False)
    print('arms x sets', len(rows), 'reproduction', int(rep.equal.sum()), 'of', len(rep), flush=True)
    print(rep[~rep.equal].to_string(), flush=True)
    covered = {(r['test_set'], r['backbone'], r['arm']) for r in rep.to_dict('records')}
    print('rows without a stored point:', [(r['test_set'], r['backbone'], r['arm']) for r in rows if (r['test_set'], r['backbone'], r['arm']) not in covered], flush=True)


if __name__ == '__main__':
    main()
