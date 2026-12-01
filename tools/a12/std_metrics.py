"""OPS2 7.26b 1a: standard metrics of the Table I arms, from stored predictions and readouts only (no model, no new
inference). Arms: (0), (i-simple), (ii-pc) of PhysNet, FactorizePhys (matched) and RhythmFormer, and RhythmFormer (0B);
seeds 20261131-33; test sets MMPD-B (Q*), MCD-rPPG test half (draft rule), VIPL-HR (primary set), HAR band.

Window level (the Table I windows): the frames of the A9 E3 evaluation (tools/a9_eval/a9_e2e3.py, unchanged: test-run step
(b) readouts of the confirmatory/exploratory passes and the E3 pass, VIPL-HR stage (c2) readouts and the E2/E3 pass;
confirmatory support, the key's own valid windows), then the windows valid for every key of the arm (stage3_analyze.arm_rows,
a9_common.arm_windows). Per seed: MAE, RMSE, MAPE (100 |p - r| / r), Pearson r over all windows; RMSE over the high-HR
windows (reference >= 100 bpm; MCD-rPPG: agreement and >= 100, the population's 'high' set). Mean and sample SD over seeds.
Check: the per-seed mean of MAE_high, MAE_low, MAE_all equals the stored point (Table I) of each arm: arms.csv of the test
run and of VIPL-HR stage (c1); VIPL-HR (i-simple) 8g_arms.csv (A9 item 8g); (0B) E3_arms.csv.
Recording level (the paper's definition, eval5/benchmark.py: one HR per recording from the whole predicted waveform and the
whole contact signal, 0.75-2.5 Hz): MMPD-B and MCD-rPPG test half; the stored per-key recording rows of the test-run analysis
(benchmark_recordings.csv) for (0), (i-simple), (ii-pc), and benchmark.run on the E3 pass for (0B). Per seed over the
recordings with status ok: MAE, RMSE, MAPE, Pearson r. Check: MAE, RMSE and Pearson r of every stored key equal its
benchmark_per_key.csv row. VIPL-HR: stage (a) stores no contact signals (no labels/), so the registered recording-level code
has no input; not computed.
Writes outputs/726b/item1/std_*.csv (refuse to overwrite). Usage (main environment): std_metrics.py
"""
import io
import subprocess
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'tools' / 'a9_eval'))
import a9_e2e3 as E  # noqa: E402
from a9_e2e3 import A, AB, C, np, pd  # noqa: E402

OUT = W / 'outputs' / '726b' / 'item1'
SEEDS = [20261131, 20261132, 20261133]
BACK = ('PhysNet', 'FactorizePhys (matched)', 'RhythmFormer')
ARMS = ('(0)', '(i-simple)', '(ii-pc)')
TEST = W / 'cache' / 'test'
NAMES = {'MMPD': 'MMPD-B', 'MCD': 'MCD-rPPG test', 'VIPL': 'VIPL-HR'}
STORED = {'MMPD': 'results/test_run/MMPD-B/arms.csv', 'MCD': 'results/test_run/MCD-test/arms.csv',
          'VIPL': 'results/vipl/primary_c1/arms.csv'}


def pub(path):
    r = subprocess.run(['git', '-C', str(W / 'cache' / 'public_main'), 'show', f'public-main:{path}'], capture_output=True, check=True,
                       env={'GIT_OPTIONAL_LOCKS': '0', 'PATH': '/usr/bin:/bin'})
    return pd.read_csv(io.BytesIO(r.stdout))


def window_metrics(g):
    r, p = g.reference_HR.to_numpy(float), g.predicted_HR.to_numpy(float)
    hi = g.set.to_numpy() == 'high'
    lo = g.set.to_numpy() == 'low'
    e = p - r
    return dict(windows=len(g), windows_high=int(hi.sum()), MAE_all=float(np.abs(e).mean()), RMSE_all=float(np.sqrt((e ** 2).mean())),
                MAPE_all=float(100 * np.mean(np.abs(e) / r)), pearson_r_all=float(np.corrcoef(r, p)[0, 1]),
                RMSE_high=float(np.sqrt((e[hi] ** 2).mean())), MAE_high=float(np.abs(e[hi]).mean()), MAE_low=float(np.abs(e[lo]).mean()))


def rec_metrics(g):
    ok = g[g.status.eq('ok')]
    r, p = ok.reference_HR.to_numpy(float), ok.predicted_HR.to_numpy(float)
    e = p - r
    return dict(recordings=len(g), recordings_ok=len(ok), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                MAPE=float(100 * np.mean(np.abs(e) / r)), pearson_r=float(np.corrcoef(r, p)[0, 1]))


def summary(df, by, metrics):
    out = []
    for k, g in df.groupby(by, sort=False):
        row = dict(zip(by, k))
        row['seeds'] = g.seed.nunique()
        for m in metrics:
            row[f'{m}_mean'], row[f'{m}_sd'] = float(g[m].mean()), float(g[m].std(ddof=1))
        out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = ['std_window_per_seed.csv', 'std_window_summary.csv', 'std_window_reproduction.csv', 'std_recording_per_seed.csv',
             'std_recording_summary.csv', 'std_recording_reproduction.csv']
    for n in names:
        assert not (OUT / n).exists(), n
    A.setup()
    AB.CHECK = E.CACHE / 'test_check'
    AB.stage2_folders = E.test_folders
    frames = {ds: AB.load('test', ds)[0] for ds in ('MMPD', 'MCD')}
    old, _, _, _ = C.vipl_frame()
    new, _ = E.vipl_new_frame()
    frames['VIPL'] = C.SA.restrict(pd.concat([old, new], ignore_index=True).pipe(C.primary)).drop_duplicates(['key', 'window_id', 'layer'])
    per, rep = [], []
    e3 = pub('results/a9/e2e3/E3_arms.csv')
    g8 = pub('results/a9/item8/8g_arms.csv')  # VIPL-HR exploratory arms ((i-simple)) of Table I
    for ds, f in frames.items():
        st = pub(STORED[ds])
        for bb in BACK:
            for arm in ARMS + (('(0B)',) if bb == 'RhythmFormer' else ()):
                g = AB.sel(f, bb, arm, SEEDS)
                if g is None:
                    print('missing', ds, bb, arm, flush=True)
                    continue
                g, nw = C.arm_windows(g, SEEDS)
                rows = []
                for sd in SEEDS:
                    m = window_metrics(g[g.seed.eq(sd)])
                    rows.append(dict(test_set=NAMES[ds], backbone=bb, arm=arm, seed=sd, **m))
                per += rows
                for met in ('MAE_high', 'MAE_low', 'MAE_all'):
                    mine = float(np.mean([r[met] for r in rows]))
                    if arm == '(0B)':
                        s = e3[e3.kind.eq('arm') & e3.arm.eq('(0B)') & e3.dataset.eq(NAMES[ds]) & e3.metric.eq(met)]
                        ref = float(s.point.iloc[0]) if len(s) == 1 else np.nan
                    else:
                        s = st[st.backbone.eq(bb) & st.strategy.eq(arm) & st.metric.eq(met) & st.layer.eq('HAR')]
                        if 'analysis' in s:
                            s = s[s.analysis.eq('primary')]
                        if 'population' in s and ds != 'VIPL':
                            s = s[s.population.eq('Qstar' if ds == 'MMPD' else 'draft_rule')]
                        if 'population' in s and ds == 'VIPL':
                            s = s[s.population.eq('primary')]
                        ref = float(s.point.iloc[0]) if len(s) == 1 else np.nan
                        if ds == 'VIPL' and not len(s):
                            s = g8[g8.dataset.eq('VIPL-HR') & g8.population.eq('primary') & g8.backbone.eq(bb) & g8.strategy.eq(arm) & g8.metric.eq(met)]
                            ref = float(s.point.iloc[0]) if len(s) == 1 else np.nan
                    rep.append(dict(test_set=NAMES[ds], backbone=bb, arm=arm, metric=met, recomputed=mine, stored=ref,
                                    windows=nw, equal=bool(abs(mine - ref) < 1e-9)))
    per = pd.DataFrame(per)
    per.to_csv(OUT / 'std_window_per_seed.csv', index=False)
    wm = ['MAE_all', 'RMSE_all', 'MAPE_all', 'pearson_r_all', 'RMSE_high', 'MAE_high', 'MAE_low']
    summary(per, ['test_set', 'backbone', 'arm', 'windows', 'windows_high'], wm).to_csv(OUT / 'std_window_summary.csv', index=False)
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / 'std_window_reproduction.csv', index=False)
    print('window reproduction', int(rep.equal.sum()), 'of', len(rep), flush=True)
    print(rep[~rep.equal].to_string(), flush=True)
    # recording level
    import benchmark  # eval5/benchmark.py (A.setup puts eval5 and the vendor tree on the path)
    rper, rrep = [], []
    for ds, tag in (('MMPD', 'automatic'), ('MCD', 'halves')):
        base = TEST / 'analysis' / ds / tag
        rec = pd.read_csv(base / 'benchmark_recordings.csv')
        pk = pd.read_csv(base / 'benchmark_per_key.csv')
        rec['backbone'] = rec.backbone.replace({'FactorizePhys-matched': 'FactorizePhys (matched)'})
        keys = pd.read_csv(E.E3[ds] / ds / 'checkpoints.csv')
        keys = keys[['key', 'backbone', 'arm', 'seed', 'variant', 'set', 'view']].rename(columns={'set': 'key_set'})
        bad = set(pd.read_csv(E.CACHE / 'test_check' / 'test' / 'check' / ds / 'defects.csv').key.dropna())
        b3, _, _ = benchmark.run(ds, TEST / 'stage1' / ds, [E.E3[ds]], keys, bad, C.SA.NAME)
        allrec = pd.concat([rec, b3], ignore_index=True)
        for bb in BACK:
            for arm in ARMS + (('(0B)',) if bb == 'RhythmFormer' else ()):
                for sd in SEEDS:
                    g = allrec[allrec.backbone.eq(bb) & allrec.arm.eq(arm) & allrec.seed.eq(sd)]
                    if g.key.nunique() != 1:
                        print('recording rows', ds, bb, arm, sd, g.key.nunique(), flush=True)
                        continue
                    m = rec_metrics(g)
                    rper.append(dict(test_set=NAMES[ds], backbone=bb, arm=arm, seed=sd, key=g.key.iloc[0], **m))
                    q = pk[pk.key.eq(g.key.iloc[0])]
                    if len(q) == 1:
                        for a_, b_ in (('MAE', 'MAE'), ('RMSE', 'RMSE'), ('pearson_r', 'pearson_r')):
                            rrep.append(dict(test_set=NAMES[ds], key=g.key.iloc[0], metric=a_, recomputed=m[a_], stored=float(q[b_].iloc[0]),
                                             equal=bool(abs(m[a_] - float(q[b_].iloc[0])) < 1e-9)))
    rper = pd.DataFrame(rper)
    rper.drop(columns=['key']).to_csv(OUT / 'std_recording_per_seed.csv', index=False)
    summary(rper, ['test_set', 'backbone', 'arm'], ['recordings_ok', 'MAE', 'RMSE', 'MAPE', 'pearson_r']).to_csv(OUT / 'std_recording_summary.csv', index=False)
    rrep = pd.DataFrame(rrep)
    rrep.to_csv(OUT / 'std_recording_reproduction.csv', index=False)
    print('recording reproduction', int(rrep.equal.sum()), 'of', len(rrep), flush=True)


if __name__ == '__main__':
    main()
