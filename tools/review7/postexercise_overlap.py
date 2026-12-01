"""OPS2 7.25c 2: overlap of the high-HR windows with post-exercise recordings (stored window lists and dataset metadata only;
no inference). Definitions in docs/REVIEW7_COUNTS.txt (written before the counts).

Windows: the confirmatory windows of each test set, from tools/a11/t1_eval.py frames (imported unchanged; the step-(b)
readouts of the test run restricted to the confirmatory support and each key's valid windows, VIPL-HR primary set): wide band
(HAR) windows valid for every one of the 45 confirmatory keys ((0), (i), (ii), (i-pc), (ii-pc) of the three backbones, seeds
20261131-33). Checked against Table I: 1684 (282 high; 17 subjects), 1474 (616; 75), 2657 (213; 57).
Conditions: MMPD-B the 'motion' variable of each recording's .mat file (scipy loadmat variable_names=['motion'], read as
is; post-exercise = 'Stationary (after exercise)'); MCD-rPPG the session state of the stage-(a) window list ('after');
VIPL-HR the scene folder of the recording ('v7'). Anything else that is not one of the known values: undetermined.
Check: VIPL-HR scene v7 holds 183 of the 213 high-HR windows (results/a9/item8/8b_scene_contrasts.csv).
Writes outputs/725c/postexercise_overlap.csv, metadata_values.csv (values per test set and their windows; no IDs) and
checks.csv (refuses to overwrite). Usage (main environment): postexercise_overlap.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'a11'))
import t1_eval as T  # noqa: E402

W = Path(__file__).resolve().parents[2]
OUT = W / 'outputs' / '725c'
MMPD = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['mmpd_raw'])  # read only; the 'motion' variable only; 7.25c: machine path, see config/paths.example.json
CONF_ARMS = ('(0)', '(i)', '(ii)', '(i-pc)', '(ii-pc)')
BACKBONES = ('PhysNet', 'RhythmFormer', 'FactorizePhys (matched)')
SEEDS = (20261131, 20261132, 20261133)
EXPECTED = {'MMPD-B': (1684, 282, 17), 'MCD-rPPG test': (1474, 616, 75), 'VIPL-HR': (2657, 213, 57)}
POST = {'MMPD-B': ('motion', {'Stationary (after exercise)'}),
        'MCD-rPPG test': ('state', {'after'}), 'VIPL-HR': ('scene', {'v7'})}
KNOWN_OTHER = {'MMPD-B': {'Stationary', 'Rotation', 'Talking', 'Walking', 'Watching Videos'},
               'MCD-rPPG test': {'before'}, 'VIPL-HR': None}  # VIPL-HR: any other scene folder v1..v9 (with variants)


def confirmatory_windows(f):
    f = f[f.layer.eq('HAR') & f.backbone.isin(BACKBONES) & f.strategy.isin(CONF_ARMS) & f.seed.isin(SEEDS)]
    keys = f.key.nunique()
    assert keys == 45, keys
    v = f.groupby('window_id').key.nunique()
    ok = set(v[v == keys].index)
    w = f[f.window_id.isin(ok)].drop_duplicates('window_id')[['window_id', 'recording_id', 'subject_id', 'reference_HR']]
    return w.reset_index(drop=True)


def mmpd_motion(rid):
    p = MMPD / (rid + '.mat')
    try:
        m = loadmat(str(p), variable_names=['motion'])['motion']
        return str(np.asarray(m).ravel()[0]).strip()
    except Exception as e:  # noqa: BLE001
        return f'UNREADABLE: {type(e).__name__}'


def vipl_scene(rid):
    m = re.search(r'(?:^|[/_|])(v\d+(?:-\d+)?)(?:[/_|]|$)', rid)
    return m.group(1) if m else 'NO SCENE IN PATH'


def main():
    for n in ('postexercise_overlap.csv', 'metadata_values.csv', 'checks.csv'):
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    T.A.setup()
    fr = T.frames('T1_PhysNet')
    mcd_state = None
    rows, vals, checks = [], [], []
    for ds_key, f in fr.items():
        ds = T.NAMES[ds_key]
        w = confirmatory_windows(f)
        high = w.reference_HR >= 100
        exp = EXPECTED[ds]
        got = (len(w), int(high.sum()), w[high].subject_id.nunique())
        checks.append(dict(dataset=ds, check='windows, high-HR windows and high-HR subjects equal Table I', expected=str(exp),
                           value=str(got), passed=got == exp))
        recs = sorted(w.recording_id.unique())
        field, post = POST[ds]
        if ds == 'MMPD-B':
            cond = {r: mmpd_motion(r) for r in recs}
        elif ds == 'MCD-rPPG test':
            if mcd_state is None:
                root = T.A.PARTS['test']['root'] / 'stage1' / 'MCD'
                ref = pd.read_csv(root / 'references.csv', usecols=['recording_id', 'state'], dtype=str).drop_duplicates()
                assert ref.recording_id.is_unique
                mcd_state = dict(zip(ref.recording_id, ref.state))
            cond = {r: str(mcd_state.get(r, 'NOT IN THE WINDOW LIST')) for r in recs}
        else:
            cond = {r: vipl_scene(r) for r in recs}
        other = KNOWN_OTHER[ds]

        def klass(v):
            if v in post:
                return 'post-exercise'
            if other is None:
                return 'other' if re.fullmatch(r'v\d+(?:-\d+)?', v) else 'undetermined'
            return 'other' if v in other else 'undetermined'
        w = w.assign(value=w.recording_id.map(cond))
        w = w.assign(cls=w.value.map(klass))
        for v, g in w.groupby('value'):
            vals.append(dict(dataset=ds, metadata_field=field, value=v, condition=klass(v), recordings=g.recording_id.nunique(),
                             windows=len(g), windows_high=int((g.reference_HR >= 100).sum())))
        for band, m in (('high (>= 100 bpm)', high), ('low (< 100 bpm)', ~high), ('all', np.ones(len(w), bool))):
            g = w[np.asarray(m)]
            p, o, u = g[g.cls.eq('post-exercise')], g[g.cls.eq('other')], g[g.cls.eq('undetermined')]
            rows.append(dict(dataset=ds, band=band, windows=len(g), subjects=g.subject_id.nunique(),
                             recordings=g.recording_id.nunique(), metadata_field=field,
                             postexercise_value=', '.join(sorted(post)), windows_postexercise=len(p),
                             share_postexercise=len(p) / len(g) if len(g) else np.nan, subjects_postexercise=p.subject_id.nunique(),
                             recordings_postexercise=p.recording_id.nunique(), windows_other=len(o),
                             windows_undetermined=len(u), recordings_undetermined=u.recording_id.nunique()))
    out = pd.DataFrame(rows)
    v7 = out[(out.dataset == 'VIPL-HR') & (out.band == 'high (>= 100 bpm)')]
    import io
    import subprocess
    b = subprocess.run(['git', '-C', str(W / 'cache' / 'public_main'), 'show', 'public-main:results/a9/item8/8b_scene_contrasts.csv'],
                       capture_output=True, check=True, env={'GIT_OPTIONAL_LOCKS': '0', 'PATH': '/usr/bin:/bin'}).stdout
    sc = pd.read_csv(io.BytesIO(b))
    stored = int(sc[sc.scope.eq('scene v7')].windows_high.iloc[0])
    checks.append(dict(dataset='VIPL-HR', check='high-HR windows of scene v7: 183 of 213 (manuscript Section V-D)',
                       expected='183 of 213', value=f"{int(v7.windows_postexercise.iloc[0])} of {int(v7.windows.iloc[0])}",
                       passed=int(v7.windows_postexercise.iloc[0]) == 183 and int(v7.windows.iloc[0]) == 213))
    checks.append(dict(dataset='VIPL-HR', check='the same count in results/a9/item8/8b_scene_contrasts.csv (scene v7, windows_high)',
                       expected=str(stored), value=str(int(v7.windows_postexercise.iloc[0])),
                       passed=stored == int(v7.windows_postexercise.iloc[0])))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / 'postexercise_overlap.csv', index=False)
    pd.DataFrame(vals).to_csv(OUT / 'metadata_values.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT / 'checks.csv', index=False)
    pd.set_option('display.width', 250)
    print(out.to_string())
    print(pd.DataFrame(vals).to_string())
    print(pd.DataFrame(checks).to_string())


if __name__ == '__main__':
    main()
