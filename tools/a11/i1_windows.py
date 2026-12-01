"""OPS2 7.22b B (I-1): UBFC-rPPG evaluation windows (contact PPG and frame times only; no pixels, no model).

Recordings: the 42 of UBFC-rPPG DATASET_2 (all used in calculations; no recording is shown individually). Contact PPG: ground_truth.txt line 1 (one value per frame); frame times: line 3 (s).
Main (real-time bpm), the VIPL-HR stage (a) rule of eval5/vipl.py applied to UBFC: frame times relative to the first frame
must be strictly increasing (eval5/vipl.frame_times); grid = src.st11x.pathways.uniform_frame_grid(t) (30 Hz); the
reference on the grid = np.interp(grid, t, PPG) (PPG sampled at the frame times); windows of 10 s starting at 0, 10, 20, ...
s (complete_windows: 300 grid samples), consecutive from the first; gap200: a window that contains an interval > 200 ms
between consecutive frames is excluded (A7 item 4); readout and checks of eval5/vipl.windows_for: common_hr (HAR, L0),
the three model-independent estimators (FFT, ACF, IBI; classify), the defect map of src/st3/c4.py, verified = no defect and
agreement (mmpd_b_membership Qstar_HAR). High-HR window: verified and h_FFT_HAR >= 100 bpm.
Variants of the main rule (the frame-time question of the report):
  strict   recordings whose frame times are not strictly increasing are excluded (the VIPL rule as written);
  dedup    within a run of equal frame times only the first frame is kept (its PPG value too).
Sensitivity (30 fps frame units, rule 4 and rPPG-Toolbox convention): frame k at k / 30 s, reference = the PPG itself,
the same windows and checks; gap200 not applied (no time axis).
Writes outputs/722/B/{i1_windows_summary.csv, i1_reference_hr.csv, i1_recordings.csv} and server-only
cache/a11/i1/windows_<variant>.csv (refuses to overwrite).
"""
import ast
import csv
import os
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
VENDOR = str(W / 'vendor' / 'st8_6ebbc9cd')
sys.path.insert(0, str(W / 'eval5'))
RAW = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['ubfc2_raw'])  # 7.23f: machine path, see config/paths.example.json
OUT = W / 'outputs' / '722' / 'B'
SRV = W / 'cache' / 'a11' / 'i1'


def write(p, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load(rid):
    lines = (RAW / rid / 'ground_truth.txt').read_text().splitlines()
    ppg = np.asarray([float(x) for x in lines[0].split()])
    ts = np.asarray([float(x) for x in lines[2].split()])
    assert len(ppg) == len(ts)
    return ppg, ts - ts[0]


def windows(rid, t, c30, helpers, defect_map, gap):
    from src.st11x.pathways import uniform_frame_grid, complete_windows, mmpd_b_membership, BANDS
    import pandas as pd
    from scipy.signal import detrend, periodogram
    grid = uniform_frame_grid(t)
    n = int(len(grid) // 300) + 1
    bounds = complete_windows(grid, [10.0 * j for j in range(n)])
    js = [j for j in range(n) if bounds[j]['available'] and bounds[j]['grid_start'] == 300 * j and 300 * (j + 1) <= len(c30)]
    js = [j for j in js if js[:js.index(j) + 1] == list(range(js.index(j) + 1))]
    big = np.where(np.diff(t) > 0.2)[0]
    flags = {j: bool(any(t[i] < 10 * j + 299 / 30 and t[i + 1] > 10 * j for i in big)) for j in js} if gap else {j: False for j in js}
    fr = []
    for j in js:
        w = c30[300 * j:300 * j + 300]
        h = helpers['common_hr'](w, 'HAR')
        y = detrend(w.astype(np.float64), type='linear')
        f, p = periodogram(y, fs=30, window='hann', nfft=len(y), detrend=False, scaling='density')
        den = p[(f >= .6) & (f <= 15)].sum()
        ratio = float(p[(f > 3.5 * h / 60) & (f <= 15)].sum() / den) if den > 0 and np.isfinite(h) else np.nan
        fr.append(dict(window_id=f'UBFC|{rid}|{j}', recording_id=rid, window_index=j, start_seconds=10 * j, T1=-1, T1b=-1,
                       T1b_high_freq=int(ratio >= .10676) if np.isfinite(ratio) else -1, Q3_power_above_3p5_f0_ratio=ratio))
    if not fr:
        return []
    defects, _ = defect_map(pd.DataFrame(fr), {rid: c30})
    rows = []
    for j in js:
        w = c30[300 * j:300 * j + 300]
        h = {layer: helpers['common_hr'](w, layer) for layer in BANDS}
        diag = helpers['reference_estimators'](w, h['HAR'])
        cls = helpers['classify'](h['HAR'], diag['h_ACF'], diag['h_IBI'])
        dd = defects.loc[f'UBFC|{rid}|{j}'].to_dict()
        mem = mmpd_b_membership(dd['defect_any'], cls, h['HAR'], h['L0'])
        rows.append(dict(window_id=f'UBFC|{rid}|{j}', recording_id=rid, window_index=j, start_seconds=10 * j,
                         gap200=flags[j], h_FFT_HAR=h['HAR'], h_FFT_L0=h['L0'], reference_class=cls,
                         defect_any=dd['defect_any'], verified=bool(mem['Qstar_HAR']) and not flags[j]))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SRV.mkdir(parents=True, exist_ok=True)
    names = ['i1_windows_summary.csv', 'i1_reference_hr.csv', 'i1_recordings.csv']
    for n in names:
        if (OUT / n).exists():
            sys.exit(f'{n} exists')
    import vipl
    vipl.init_worker(VENDOR)
    from src.st11x.future import frozen_reference_functions
    import pandas as pd
    from src.st11x.pathways import uniform_frame_grid
    helpers = frozen_reference_functions()
    src = Path(VENDOR) / 'src/st3/c4.py'
    fn = next(n for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'defect_map')
    ctx = dict(np=np, pd=pd, write_rows=lambda *a, **k: None, update=lambda *a, **k: None)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), 'exec'), ctx)
    rids = sorted(os.listdir(RAW), key=lambda x: int(x[7:]))
    assert len(rids) == 42
    rec_rows, out = [], {}
    for v in ('strict', 'dedup', 'frame_units'):
        out[v] = []
    for rid in rids:
        ppg, t = load(rid)
        d = np.diff(t)
        rec = dict(recording=rid, frames=len(t), zero_or_negative_intervals=int((d <= 0).sum()),
                   intervals_over_200ms=int((d > 0.2).sum()), fps_timestamps=(len(t) - 1) / t[-1])
        if (d > 0).all():
            out['strict'] += windows(rid, t, np.interp(uniform_frame_grid(t), t, ppg), helpers, ctx['defect_map'], True)
        keep = np.concatenate([[True], d > 0])
        assert (np.diff(t[keep]) > 0).all()
        out['dedup'] += windows(rid, t[keep], np.interp(uniform_frame_grid(t[keep]), t[keep], ppg[keep]), helpers,
                                ctx['defect_map'], True)
        rec['frames_dropped_dedup'] = int((~keep).sum())
        out['frame_units'] += windows(rid, np.arange(len(t)) / 30.0, ppg, helpers, ctx['defect_map'], False)
        rec_rows.append(rec)
    summ, refs = [], []
    for v, rows in out.items():
        write(SRV / f'windows_{v}.csv', rows)
        ver = [r for r in rows if r['verified']]
        hi = [r for r in ver if r['h_FFT_HAR'] >= 100]
        summ.append(dict(variant=v, recordings_with_windows=len({r['recording_id'] for r in rows}),
                         windows=len(rows), gap200_windows=sum(r['gap200'] for r in rows),
                         agreement=sum(r['reference_class'] == 'agreement' for r in rows),
                         defect=sum(bool(r['defect_any']) for r in rows), verified_windows=len(ver),
                         verified_recordings=len({r['recording_id'] for r in ver}),
                         high_HR_windows=len(hi), high_HR_subjects=len({r['recording_id'] for r in hi}),
                         low_HR_windows=len(ver) - len(hi), windows_ge_120=sum(r['h_FFT_HAR'] >= 120 for r in ver)))
        h = np.array([r['h_FFT_HAR'] for r in ver])
        refs.append(dict(variant=v, windows=len(h), minimum=float(h.min()), q10=float(np.quantile(h, .1)),
                         q25=float(np.quantile(h, .25)), median=float(np.median(h)), q75=float(np.quantile(h, .75)),
                         q90=float(np.quantile(h, .9)), maximum=float(h.max()),
                         **{f'n_{lo}_{lo + 10}': int(((h >= lo) & (h < lo + 10)).sum()) for lo in range(40, 180, 10)}))
    write(OUT / 'i1_windows_summary.csv', summ)
    write(OUT / 'i1_reference_hr.csv', refs)
    agg = [dict(quantity='recordings', value=len(rec_rows)),
           dict(quantity='recordings with a zero frame interval (equal frame times)',
                value=sum(r['zero_or_negative_intervals'] > 0 for r in rec_rows)),
           dict(quantity='zero frame intervals in all recordings', value=sum(r['zero_or_negative_intervals'] for r in rec_rows)),
           dict(quantity='recordings with an interval > 200 ms', value=sum(r['intervals_over_200ms'] > 0 for r in rec_rows)),
           dict(quantity='recordings below 25 fps (frame times)', value=sum(r['fps_timestamps'] < 25 for r in rec_rows)),
           dict(quantity='frame rate from frame times, median / minimum (fps)',
                value=f"{np.median([r['fps_timestamps'] for r in rec_rows]):.2f} / {min(r['fps_timestamps'] for r in rec_rows):.2f}")]
    write(OUT / 'i1_recordings.csv', agg)
    for s in summ:
        print(s)
    for r in refs:
        print({k: r[k] for k in ('variant', 'windows', 'minimum', 'median', 'maximum')})


if __name__ == '__main__':
    main()
