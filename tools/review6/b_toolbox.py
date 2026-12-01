"""OPS2 7.24 B (sixth internal review; stored outputs only, no inference): the rPPG-Toolbox reference value of I-1.

B1  For each path, the module that defines calculate_metric_per_video as that path imports it, its file and SHA-256, and,
    by wrapping the module's butter and _calculate_fft_hr during one real call (first recording), the filter order,
    cut-offs, filter type and FFT search range actually used.
      ours     tools/a11/i1_toolbox.py mae (main environment): sys.path gets the vendored code and the main project's
               third_party/rPPG-Toolbox (read only); from evaluation.post_process import calculate_metric_per_video.
      toolbox  the toolbox's own run (cache/a11/toolbox_run/run.sh: main.py of the fetched repository b7500b8 in the repro
               environment): the repository folder first on sys.path; evaluation.metrics (from evaluation.post_process
               import *), called as calculate_metrics calls it (diff_flag True for DiffNormalized, fs 30, hr_method FFT).
B2  Published PURE-trained PhysNet weights, 42 UBFC-rPPG recordings, recording-level MAE of each path from its stored outputs
    with the band-pass and the FFT search range set together to (a) 0.6-3.3 Hz and (b) 0.75-2.5 Hz:
      ours     stored rule-4 waveforms (cache/a11/i1_toolbox/waveforms/distributed/rule4/<recording>.npz) and the
               DiffNormalized contact label of ground_truth.txt (line 1, cut to the waveform length), as i1_toolbox.mae;
      toolbox  stored test outputs (saved_test_outputs/*.pickle: chunk predictions and labels), each recording's chunks
               concatenated by evaluation.metrics._reform_data_from_dict (sorted chunk index), as calculate_metrics.
    Recording HR: hr(pred, label, lo, hi) = calculate_metric_per_video with lo/hi in place of its fixed band: detrend of the
    cumulative sum (lambda 100, the module's _detrend), butter(1, [lo / fs * 2, hi / fs * 2], 'bandpass') with filtfilt, and
    the module's _calculate_fft_hr(low_pass=lo, high_pass=hi). Check: for every recording the band equal to the executed one
    gives exactly the values of the unchanged calculate_metric_per_video, and the MAE equals the stored one (2.678571...).
    Beside the MAE: the MAE without the recording of largest error, and that recording's error (no recording ID).
B3  Our PhysNet (0), six seeds, our path (main environment, as i1_toolbox.mae): stored rule-4 waveforms of the confirmatory
    seeds (cache/rule4/waveforms/distributed/rule4, keys st9t_PhysNet_0_<seed>) and of the second-pool seeds
    (cache/a11/i1_infer/rule4_s2/rule4, keys ops2_P_PhysNet_0_s<seed>), the same two bands; MAE per seed, mean over the
    three confirmatory seeds (stored 4.78) and over the six seeds, and the same largest-error exclusion.
Commands: b1 ours | b1 toolbox | b2 ours | b2 toolbox. ours in the main environment, toolbox in the repro environment
(python -B -s). Outputs: outputs/724/B/b1_<path>.json, b2_<path>.csv; per-recording errors server-only in
cache/a11/review6/b/ (new folders; refuses to overwrite).
"""
import glob
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
V = W / 'vendor' / 'st8_6ebbc9cd'
OCT = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['october_project'])  # 7.24: machine path, see config/paths.example.json
TB_OURS = OCT / 'third_party' / 'rPPG-Toolbox'
TB_REPO = W / 'cache' / 'a11' / 'toolbox_b7500b8' / 'repo'
RAW = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['ubfc2_raw'])  # 7.24: machine path, see config/paths.example.json
WAVE_TB = W / 'cache' / 'a11' / 'i1_toolbox' / 'waveforms' / 'distributed' / 'rule4'
WAVE_R4 = W / 'cache' / 'rule4' / 'waveforms' / 'distributed' / 'rule4'
WAVE_S2 = W / 'cache' / 'a11' / 'i1_infer' / 'rule4_s2' / 'rule4'
PICKLE = glob.glob(str(W / 'cache' / 'a11' / 'toolbox_run' / 'log' / '*' / 'saved_test_outputs' / '*.pickle'))
RUN_ID = 'rPPG-Toolbox_b7500b8_PURE_PhysNet_DiffNormalized'
OUT = W / 'outputs' / '724' / 'B'
SRV = W / 'cache' / 'a11' / 'review6' / 'b'
BANDS = {'a 0.6-3.3 Hz': (0.6, 3.3), 'b 0.75-2.5 Hz': (0.75, 2.5)}
EXECUTED = 'a 0.6-3.3 Hz'
STORED = {'toolbox weights': 2.6785714285714284, 'st9t_PhysNet_0_20261131': 7.198660714285714,
          'st9t_PhysNet_0_20261132': 5.106026785714286, 'st9t_PhysNet_0_20261133': 2.0298549107142856}
KEYS = {'october_project': OCT, 'work': W}


def location(p):
    p = Path(p).resolve()
    for k, root in KEYS.items():
        try:
            return k, str(p.relative_to(root.resolve()))
        except ValueError:
            pass
    return '', str(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def import_path(path):
    """The post_process module as the path imports it."""
    if path == 'ours':
        sys.path.insert(0, str(V))
        sys.path.insert(0, str(TB_OURS))
        os.environ.setdefault('ST9_NAMESPACE', 'st9g')
        from evaluation.post_process import calculate_metric_per_video  # noqa: F401
        import evaluation.post_process as P
        return P, None
    sys.path.insert(0, str(TB_REPO))
    import evaluation.metrics as M
    import evaluation.post_process as P
    assert M.calculate_metric_per_video is P.calculate_metric_per_video
    return P, M


def recordings():
    return sorted(os.listdir(RAW), key=lambda x: int(x[7:]))


def our_series(P, rid, folder, key):
    from src.st9g.preprocess import diff_normalize_label
    p = np.asarray(np.load(folder / f'{rid}.npz', allow_pickle=True)[key], np.float64)
    ppg = np.asarray([float(x) for x in (RAW / rid / 'ground_truth.txt').read_text().splitlines()[0].split()])
    return p, diff_normalize_label(ppg)[:len(p)]


def toolbox_series(M):
    import pickle
    assert len(PICKLE) == 1, PICKLE
    d = pickle.load(open(PICKLE[0], 'rb'))
    assert d['label_type'] == 'DiffNormalized' and d['fs'] == 30
    return {k: (M._reform_data_from_dict(d['predictions'][k]), M._reform_data_from_dict(d['labels'][k])) for k in d['predictions']}


def hr(P, pred, lab, lo, hi, fs=30):
    import scipy.signal
    pred = P._detrend(np.cumsum(pred), 100)
    lab = P._detrend(np.cumsum(lab), 100)
    b, a = P.butter(1, [lo / fs * 2, hi / fs * 2], btype='bandpass')
    pred = scipy.signal.filtfilt(b, a, np.double(pred))
    lab = scipy.signal.filtfilt(b, a, np.double(lab))
    return P._calculate_fft_hr(lab, fs=fs, low_pass=lo, high_pass=hi), P._calculate_fft_hr(pred, fs=fs, low_pass=lo, high_pass=hi)


def cmd_b1(path):
    out = OUT / f'b1_{path}.json'
    assert not out.exists(), out
    P, M = import_path(path)
    f = inspect.getsourcefile(P.calculate_metric_per_video)
    calls = {'butter': [], 'fft': []}
    butter0, fft0 = P.butter, P._calculate_fft_hr

    def butter_w(*a, **k):
        bound = inspect.signature(butter0).bind(*a, **k)
        bound.apply_defaults()
        x = dict(bound.arguments)
        calls['butter'].append(dict(order=int(x['N']), Wn_normalised=[float(v) for v in np.atleast_1d(x['Wn'])],
                                    btype=x['btype'], analog=bool(x['analog']), output=x['output']))
        return butter0(*a, **k)

    def fft_w(*a, **k):
        bound = inspect.signature(fft0).bind(*a, **k)
        bound.apply_defaults()
        calls['fft'].append({n: float(v) for n, v in bound.arguments.items() if n != 'ppg_signal'})
        return fft0(*a, **k)
    if path == 'ours':
        rid = recordings()[0]
        pred, lab = our_series(P, rid, WAVE_TB, RUN_ID)
        args = dict(fs=30, diff_flag=True, use_bandpass=True, hr_method='FFT')  # as i1_toolbox.mae
    else:
        ser = toolbox_series(M)
        rid = sorted(ser)[0]
        pred, lab = ser[rid]
        args = dict(diff_flag=True, fs=30, hr_method='FFT')  # as metrics.calculate_metrics (DiffNormalized, FFT)
    plain = P.calculate_metric_per_video(pred, lab, **args)
    P.butter, P._calculate_fft_hr = butter_w, fft_w
    try:
        wrapped = P.calculate_metric_per_video(pred, lab, **args)
    finally:
        P.butter, P._calculate_fft_hr = butter0, fft0
    import scipy
    key, rel = location(f)
    b = calls['butter'][0]
    rec = dict(path=path, python=sys.executable.replace(str(OCT), '<october_project>'), scipy=scipy.__version__,
               numpy=np.__version__, module=P.__name__, location_key=key, location=rel, sha256=sha(f),
               call_arguments=args, filter_calls=calls['butter'], fft_calls=calls['fft'],
               filter_order=b['order'], filter_type=b['btype'], filter_cutoff_hz=[w * 30 / 2 for w in b['Wn_normalised']],
               filtfilt=True, fft_search_hz=[[c['low_pass'], c['high_pass']] for c in calls['fft']],
               wrapped_equals_plain=[float(x) for x in wrapped[:2]] == [float(x) for x in plain[:2]])
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def summary(err):
    e = np.asarray(err, float)
    i = int(np.argmax(e))
    return dict(recordings=len(e), recording_MAE_bpm=float(e.mean()), recording_error_median_bpm=float(np.median(e)),
                recordings_error_gt_3bpm=int((e > 3).sum()), largest_error_bpm=float(e[i]),
                MAE_without_largest_bpm=float(np.delete(e, i).mean()), recordings_without_largest=len(e) - 1)


def cmd_b2(path):
    import csv
    out = OUT / f'b2_{path}.csv'
    srv = SRV / f'b2_{path}_per_recording.csv'
    assert not out.exists() and not srv.exists(), out
    P, M = import_path(path)
    series = {}
    if path == 'ours':
        rids = recordings()
        series['toolbox weights'] = {r: our_series(P, r, WAVE_TB, RUN_ID) for r in rids}
        for s in (20261131, 20261132, 20261133):
            series[f'st9t_PhysNet_0_{s}'] = {r: our_series(P, r, WAVE_R4, f'st9t_PhysNet_0_{s}') for r in rids}
        for s in (20261148, 20261149, 20261150):
            series[f'ops2_P_PhysNet_0_s{s}'] = {r: our_series(P, r, WAVE_S2, f'ops2_P_PhysNet_0_s{s}') for r in rids}
        args = dict(fs=30, diff_flag=True, use_bandpass=True, hr_method='FFT')
    else:
        series['toolbox weights'] = toolbox_series(M)
        args = dict(diff_flag=True, fs=30, hr_method='FFT')
    rows, per = [], []
    for model, ser in series.items():
        assert len(ser) == 42, (model, len(ser))
        for band, (lo, hi) in BANDS.items():
            err = []
            for rid in sorted(ser, key=lambda x: int(x[7:])):
                pred, lab = ser[rid]
                hl, hp = hr(P, pred, lab, lo, hi)
                if band == EXECUTED:
                    ref = P.calculate_metric_per_video(pred, lab, **args)
                    assert (float(hl), float(hp)) == (float(ref[0]), float(ref[1])), (model, rid)
                err.append(abs(hp - hl))
                per.append(dict(path=path, model=model, band=band, recording=rid, label_HR=float(hl), predicted_HR=float(hp),
                                error=float(abs(hp - hl))))
            s = summary(err)
            if band == EXECUTED and model in STORED:
                s['stored_MAE_bpm'] = STORED[model]
                s['equals_stored'] = s['recording_MAE_bpm'] == STORED[model]
            rows.append(dict(path=path, model=model, band=band, **s))
    if path == 'ours':
        for band in BANDS:
            for name, pre in (('our PhysNet (0), mean of seeds 20261131-33', ('st9t_',)),
                              ('our PhysNet (0), mean of six seeds', ('st9t_', 'ops2_P_'))):
                v = [r['recording_MAE_bpm'] for r in rows if r['band'] == band and r['model'].startswith(pre)]
                assert len(v) == 3 * len(pre)
                rows.append(dict(path=path, model=name, band=band, recording_MAE_bpm=float(np.mean(v)), seeds=len(v)))
    OUT.mkdir(parents=True, exist_ok=True)
    SRV.mkdir(parents=True, exist_ok=True)
    for p, rr in ((out, rows), (srv, per)):
        keys = []
        for r in rr:
            keys += [k for k in r if k not in keys]
        with open(p, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rr)
    for r in rows:
        print(r, flush=True)


if __name__ == '__main__':
    cmd, path = sys.argv[1], sys.argv[2]
    assert path in ('ours', 'toolbox')
    {'b1': cmd_b1, 'b2': cmd_b2}[cmd](path)
