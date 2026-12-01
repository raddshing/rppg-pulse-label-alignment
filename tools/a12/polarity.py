"""OPS2 7.26b 1c: polarity (waveform asymmetry) of the contact PPG used for the labels, per recording; contact signals only.
Corpora and signals (the label signal of each corpus, 30 Hz):
  PURE        every recording of the PURE index: the pulse-oximeter waveform resampled to the frame count
              (src/st9e/native.contact, as the labels of every PURE pool);
  UBFC-rPPG   the 42 recordings of the E1/B1 lists: ground_truth.txt line 1, one value per frame;
  MMPD-A      the 220 recordings of the A part (st30a_new_A_reference.csv): GT_ppg of the provider .mat, one value per frame;
  MCD-dev     the 404 development recordings: ppg_sync column 0 at the mapped meta frame times, interpolated to the 30 Hz grid
              (the Stage-5 MCD label, eval5/stage1_reference.mcd_label), finite part (db.csv rows of other subjects dropped).
Per recording: zero-phase band-pass 0.5-8 Hz (4th-order Butterworth, sosfiltfilt; upper edge min(8, 0.45 fs)), then
  skewness of the first difference (scipy.stats.skew, population form);
  rise/fall ratio = median rise time / median fall time between neighbouring extrema: extrema of the filtered signal with
  prominence >= 0.5 SD and >= 0.25 s apart (find_peaks), merged to alternate (of two equal neighbours the more extreme kept);
  rise = minimum -> next maximum, fall = maximum -> next minimum. Also with every local extremum (sign changes of the first
  difference) for reference.
A blood-volume form (fast systolic rise) has positive derivative skewness and rise/fall < 1; a light-intensity form (fast
systolic fall) the opposite signs.
Writes outputs/726b/item1/polarity_summary.csv (aggregate) and the server-only cache/a12/polarity_per_recording.csv (refuse to
overwrite). Usage (main environment): polarity.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import skew

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'audit'))
sys.path.insert(0, str(W / 'tools' / 'a12'))
import a1_common as A  # noqa: E402  (pure_index, contact, vendor path)
import mcd_ecg_scan as S  # noqa: E402  (MCD dev rows)

OUT = W / 'outputs' / '726b' / 'item1' / 'polarity_summary.csv'
SRV = W / 'cache' / 'a12' / 'polarity_per_recording.csv'
MMPD = Path(__import__('json').loads((W / 'config' / 'paths.json').read_text())['mmpd_raw'])  # read-only original
FS = 30.0


def alternate(idx, kind, y):
    out = []
    for i, k in sorted(zip(idx, kind)):
        if out and out[-1][1] == k:
            j = out[-1][0]
            if (k == 1 and y[i] > y[j]) or (k == -1 and y[i] < y[j]):
                out[-1] = (i, k)
            continue
        out.append((i, k))
    return out


def rise_fall(ext, fs):
    rise = [(b[0] - a[0]) / fs for a, b in zip(ext, ext[1:]) if a[1] == -1 and b[1] == 1]
    fall = [(b[0] - a[0]) / fs for a, b in zip(ext, ext[1:]) if a[1] == 1 and b[1] == -1]
    if not rise or not fall:
        return np.nan, len(rise), len(fall)
    return float(np.median(rise) / np.median(fall)), len(rise), len(fall)


def measures(x, fs=FS):
    x = np.asarray(x, float)
    sos = butter(4, [0.5, min(8.0, 0.45 * fs)], btype='bandpass', fs=fs, output='sos')
    y = sosfiltfilt(sos, x - x.mean())
    sk = float(skew(np.diff(y)))
    sd = float(np.std(y))
    mx, _ = find_peaks(y, prominence=0.5 * sd, distance=int(round(0.25 * fs)))
    mn, _ = find_peaks(-y, prominence=0.5 * sd, distance=int(round(0.25 * fs)))
    ext = alternate(list(mx) + list(mn), [1] * len(mx) + [-1] * len(mn), y)
    ratio, nr, nf = rise_fall(ext, fs)
    d = np.sign(np.diff(y))
    ch = np.flatnonzero(d[1:] != d[:-1]) + 1
    ext_all = [(int(i), 1 if d[i - 1] > 0 else -1) for i in ch if d[i - 1] != 0]
    ratio_all, _, _ = rise_fall(ext_all, fs)
    return dict(samples=len(x), skew_diff=sk, rise_fall_ratio=ratio, rises=nr, falls=nf, rise_fall_ratio_all_extrema=ratio_all)


def signals():
    for rid, row in sorted(A.pure_index().items()):
        yield 'PURE', rid, A.contact(row, 'PURE', None)
    seen = set()
    for r in csv.DictReader(open(W / 'cache' / 'ubfc709' / 'plan' / 'PhysNet_originals.csv', newline='')):
        if r['recording_id'] in seen:
            continue
        seen.add(r['recording_id'])
        with open(r['ground_truth_path']) as f:
            gt = np.asarray([float(v) for v in f.readline().split()])
        assert len(gt) == int(r['frame_count'])
        yield 'UBFC-rPPG', r['recording_id'], gt
    ref = sorted({r['recording_id'] for r in csv.DictReader(open(A.VENDOR / 'outputs' / 'st30a_new_A_reference.csv', newline=''))})
    for rid in ref:
        raw = loadmat(MMPD / (rid + '.mat'), variable_names=['GT_ppg'])['GT_ppg'].T.reshape(-1).astype(np.float64)
        yield 'MMPD-A', rid, raw
    from src.st5c.mcd_align import timestamp_table
    from src.st11x.pathways import uniform_frame_grid
    recs = {r['recording_id']: r for r in csv.DictReader(open(W / 'outputs' / '1b' / 'mcd_dev_recordings.csv', newline=''))}
    for row in S.dev_rows():
        rid = f"{row['patient_id']}_{row['step']}"
        _, stamps = timestamp_table(S.M / row['meta'])
        meta = (stamps.astype(float) - float(stamps[0])) / 1e6
        sync = np.loadtxt(S.M / row['ppg_sync'], ndmin=2)[:, 0]
        k = int(recs[rid]['k_star'])
        mapped = meta[k:k + len(sync)]
        grid = uniform_frame_grid(np.array([0.0, float(recs[rid]['span_seconds'])]))
        lab = np.interp(grid, mapped, sync)
        lab = lab[(grid >= mapped[0]) & (grid <= mapped[-1])]
        yield 'MCD-dev', rid, lab


def main():
    assert not OUT.exists() and not SRV.exists()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    SRV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for corpus, rid, x in signals():
        assert np.isfinite(x).all(), (corpus, rid)
        rows.append(dict(corpus=corpus, recording_id=rid, **measures(x)))
    with open(SRV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    summ = []
    for c in ('PURE', 'UBFC-rPPG', 'MMPD-A', 'MCD-dev'):
        x = [r for r in rows if r['corpus'] == c]
        sk = np.array([r['skew_diff'] for r in x])
        ra = np.array([r['rise_fall_ratio'] for r in x])
        rall = np.array([r['rise_fall_ratio_all_extrema'] for r in x])
        summ.append(dict(corpus=c, recordings=len(x), skew_positive=int((sk > 0).sum()), skew_negative=int((sk < 0).sum()),
                         skew_median=float(np.median(sk)), skew_q25=float(np.quantile(sk, .25)), skew_q75=float(np.quantile(sk, .75)),
                         rise_fall_ratio_median=float(np.nanmedian(ra)), rise_fall_ratio_q25=float(np.nanquantile(ra, .25)),
                         rise_fall_ratio_q75=float(np.nanquantile(ra, .75)), ratio_below_1=int((ra < 1).sum()), ratio_above_1=int((ra > 1).sum()),
                         ratio_undefined=int(np.isnan(ra).sum()), rise_fall_ratio_all_extrema_median=float(np.nanmedian(rall)),
                         median_rises_per_recording=float(np.median([r['rises'] for r in x]))))
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(summ)
    for s in summ:
        print(s)


if __name__ == '__main__':
    main()
