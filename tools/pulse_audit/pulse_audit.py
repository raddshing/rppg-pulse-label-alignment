"""Polarity and delay audit of a training corpus: relation of the facial pulse to the contact signal (one row of Suppl. Table S2).

Input: a CSV list of recordings (columns recording_id, subject_id, video, ppg[, fps]):
  video  a video file (decoded in order with OpenCV) or a folder of image frames (sorted by name);
  ppg    the contact signal with one value per video frame (.npy, or a text/CSV file of numbers in frame order);
  fps    frame rate (default 30); the filters assume 30 Hz, as in the paper (frames are treated as 30-Hz samples).
Per recording, every complete 300-frame context from frame 0:
  face mask   MediaPipe Face Landmarker (VIDEO mode, one face, timestamps round(1000 i / 30) ms within the context), missing
              landmarks interpolated over the context, convex hull of the face oval filled with 1, eyes, eyebrows and inner
              lips with 0, Gaussian blur (sigma 2 px, reflect border), clipped to [0, 1] (face_mask_indices.json: landmark
              index groups of MediaPipe's face mesh);
  face signal mask-weighted mean RGB per frame, G / mean(G) - 1, first-order Butterworth band-pass 0.6-3.3 Hz (zero phase);
  contact     the same filter;
  lag curve   Pearson correlation of face signal and contact signal for lags -30..+30 frames (lag > 0: video later).
Recording: the context curves averaged; sign and lag of the largest |correlation| (+-30), lag of the largest signed
correlation within +-15 (the delay rule's estimator); contact HR = median over the contexts of the HR readout of the paper
(detrending, band-pass 0.6-3.3 Hz, periodogram peak); half period T0/2 = 900 / HR frames.
Harmonic phase (per recording, both signals over all contexts; fs = the listed frame rate): Welch 10-s Hann segments, 50% overlap; f0 = contact spectral
peak in 0.7-3.0 Hz; phi1, phi2 = cross-spectrum phase at f0, 2 f0; Delta = wrap(phi2 - 2 phi1); decided only if the
magnitude-squared coherence is >= 0.5 at f0 and >= 0.25 at 2 f0: |Delta| >= 120 deg negative, <= 60 deg positive, otherwise
undecided.
Contact waveform (the whole contact signal of the recording, mean removed): band-pass 0.5-8 Hz (4th-order Butterworth, zero
phase, 30 Hz); rise/fall ratio = median rise time (minimum to
next maximum) / median fall time (maximum to next minimum) between extrema of prominence >= 0.5 SD at least 0.25 s apart;
skewness of the first difference. A blood-volume form rises faster than it falls (ratio < 1, positive skew).
Corpus row (summary.csv): recordings, negative share of the |correlation| sign, majority sign and the median [IQR] lag of the
majority-sign recordings, OLS slope of the signed-correlation lag on T0/2 with a subject bootstrap interval (B = 2000),
harmonic decisions (negative, positive, undecided), median rise/fall ratio and the share of recordings with a positively
skewed first difference.
Reading the row: a negative majority sign with a slope near -1 means that a delay fitted by signed correlation absorbs the
negative polarity as a half-period delay; then use the sign and lag of the largest |correlation| (s, d) for editing and
lag-preserving resampling (README, checklist).
Usage: python pulse_audit.py LIST.csv OUT_DIR --model face_landmarker.task [--workers N]
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAGS = np.arange(-30, 31)
MODEL = None


# ------------------------------------------------------------------ signals
def editor_band(x):
    from scipy.signal import butter, filtfilt
    b, a = butter(1, [.6 / 15, 3.3 / 15], btype='bandpass')
    return filtfilt(b, a, np.asarray(x, np.float64), axis=0)


def lag_curve(y, p, lags=LAGS):
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        lag = int(lag)
        a, b = (y[lag:], p[:-lag]) if lag > 0 else (y[:lag], p[-lag:]) if lag < 0 else (y, p)
        if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0:
            out[i] = float(np.corrcoef(a, b)[0, 1])
    return out


def summarize(c, lags=LAGS):
    c = np.asarray(c, float)
    fin = np.isfinite(c)
    if not fin.any():
        return dict(L_abs=None, sign=None, c_abs=np.nan, L_sig15=None, c_sig15=np.nan)
    i = int(np.nanargmax(np.where(fin, np.abs(c), -np.inf)))
    s = 1 if c[i] > 0 else -1
    in15 = (np.abs(lags) <= 15) & fin
    j = int(np.flatnonzero(in15)[np.argmax(c[in15])])
    return dict(L_abs=int(lags[i]), sign=s, c_abs=float(abs(c[i])), L_sig15=int(lags[j]), c_sig15=float(c[j]))


def detrend(x, lam=100.0):
    """Smoothness-priors detrending (Tarvainen et al.): (I - (I + lam^2 D2'D2)^-1) x, as the HR readout of the paper."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    x = np.asarray(x, np.float64)
    n = len(x)
    d2 = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    return x - spsolve((sparse.eye(n) + lam ** 2 * (d2.T @ d2)).tocsc(), x)


def window_hr(x, fs=30.0, band=(.6, 3.3)):
    """HR readout of one 10-s window: detrending, first-order band-pass, periodogram with the next power of two points,
    highest peak in the band (bpm)."""
    from scipy.signal import butter, filtfilt, periodogram
    b, a = butter(1, [band[0] / fs * 2, band[1] / fs * 2], btype='bandpass')
    y = filtfilt(b, a, detrend(x))
    f, s = periodogram(y, fs=fs, nfft=1 << (len(y) - 1).bit_length(), detrend=False)
    m = (f >= band[0]) & (f <= band[1])
    return float(f[m][np.argmax(s[m])] * 60)


def harmonic_phase(v, p, fs=30.0):
    from scipy.signal import csd, welch
    v, p = editor_band(v), editor_band(p)
    n = int(round(10 * fs))
    kw = dict(fs=fs, window='hann', nperseg=n, noverlap=n // 2, nfft=n, detrend='constant', scaling='density', average='mean')
    f, spp = welch(p, **kw)
    _, svv = welch(v, **kw)
    _, s = csd(p, v, **kw)
    band = np.flatnonzero((f >= .7) & (f <= 3.0))
    k0 = int(band[np.argmax(spp[band])])
    g = np.abs(s) ** 2 / (svv * spp)
    phi1, phi2 = np.angle(s[k0]), np.angle(s[2 * k0])
    delta = float(np.degrees(np.angle(np.exp(1j * (phi2 - 2 * phi1)))))
    if g[k0] >= .5 and g[2 * k0] >= .25:
        dec = 'negative' if abs(delta) >= 120 else 'positive' if abs(delta) <= 60 else 'undecided'
    else:
        dec = 'undecided'
    return dict(harmonic_decision=dec, harmonic_delta_deg=delta, coherence_f0=float(g[k0]), coherence_2f0=float(g[2 * k0]))


def waveform(p, fs=30.0):
    from scipy.signal import butter, find_peaks, sosfiltfilt
    from scipy.stats import skew
    p = np.asarray(p, float)
    x = sosfiltfilt(butter(4, [0.5, min(8.0, 0.45 * fs)], btype='bandpass', fs=fs, output='sos'), p - p.mean())
    sd = np.std(x)
    hi, _ = find_peaks(x, prominence=0.5 * sd, distance=max(1, int(round(0.25 * fs))))
    lo, _ = find_peaks(-x, prominence=0.5 * sd, distance=max(1, int(round(0.25 * fs))))
    ext = sorted([(i, 1) for i in hi] + [(i, -1) for i in lo])
    alt = []
    for i, k in ext:   # alternate maxima and minima; of two equal neighbours keep the more extreme
        if alt and alt[-1][1] == k:
            if (k == 1 and x[i] > x[alt[-1][0]]) or (k == -1 and x[i] < x[alt[-1][0]]):
                alt[-1] = (i, k)
        else:
            alt.append((i, k))
    rise = [b[0] - a[0] for a, b in zip(alt, alt[1:]) if a[1] == -1 and b[1] == 1]
    fall = [b[0] - a[0] for a, b in zip(alt, alt[1:]) if a[1] == 1 and b[1] == -1]
    ratio = float(np.median(rise) / np.median(fall)) if rise and fall else np.nan
    return dict(rise_fall_ratio=ratio, derivative_skewness=float(skew(np.diff(x))))


# ------------------------------------------------------------------ video and masks
def frames(video):
    import cv2
    v = Path(video)
    if v.is_dir():
        for p in sorted(x for x in v.iterdir() if x.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp')):
            yield cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        return
    cap = cv2.VideoCapture(str(v))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    cap.release()


def face_weighted_rgb(clip, model):
    import cv2
    import mediapipe as mpp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    groups = json.loads((HERE / 'face_mask_indices.json').read_text())
    opts = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=model, delegate=python.BaseOptions.Delegate.CPU),
                                        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_facial_transformation_matrixes=True)
    n, h, w = clip.shape[:3]
    pts = np.full((n, 478, 2), np.nan, np.float32)
    with vision.FaceLandmarker.create_from_options(opts) as tracker:
        for i, rgb in enumerate(clip):
            r = tracker.detect_for_video(mpp.Image(image_format=mpp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), round(i * 1000 / 30))
            if r.face_landmarks:
                pts[i] = [[q.x * w, q.y * h] for q in r.face_landmarks[0]]
    detected = np.isfinite(pts[:, 0, 0])
    if not detected.any():
        raise RuntimeError('no face landmark in the context')
    flat = pts.reshape(n, -1)
    for k in range(flat.shape[1]):
        good = np.isfinite(flat[:, k])
        flat[:, k] = np.interp(np.arange(n), np.flatnonzero(good), flat[good, k])
    out = np.empty((n, 3))
    for i, (rgb, p) in enumerate(zip(clip, pts)):
        m = np.zeros((h, w), np.uint8)
        for name, val in (('FACE_OVAL', 1), ('LEFT_EYE', 0), ('RIGHT_EYE', 0), ('LEFT_EYEBROW', 0), ('RIGHT_EYEBROW', 0), ('INNER_LIPS', 0)):
            cv2.fillConvexPoly(m, cv2.convexHull(np.rint(p[groups[name]]).astype(np.int32)), val)
        m = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2., sigmaY=2., borderType=cv2.BORDER_REFLECT_101), 0, 1)
        if m.sum() <= 0:
            raise RuntimeError('empty face mask')
        out[i] = (rgb.astype(np.float64) * m[:, :, None]).sum(axis=(0, 1)) / m.sum(dtype=np.float64)
    return out, float(1 - detected.mean())


def read_ppg(path):
    p = Path(path)
    if p.suffix == '.npy':
        return np.load(p).astype(float).reshape(-1)
    return np.array([float(x) for x in p.read_text().replace(',', ' ').split()], float)


def job(row):
    t0 = time.time()
    ppg = read_ppg(row['ppg'])
    buf, curves, rgb_all, ppg_all, ctx = [], [], [], [], []
    n = 0
    for f in frames(row['video']):
        buf.append(f)
        n += 1
        if len(buf) == 300:
            j = len(ctx)
            p_raw = ppg[300 * j:300 * j + 300]
            status = 'ok'
            if len(p_raw) < 300 or not np.isfinite(p_raw).all():
                status = 'contact unavailable'
            else:
                try:
                    rgb, miss = face_weighted_rgb(np.asarray(buf), MODEL)
                except RuntimeError as ex:
                    status = f'mask failure: {ex}'
            if status == 'ok':
                g = rgb[:, 1] / rgb[:, 1].mean() - 1
                c = lag_curve(editor_band(g), editor_band(p_raw))
                curves.append(c)
                rgb_all.append(rgb)
                ppg_all.append(p_raw)
                ctx.append(dict(recording_id=row['recording_id'], context=j, status=status, landmark_missing=miss,
                                contact_HR=window_hr(p_raw), **summarize(c)))
            else:
                ctx.append(dict(recording_id=row['recording_id'], context=j, status=status))
            buf = []
    rec = dict(recording_id=row['recording_id'], subject_id=row['subject_id'], frames=n, contexts=len(ctx), contexts_ok=len(curves),
               seconds=time.time() - t0)
    if curves:
        s = summarize(np.nanmean(curves, axis=0))
        hr = float(np.median([c['contact_HR'] for c in ctx if c['status'] == 'ok']))
        rgb = np.concatenate(rgb_all)
        v = rgb[:, 1] / rgb[:, 1].mean() - 1
        fps = float(row.get('fps') or 30)
        rec.update(sign=s['sign'], lag_abs=s['L_abs'], corr_abs=s['c_abs'], lag_signed15=s['L_sig15'], corr_signed15=s['c_sig15'],
                   contact_HR=hr, half_period_frames=900.0 / hr, **harmonic_phase(v, np.concatenate(ppg_all), fps),
                   **waveform(ppg[:n][np.isfinite(ppg[:n])]))   # 30-Hz filters, as the other filters
    return rec, ctx


def init(model):
    global MODEL
    MODEL = model
    import cv2
    cv2.setNumThreads(1)


def corpus_row(recs, b=2000):
    r = [x for x in recs if x.get('sign') is not None]
    sign = np.array([x['sign'] for x in r])
    neg = int((sign == -1).sum())
    maj = -1 if neg > len(r) / 2 else 1
    lag = np.array([x['lag_abs'] for x in r if x['sign'] == maj], float)
    half = np.array([x['half_period_frames'] for x in r])
    sig = np.array([x['lag_signed15'] for x in r], float)
    slope = float(np.polyfit(half, sig, 1)[0]) if len(r) > 2 else np.nan
    subj = sorted({x['subject_id'] for x in r})
    idx = {s: [i for i, x in enumerate(r) if x['subject_id'] == s] for s in subj}
    rng = np.random.default_rng(20261110)
    bs = []
    for _ in range(b):
        ii = [i for s in rng.choice(subj, len(subj)) for i in idx[s]]
        bs.append(np.polyfit(half[ii], sig[ii], 1)[0] if np.ptp(half[ii]) > 0 else np.nan)
    dec = [x['harmonic_decision'] for x in r]
    return dict(recordings=len(r), negative_share=neg / len(r) if r else np.nan, negative_recordings=neg, majority_sign=maj,
                majority_recordings=int((sign == maj).sum()), majority_lag_median=float(np.median(lag)) if len(lag) else np.nan,
                majority_lag_q25=float(np.percentile(lag, 25)) if len(lag) else np.nan,
                majority_lag_q75=float(np.percentile(lag, 75)) if len(lag) else np.nan,
                signed_lag_slope_on_half_period=slope, slope_ci_lo=float(np.nanpercentile(bs, 2.5)), slope_ci_hi=float(np.nanpercentile(bs, 97.5)),
                harmonic_negative=dec.count('negative'), harmonic_positive=dec.count('positive'), harmonic_undecided=dec.count('undecided'),
                rise_fall_ratio_median=float(np.nanmedian([x['rise_fall_ratio'] for x in r])),
                positive_derivative_skew=int(sum(x['derivative_skewness'] > 0 for x in r)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('list'), ap.add_argument('out'), ap.add_argument('--model', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.list, newline='')))
    recs, ctx = [], []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('spawn'), initializer=init, initargs=(a.model,)) as ex:
        for n, (r, c) in enumerate(ex.map(job, rows), 1):
            recs.append(r)
            ctx += c
            print(f'{n}/{len(rows)} {r["recording_id"]} contexts {r["contexts_ok"]}/{r["contexts"]}', flush=True)
    for name, data in (('recordings.csv', recs), ('contexts.csv', ctx), ('summary.csv', [corpus_row(recs)])):
        keys = []
        for d in data:
            keys += [k for k in d if k not in keys]
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    print(json.dumps(corpus_row(recs), indent=1))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    main()
