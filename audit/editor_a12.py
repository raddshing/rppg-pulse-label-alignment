"""OPS2 7.26b 3 (A12 E2): injection modes of the PURE editing 2x2 (design table results/a12/design/pure2x2_bins5.csv), beside the modes of
audit/editor_frac.py (unchanged; every other mode is passed to it).

  'a12_M' (ii-M): -g*(t - d - delta), delta = (mu_b / 360) T*
  'a12_D' (ii-D): -g*(t - d - delta), delta = (wrap(phi_lag - mu_b) / 360) T*
with d = D_FRAMES (2), T* = 1800 / h* frames, phi_lag = wrap(360 (tau + T*/2 - d) / T*) deg (tau = int tau_rec), wrap to
(-180, 180] deg as tools/a11/t1_design.wrap_deg, and mu_b the circular mean of the (ii-lag) phases of the item's 5-bpm target
bin (70-140 bpm), read from the 7.26a design table outputs/726a/pure2x2_bins5.csv (SHA-256 fixed below, 14 bins).
The fractional delay is read from the same 330-sample target context by linear interpolation, exactly as
editor_frac.lag_frac_wave (positions arange(300) + 15 - delay). Amplitude A, g0, g*(t - tau), notch, masks, calibration,
rounding and label are those of the other modes (gen_pool.job).
"""
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import editor_frac as EF  # noqa: E402
import numpy as np  # noqa: E402

E = EF.E
TABLE = Path(__file__).resolve().parents[1] / 'results' / 'a12' / 'design' / 'pure2x2_bins5.csv'
TABLE_SHA = 'da8f0d8b072c27cad8629f066d85dc4030be5a6add660fc635e76a2316ca130d'
MODES = ('a12_M', 'a12_D')


def mu_table():
    b = TABLE.read_bytes()
    assert hashlib.sha256(b).hexdigest() == TABLE_SHA, 'design table changed'
    rows = list(csv.DictReader(TABLE.read_text().splitlines()))
    out = [(float(r['targets'].split('-')[0]), float(r['targets'].split('-')[1]), float(r['mu_b_deg'])) for r in rows]
    assert [(lo, hi) for lo, hi, _ in out] == [(float(lo), float(lo + 5)) for lo in range(70, 140, 5)]
    return out


MU = mu_table()


def wrap_deg(x):
    return np.degrees(np.angle(np.exp(1j * np.radians(x))))


def delay_of(target, tau, mode, d=E.D_FRAMES):
    ts = 1800.0 / target
    mu = [m for lo, hi, m in MU if lo <= target < hi]
    assert len(mu) == 1, target
    mu = mu[0]
    if mode == 'a12_M':
        return d + mu / 360.0 * ts
    phi = wrap_deg(360.0 * (int(tau) + ts / 2 - d) / ts)
    return d + wrap_deg(phi - mu) / 360.0 * ts


def delay_wave(gt, start, original, target, delay):
    from src.st9e.native import normalize, parameters, resample  # the helpers of lag_shift_wave / lag_frac_wave
    up, down = parameters(target / original)
    tg = normalize(resample(gt, start, up, down))
    pos = np.arange(300) + 15 - delay
    E.check('A12 delay positions inside the target context', pos.min() >= 0 and pos.max() <= len(tg) - 1)
    return -np.interp(pos, np.arange(len(tg)), tg)


def injection_wave(gt, start, original, target, tau, injection):
    """editor_frac.injection_wave with the added modes a12_M and a12_D; all other modes unchanged."""
    if injection in MODES:
        g0, gstar = E.ppg_vectors(gt, start, original, target, tau)
        return g0, gstar, delay_wave(gt, start, original, target, delay_of(target, tau, injection))
    return EF.injection_wave(gt, start, original, target, tau, injection)
