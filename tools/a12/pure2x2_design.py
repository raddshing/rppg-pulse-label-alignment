"""OPS2 7.26a 2 (A12 design): PURE editing 2x2 on the FactorizePhys first pool, contact PPG only (no pixels, no model, no pool
written). Items, contexts, targets, notch, masks and amplitude are those of the (ii-alpha) pools (cache/pools_e7, 7.09b E7), i.e.
the first-pool FactorizePhys (ii-pc)/(ii-lag) items (cache/pools/FPm_lag_shift_all_manifest.csv); only the injected term differs.

Injected term -g*(t - delay) read from the item's 330-sample target context (archived ppg_vectors context; linear
interpolation at fractional positions, as editor_pc.lag_shift_wave / editor_frac.lag_frac_wave):
  (ii-pc)  delay = d                                    (d = 2)
  (ii-lag) delay = tau_k + T*/2                         (tau_k = int tau_rec of the recording, T* = 1800 / h* frames)
  (ii-M)   delay = d + delta_k, delta_k = (mu_b / 2 pi) T*_k
  (ii-D)   delay = d + delta_k, delta_k = (wrap(phi_k - mu_b) / 2 pi) T*_k
Item phase against (ii-pc) at f* (7.26a 2): phi_k = wrap(2 pi (tau_k + T*/2 - d) / T*) for (ii-lag); mu_b = circular mean of
the (ii-lag) phases of the item's 5-bpm target bin (70-140 bpm); (ii-M) has mu_b, (ii-D) wrap(phi_k - mu_b), (ii-pc) 0.
Checks per item (all 2384):
  - items, targets, contexts, reference HR, tau and rounding keys equal in the (ii-lag), (ii-pc) and three (ii-alpha) manifests;
    tau of the manifest = int tau_rec of the tau table;
  - the delay formula reproduces the existing waves exactly: delay d = -ppg_vectors(.., d) target ((ii-pc) path of
    editor_pc.injection_wave), tau + T*/2 = editor_pc.lag_shift_wave (equal or, where the order of the two float subtractions differs, max |difference| <=
    1e-12), d + alpha (tau + T*/2 - d) = editor_frac.lag_frac_wave
    (alpha 0.25, 0.5, 0.75);
  - positions arange(300) + 15 - delay inside the 330-sample context for (ii-M) and (ii-D);
  - achieved phase: angle of the Hann-windowed DFT at f* = h*/1800 of the (ii-pc) wave minus that of the arm's wave, minus the
    design phase (median, share within 10 deg, maximum);
  - overall mean |phi| of (ii-lag) = 78.27 deg of the 7.15 posthoc table (outputs/715/ubfc_phase_error.csv, PURE FactorizePhys).
Pool time: wall times of the earlier FactorizePhys first-pool generations (logs; train/gen_pool.py and gen_pool_frac.py).
Writes outputs/726a/pure2x2_bands.csv, pure2x2_bins5.csv, pure2x2_checks.csv, pure2x2_pool_time_sources.csv and the
server-only plan cache/a12/plan/item_plan_PURE_first_FPm_2x2.csv (refuse to overwrite).
Usage (main environment): pure2x2_design.py
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]  # repository root
sys.path.insert(0, str(W / 'audit'))
sys.path.insert(0, str(W / 'tools' / 'a11'))
sys.path.insert(0, str(W / 'tools' / 'a12'))
import editor_frac as EF  # noqa: E402
E = EF.E  # editor_pc (D_FRAMES, lag_shift_wave, ppg_vectors via a1_common)
import t1_design as T  # noqa: E402  (wrap_deg, circ, stats, BANDS)
import id_design as ID  # noqa: E402  (read, write)
from t1_labels import phase_at  # noqa: E402

OUT = W / 'outputs' / '726a'
PLAN = W / 'cache' / 'a12' / 'plan'
D_ = E.D_FRAMES
BINS5 = [(lo, lo + 5) for lo in range(70, 140, 5)]
BANDS = [('70-100', 70, 100)] + T.BANDS + [('all', 70, 140)]
LAG = W / 'cache' / 'pools' / 'FPm_lag_shift_all_manifest.csv'
OTHERS = [W / 'cache' / 'pools' / 'FPm_polarity_explicit_all_manifest.csv'] + [
    W / 'cache' / 'pools_e7' / f'FPm_lag_frac_{a}_all_manifest.csv' for a in ('0.25', '0.5', '0.75')]


def delay_wave(gt, start, original, target, delay):
    """-g*(t - delay), the context and interpolation of editor_frac.lag_frac_wave with the delay as an argument."""
    from src.st9e.native import normalize, parameters, resample
    up, down = parameters(target / original)
    tg = normalize(resample(gt, start, up, down))
    pos = np.arange(300) + 15 - delay
    inside = pos.min() >= 0 and pos.max() <= len(tg) - 1
    return -np.interp(pos, np.arange(len(tg)), tg), inside


def pool_times():
    """Earlier FactorizePhys first-pool generations: modes, workers, items, wall seconds (last progress line of the log)."""
    runs = [('pool_704_FPm_ii_original.log', 'original ((ii))', 1, 6, 'run_704_fpm_orig_pools.sh'),
            ('pool_arm_FPm_iinv_ilag.log', 'polarity_inverted + lag_shift ((ii-inv), (ii-lag))', 2, 4, 'run_arm_chain.sh make_pool'),
            ('regen712_FPm.log', 'polarity_explicit ((ii-pc) regeneration, 7.12b)', 1, 8, 'cache/ubfc709/run_712b_core.sh (nice 19)'),
            ('e7_pool_FPm.log', 'lag_frac 0.25 + 0.5 + 0.75 ((ii-alpha), 7.09b E7)', 3, 4, 'STATUS_ALERT 7.09b; CPU shared, reniced')]
    out = []
    for log, modes, nm, workers, src in runs:
        lines = [x for x in (W / 'logs' / log).read_text(errors='replace').splitlines() if re.search(r' 47/47 recordings, ', x)]
        m = re.search(r'47/47 recordings, (\d+) (?:rows|items), (\d+)s', lines[-1])
        rows, sec = int(m.group(1)), int(m.group(2))
        out.append(dict(log=f'logs/{log}', modes=modes, n_modes=nm, workers=workers, launcher=src, item_modes=rows,
                        wall_seconds=sec, wall_hours=sec / 3600, seconds_per_item_mode_wall=sec / rows,
                        worker_seconds_per_item_mode=sec * workers / rows))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for n in ('pure2x2_bands.csv', 'pure2x2_bins5.csv', 'pure2x2_checks.csv', 'pure2x2_pool_time_sources.csv'):
        assert not (OUT / n).exists(), n
    checks = []
    lag = ID.read(LAG)
    lag = [r for r in lag if r.get('generation_excluded', 'False') != 'True']
    key = lambda r: (r['chunk_id'], r['augmentation_index'])
    fields = ('target_HR', 'context_start', 'context_offset', 'reference_HR', 'ops2_tau_rec', 'rounding_h', 'recording_id')
    base = {key(r): tuple(r[f] for f in fields) for r in lag}
    for p in OTHERS:
        o = [r for r in ID.read(p) if r.get('generation_excluded', 'False') != 'True']
        same = len(o) == len(lag) and {key(r): tuple(r[f] for f in fields) for r in o} == base
        checks.append(dict(check=f'{p.relative_to(W)}: same items, targets, contexts, reference HR, tau, rounding keys as (ii-lag)',
                           value=len(o), passed=same))
    taus = E.tau_table()
    tau_ok = all(int(r['ops2_tau_rec']) == int(taus[r['recording_id']]['tau_rec']) for r in lag)
    checks.append(dict(check='tau of the manifest = int tau_rec of the tau table', value=len(lag), passed=tau_ok))
    h = np.array([float(r['target_HR']) for r in lag])
    tau = np.array([int(r['ops2_tau_rec']) for r in lag], float)
    Ts = 1800.0 / h
    phL = T.wrap_deg(360.0 * (tau + Ts / 2 - D_) / Ts)
    bi = np.full(len(h), -1)
    for i, (lo, hi) in enumerate(BINS5):
        bi[(h >= lo) & (h < hi)] = i
    assert (bi >= 0).all()
    mu = np.array([T.circ(phL[bi == i])[0] for i in range(len(BINS5))])[bi]
    phM = mu.copy()
    phD = T.wrap_deg(phL - mu)
    ph = {'(ii-pc)': np.zeros(len(h)), '(ii-lag)': phL, '(ii-M)': phM, '(ii-D)': phD}
    delay = {'(ii-pc)': np.full(len(h), float(D_)), '(ii-lag)': tau + Ts / 2,
             '(ii-M)': D_ + phM / 360.0 * Ts, '(ii-D)': D_ + phD / 360.0 * Ts}
    # 7.15 posthoc value
    ref = {r['targets']: r for r in csv.DictReader(open(W / 'outputs' / '715' / 'ubfc_phase_error.csv', newline=''))
           if r['corpus'] == 'PURE' and r['backbone'] == 'FactorizePhys'}
    for n, lo, hi in (('all', 70, 140.0001), ('target 70-100 bpm', 70, 100), ('target 100-140 bpm', 100, 140.0001)):
        m = (h >= lo) & (h < hi)
        v, w = float(np.abs(phL[m]).mean()), float(ref[n]['mean_abs_phase_error_deg'])
        checks.append(dict(check=f'(ii-lag) mean |phi|, {n} = 7.15 PURE FactorizePhys table (outputs/715/ubfc_phase_error.csv)',
                           value=f'{v:.10f} vs {w:.10f} (items {int(m.sum())} vs {ref[n]["items"]})',
                           passed=bool(abs(v - w) < 1e-9 and int(m.sum()) == int(ref[n]['items']))))
    # per item waves
    cache, worst = {}, {k: [] for k in ph}
    exact = dict(pc=0, lag=0, a25=0, a50=0, a75=0)
    lag_diff = 0.0  # (ii-lag): editor_pc.lag_shift_wave subtracts tau and T*/2 from the positions one after the other
    inside = {k: 0 for k in ph}
    for j, r in enumerate(lag):
        rid = r['recording_id']
        if rid not in cache:
            cache[rid] = E.contact(E.pure_index()[rid], 'PURE', None)
        gt = cache[rid]
        cs, h0, tgt, tk = int(r['context_start']), float(r['reference_HR']), float(r['target_HR']), int(r['ops2_tau_rec'])
        waves = {}
        for k in ph:
            waves[k], ok = delay_wave(gt, cs, h0, tgt, float(delay[k][j]))
            inside[k] += bool(ok)
        _, gd = E.ppg_vectors(gt, cs, h0, tgt, D_)
        exact['pc'] += bool(np.array_equal(waves['(ii-pc)'], -gd))
        wl = E.lag_shift_wave(gt, cs, h0, tgt, tk)
        exact['lag'] += bool(np.array_equal(waves['(ii-lag)'], wl))
        lag_diff = max(lag_diff, float(np.abs(waves['(ii-lag)'] - wl).max()))
        for a, n in ((0.25, 'a25'), (0.5, 'a50'), (0.75, 'a75')):
            wa, _ = delay_wave(gt, cs, h0, tgt, D_ + a * (tk + (1800.0 / tgt) / 2 - D_))
            exact[n] += bool(np.array_equal(wa, EF.lag_frac_wave(gt, cs, h0, tgt, tk, a)))
        f = tgt / 1800.0
        a0 = phase_at(waves['(ii-pc)'], f)
        for k in ph:
            worst[k].append(float(T.wrap_deg(np.degrees(a0 - phase_at(waves[k], f)) - ph[k][j])))
    N = len(lag)
    for n, label in (('pc', 'delay d = (ii-pc) wave of editor_pc.injection_wave'), ('lag', 'delay tau + T*/2 = editor_pc.lag_shift_wave'),
                     ('a25', 'delay d + 0.25 (tau + T*/2 - d) = editor_frac.lag_frac_wave 0.25'),
                     ('a50', 'delay d + 0.5 (tau + T*/2 - d) = editor_frac.lag_frac_wave 0.5'),
                     ('a75', 'delay d + 0.75 (tau + T*/2 - d) = editor_frac.lag_frac_wave 0.75')):
        if n == 'lag':  # same positions up to the order of two float subtractions
            checks.append(dict(check=f'{label} (array equal; otherwise max |difference| <= 1e-12)',
                               value=f'{exact[n]}/{N} equal, max |difference| {lag_diff:.3e}', passed=lag_diff <= 1e-12))
            continue
        checks.append(dict(check=f'{label} (array equal)', value=f'{exact[n]}/{N}', passed=exact[n] == N))
    for k in ph:
        checks.append(dict(check=f'{k}: positions inside the 330-sample target context', value=f'{inside[k]}/{N}', passed=inside[k] == N))
        dp = np.array(worst[k])
        checks.append(dict(check=f'{k}: achieved minus design phase at f* (median within 1 deg, >= 90% within 10 deg)',
                           value=f'median {np.median(dp):.3f} deg, within 10 deg {np.mean(np.abs(dp) <= 10):.4f}, '
                                 f'q05 {np.quantile(dp, .05):.2f}, q95 {np.quantile(dp, .95):.2f}, max |.| {np.abs(dp).max():.2f}',
                           passed=bool(abs(np.median(dp)) <= 1 and np.mean(np.abs(dp) <= 10) >= .9)))
    for k in ph:
        checks.append(dict(check=f'{k}: delay range (frames)', value=f'{delay[k].min():.3f} to {delay[k].max():.3f}', passed=True))
    for i, (lo, hi) in enumerate(BINS5):
        m = bi == i
        muL, RL = T.circ(phL[m])
        muD, RD = T.circ(phD[m])
        checks.append(dict(check=f'{lo}-{hi}: (ii-D) circular mean 0 and R_b equal to (ii-lag)', value=f'{muD:.1e} deg, dR {RD - RL:.1e}',
                           passed=bool(abs(muD) < 1e-6 and abs(RD - RL) < 1e-12)))
    bands, bins = [], []
    for k in ph:
        for n, lo, hi in BANDS:
            bands.append(dict(arm=k, targets=n, **T.stats(h, ph[k], lo, hi)))
    for lo, hi in BINS5:
        row = dict(targets=f'{lo}-{hi}')
        for k in ('(ii-lag)', '(ii-D)'):
            s = T.stats(h, ph[k], lo, hi)
            row.update({f'{k} items': s['items'], f'{k} circular_mean_deg': s['circular_mean_deg'],
                        f'{k} resultant_length': s['resultant_length'], f'{k} mean_abs_phase_deg': s['mean_abs_phase_deg']})
        m = (h >= lo) & (h < hi)
        row.update({'mu_b_deg': row['(ii-lag) circular_mean_deg'], 'R_b': row['(ii-lag) resultant_length'],
                    'delta_M_frames_min': float((phM[m] / 360 * Ts[m]).min()), 'delta_M_frames_max': float((phM[m] / 360 * Ts[m]).max()),
                    'recordings': len({lag[j]['recording_id'] for j in np.flatnonzero(m)})})
        bins.append(row)
    PLAN.mkdir(parents=True, exist_ok=True)
    ID.write(PLAN / 'item_plan_PURE_first_FPm_2x2.csv',
             [dict(chunk_id=r['chunk_id'], augmentation_index=r['augmentation_index'], recording_id=r['recording_id'],
                   target_HR=r['target_HR'], tau=int(r['ops2_tau_rec']), T_star_frames=float(Ts[j]), phi_lag_deg=float(phL[j]),
                   mu_b_deg=float(mu[j]), phi_D_deg=float(phD[j]), delay_pc=float(D_), delay_lag=float(delay['(ii-lag)'][j]),
                   delay_M=float(delay['(ii-M)'][j]), delay_D=float(delay['(ii-D)'][j])) for j, r in enumerate(lag)])
    ID.write(OUT / 'pure2x2_bands.csv', bands)
    ID.write(OUT / 'pure2x2_bins5.csv', bins)
    ID.write(OUT / 'pure2x2_checks.csv', checks)
    ID.write(OUT / 'pure2x2_pool_time_sources.csv', pool_times())
    print('items', N, 'recordings', len({r['recording_id'] for r in lag}), 'checks', len(checks), 'failed', sum(not c['passed'] for c in checks))
    for c in checks:
        print(('ok    ' if c['passed'] else 'FAILED'), c['check'], c['value'])
    for r in bands:
        print(r['arm'], r['targets'], r['items'], f"{r['mean_abs_phase_deg']:.1f} / {r['resultant_length']:.2f} / {r['circular_mean_deg']:.1f}")


if __name__ == '__main__':
    main()
