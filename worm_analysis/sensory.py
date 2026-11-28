"""Sensory neuron analyses (fig. 6 and its ADS1046 supplement).

Pulse responses (immobilized worms, 10 s pulses of 1e-5 diacetyl)
    get_triggered_activity     stimulus-onset triggered traces of one neuron, pooled
                               over all pulses of all runs of all worms. Traces are the
                               stored (debleached, per-run z-scored) traces; no baseline
                               subtraction. NeuroPAL: L/R columns averaged, proofread
                               rejections (flag -1) excluded. ADS1046: exact name only.
    pulse_response_summary     mean, SD and SEM across pulses.

AWA adaptive-threshold model (freely moving worms in odor gradients)
    C_ADT(t) = C(t) - T_tau(t), where T_tau is an exponentially weighted history of
    the modelled odor concentration C (threshold_function).
    fit_awa_tau                per worm: tau (frames) maximising the R^2 of a linear fit
                               (slope >= 0) of low-pass filtered AWA activity on C_ADT.
    mean_tau_by_odor           mean tau over successful fits, per odor.
    r2_with_mean_tau           R^2 of the same linear fit with the odor's mean tau.
    cadt_correlation           Pearson r between C_ADT and smoothed AWA (or AWC) activity.
    run_cadt_analysis          the whole pipeline as in the figure.

Times in the C_ADT model are in frames; tau in seconds = tau / FS.
"""
import numpy as np
import scipy.interpolate as sintp
from scipy import signal
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize, minimize_scalar

from .preprocessing import remove_outliers

# --- pulse responses --------------------------------------------------------
PULSE_NEURONS = ['AWA', 'AWC']
T_BEFORE = 5         # s before pulse onset
T_AFTER = 30         # s after pulse onset
STIMULUS_DURATION = 10  # s (for reference: pulses are 10 s long)

# --- C_ADT model ------------------------------------------------------------
AWA_LABEL = 'a13'    # AWA atlas label
AWC_LABEL = 'a77'    # AWC atlas label
CADT_STIMULI = ('IAA1', 'DA2')
LOW_CUTOFF = 0.07    # Hz, 4th-order Butterworth low-pass (causal, sosfilt)
FS = 5               # Hz, nominal frame rate used by the filter and tau conversion
WINDOW_SIZE = 500    # frames, length of the exponential history kernel
TRIM = 100           # frames trimmed at each end for the fit
EXCLUDE_HISTORY = 350  # further frames excluded from the start of the fit
TAU_BOUNDS = (10, 350)  # frames
FIT_OK_MAX_TAU = 349   # frames; fits at the upper bound count as failed
MIN_SAMPLES = 300
SMOOTH_WINDOW = 11   # frames, boxcar used for the C_ADT correlations
DA2_MAX_TAU_S = 100  # DA2 taus above this (s) are excluded from the mean
EXAMPLE_WORMS = ['2023_11_08_1', '2023_12_11_6']


# =============================================================================
# Pulse responses
# =============================================================================
def get_triggered_activity(worms, neuron_id, trigger_type='stimulus_starts',
                           T_before=T_BEFORE, T_after=T_AFTER, match_lr=True):
    """Stimulus-triggered traces of ``neuron_id``, interpolated to a common time axis.

    match_lr: NeuroPAL naming ('AWA' also matches 'AWAL'/'AWAR', averaged);
    False for ADS1046 (exact names). The time axis uses the mean frame interval
    of the given worms. Returns (traces [n_pulses, n_times], times, n_worms).
    """
    all_dts = [np.median(np.diff(t)) for w in worms for t in w.times]
    avg_dt = np.mean(all_dts)
    n_before = int(np.round(T_before / avg_dt))
    n_after = int(np.round(T_after / avg_dt))
    common_times = np.arange(-n_before, n_after) * avg_dt

    triggered, contributing = [], set()
    for worm in worms:
        idx = []
        for i, name in enumerate(worm.neuron_names):
            if name == neuron_id or (match_lr and name in [neuron_id + 'L', neuron_id + 'R']):
                if worm.proofread_flags is not None and worm.proofread_flags[i] == -1:
                    continue
                idx.append(i)
        if not idx:
            continue
        trigger_sets = {'stimulus_starts': worm.stimulus_starts_indices,
                        'stimulus_ends': worm.stimulus_ends_indices}[trigger_type]
        for r in range(worm.n_runs):
            time, triggers = worm.times[r], np.array(trigger_sets[r])
            if len(triggers) == 0:
                continue
            trace = np.nanmean(worm.traces[r][:, idx], axis=1)
            if np.sum(np.isnan(trace)) > 0.5 * len(trace):
                continue
            valid = ~np.isnan(trace)
            if np.sum(valid) < 2:
                continue
            f = sintp.interp1d(time[valid], trace[valid], kind='linear', bounds_error=False, fill_value=np.nan)
            for t in triggers:
                triggered.append(f(time[t] + common_times))
                contributing.add(worm.dataset_name)
    triggered = np.stack(triggered) if triggered else np.empty((0, len(common_times)))
    return triggered, common_times, len(contributing)


def pulse_response_summary(traces):
    """Mean, SD (ddof=0) and SEM (SD / sqrt(n valid)) across pulses."""
    mean = np.nanmean(traces, axis=0)
    sd = np.nanstd(traces, axis=0)
    n_valid = np.sum(~np.isnan(traces), axis=0)
    return {'mean': mean, 'sd': sd, 'sem': sd / np.sqrt(np.maximum(n_valid, 1)), 'n_valid': n_valid}


# =============================================================================
# C_ADT model
# =============================================================================
def threshold_function(signal_input, tau, N=WINDOW_SIZE):
    """Adaptive threshold: causal exponential (time constant tau, frames) history of the signal.

    The first N samples use the renormalised partial kernel; every sample adds
    signal[t-N+1]*exp(-N/tau) (or signal[0]*exp(-i/tau)) as an estimate of the
    threshold before the kernel window.
    """
    if len(signal_input) < N:
        raise ValueError(f'Signal length must be >= N ({len(signal_input)} < {N})')
    w = np.exp(-np.arange(N) / tau) / tau
    full = np.zeros_like(signal_input)
    full[N - 1:] = np.convolve(signal_input, w, mode='valid') + (signal_input * np.exp(-N / tau))[:-N + 1]
    for i in range(N):
        pw = w[:i + 1] / w[:i + 1].sum()
        full[i] = np.sum(signal_input[:i + 1][::-1] * pw) + signal_input[0] * np.exp(-i / tau)
    return full


def fit_positive_slope(x, y):
    """Least-squares line y = slope*x + intercept with slope >= 0."""
    slope, intercept = np.polyfit(x, y, 1)
    if slope >= 0:
        return slope, intercept
    res = minimize(lambda p: np.sum((y - (p[0] * x + p[1])) ** 2), x0=[0.0, np.mean(y)],
                   bounds=[(0, None), (None, None)], method='L-BFGS-B')
    return res.x[0], res.x[1]


def _r2_positive_slope(x, y):
    slope, intercept = fit_positive_slope(x, y)
    ss_res = np.sum((y - (slope * x + intercept)) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return slope, intercept, (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


def objective_function(tau, conc_full, awa_low_trimmed, trim=TRIM, exclude_history=EXCLUDE_HISTORY):
    """-R^2 of the positive-slope fit of AWA on C_ADT (all points used)."""
    thr = threshold_function(conc_full, tau)
    conc_diff = conc_full[trim:-trim] - thr[trim:-trim]
    if 0 < exclude_history < len(conc_diff):
        x, y = conc_diff[exclude_history:], awa_low_trimmed[exclude_history:]
    else:
        x, y = conc_diff, awa_low_trimmed
    if len(x) < 2:
        return 1e10
    slope, intercept = fit_positive_slope(x, y)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return 1e10
    return -(1 - np.sum((y - (slope * x + intercept)) ** 2) / ss_tot)


def _interp_index(x):
    """Fill NaNs by interpolation over the frame index (np.interp; edges held)."""
    valid = ~np.isnan(x)
    return np.interp(np.arange(len(x)), np.where(valid)[0], x[valid])


def low_filtered(x, low_cutoff=LOW_CUTOFF, fs=FS):
    """NaN-interpolate, then causal 4th-order Butterworth low-pass."""
    if np.sum(~np.isnan(x)) < 2:
        return np.full_like(x, np.nan)
    sos = signal.butter(4, low_cutoff, 'low', fs=fs, output='sos')
    return signal.sosfilt(sos, _interp_index(x))


def _awa_and_concentration(worm):
    awa = worm.activity[:, np.where(np.array(worm.neuron_names) == AWA_LABEL)[0][0]]
    return awa, _interp_index(worm.concentration)


def awa_eligible(worm):
    """AWA recorded and active, and >= MIN_SAMPLES finite AWA and concentration samples."""
    if worm.stimulus not in CADT_STIMULI:
        return False
    if AWA_LABEL not in worm.neuron_names or AWA_LABEL not in worm.active_neuron_names:
        return False
    awa = worm.activity[:, np.where(np.array(worm.neuron_names) == AWA_LABEL)[0][0]]
    conc = worm.concentration
    if len(awa) < MIN_SAMPLES or len(conc) < MIN_SAMPLES:
        return False
    return np.sum(~np.isnan(awa)) >= MIN_SAMPLES and np.sum(~np.isnan(conc)) >= MIN_SAMPLES


def fit_awa_tau(worm):
    """Fit tau for one worm. Returns dict(dataset_name, stimulus, tau, r2, fit_ok)."""
    awa, conc = _awa_and_concentration(worm)
    awa_low_trimmed = low_filtered(awa)[TRIM:-TRIM]
    res = minimize_scalar(lambda tau: objective_function(tau, conc, awa_low_trimmed),
                          bounds=TAU_BOUNDS, method='bounded')
    return {'dataset_name': worm.dataset_name, 'stimulus': worm.stimulus,
            'tau': res.x, 'r2': -res.fun, 'fit_ok': bool(res.x < FIT_OK_MAX_TAU and -res.fun > 0)}


def mean_tau_by_odor(worm_info):
    """Mean tau (frames) over successful fits; DA2 fits above DA2_MAX_TAU_S are excluded."""
    good = [i for i in worm_info if i['fit_ok']]
    tau_iaa = np.array([i['tau'] for i in good if i['stimulus'] == 'IAA1']) / FS
    tau_da = np.array([i['tau'] for i in good if i['stimulus'] == 'DA2']) / FS
    tau_da = tau_da[tau_da <= DA2_MAX_TAU_S]
    return {'IAA1': np.mean(tau_iaa) * FS if len(tau_iaa) else np.nan,
            'DA2': np.mean(tau_da) * FS if len(tau_da) else np.nan}


def r2_with_mean_tau(worm, tau):
    """Slope, intercept and R^2 of the positive-slope fit with a fixed tau (frames)."""
    awa, conc = _awa_and_concentration(worm)
    awa_fit = low_filtered(awa)[TRIM:-TRIM][EXCLUDE_HISTORY:]
    conc_diff = (conc - threshold_function(conc, tau))[TRIM:-TRIM][EXCLUDE_HISTORY:]
    return _r2_positive_slope(conc_diff, awa_fit)


def cadt(worm, tau):
    """C_ADT = C - T_tau over the whole recording (frames before int(tau) are not used)."""
    conc = _interp_index(worm.concentration)
    return conc - threshold_function(conc, tau)


def cadt_correlation(worm, tau, label=AWA_LABEL, smoothing='convolve'):
    """Pearson r between C_ADT and smoothed activity of neuron ``label`` from frame int(tau).

    smoothing='convolve': np.convolve with an 11-frame boxcar ('same', zero-padded edges),
    used for the per-worm distributions. smoothing='uniform': uniform_filter1d (reflect),
    used for the example-worm panels; for AWC those panels first remove outliers
    (window 50, threshold 1). Returns NaN if the neuron is not in the worm.
    """
    if label not in worm.neuron_names:
        return np.nan
    trace = worm.activity[:, np.where(np.array(worm.neuron_names) == label)[0][0]]
    if smoothing == 'convolve':
        smooth = np.convolve(_interp_index(trace), np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW, mode='same')
    else:
        if label == AWC_LABEL:
            trace = remove_outliers(trace[:, None], worm.time, window=50, threshold=1)[:, 0]
        smooth = uniform_filter1d(_interp_index(trace), size=SMOOTH_WINDOW)
    t0 = int(tau)
    x, y = cadt(worm, tau)[t0:], smooth[t0:]
    valid = ~np.isnan(x) & ~np.isnan(y)
    return np.corrcoef(x[valid], y[valid])[0, 1] if np.sum(valid) > 1 else np.nan


def run_cadt_analysis(worms):
    """Full C_ADT pipeline over an iterable of freely moving worms.

    Returns (worm_info, mean_tau) where worm_info has, per eligible worm:
    tau, r2, fit_ok (per-worm fit); slope, intercept, r2_mean_tau (fit with the
    odor's mean tau); r_awa, r_awc (C_ADT correlations, AWC NaN if absent); and,
    for the example worms, r_awa_example / r_awc_example.
    Worms whose tau fit raises are skipped (as in the figure).
    """
    worms = [w for w in worms if awa_eligible(w)]
    worm_info = []
    for w in worms:
        try:
            worm_info.append(fit_awa_tau(w))
        except Exception:
            continue
    mean_tau = mean_tau_by_odor(worm_info)
    by_name = {w.dataset_name: w for w in worms}
    for info in worm_info:
        w, mt = by_name[info['dataset_name']], mean_tau[info['stimulus']]
        if np.isnan(mt):
            info.update(slope=np.nan, intercept=np.nan, r2_mean_tau=np.nan, r_awa=np.nan, r_awc=np.nan)
            continue
        info['slope'], info['intercept'], info['r2_mean_tau'] = r2_with_mean_tau(w, mt)
        info['r_awa'] = cadt_correlation(w, mt, AWA_LABEL)
        info['r_awc'] = cadt_correlation(w, mt, AWC_LABEL)
        if info['dataset_name'] in EXAMPLE_WORMS:
            info['r_awa_example'] = cadt_correlation(w, mt, AWA_LABEL, smoothing='uniform')
            info['r_awc_example'] = cadt_correlation(w, mt, AWC_LABEL, smoothing='uniform')
    return worm_info, mean_tau
