"""Preprocessing from raw fluorescence to the released traces.

Freely moving (two channels, red = activity-independent, green = GCaMP):
    raw_traces / background  ->  debleach  ->  remove outliers  ->  interpolate NaNs
    [->  Savitzky-Golay filter]  ->  TMAC (or green / red)  ->  remove first PC
    = ``traces`` (2, T, N) and ``activity`` (T, N)

Immobilized (one channel per run):
    raw_traces[r]  ->  debleach  [->  remove outliers  ->  interpolate  ->  filter]
    ->  z-score per run (mean / std computed away from the first and last 10 s)
    = ``traces[r]`` (T_r, N)

The defaults (``FREELY_MOVING_DEFAULTS``, ``IMMOBILIZED_DEFAULTS``) are the
settings used for the released data and the paper; each run's settings are
stored in the files' ``analysis_params``. The functions reproduce the lab's
original code step for step, including its edge cases (noted in the
docstrings), so that the defaults give back the released traces.

Edge padding (freely moving): many neurons are first tracked a few frames
after the recording starts or last tracked a few frames before it ends. The
released traces fill these stretches with 0 (see ``interpolate``), and TMAC and
the first-PC removal then give them ordinary-looking activity values. With
``fix_edge_padding=True`` each neuron is instead padded with its own first /
last value while TMAC runs, and the padded stretches are set to NaN in
``traces`` and ``activity``.
"""
import numpy as np
import scipy.interpolate as sintp
import scipy.optimize as sopt
import scipy.signal as ssig

FREELY_MOVING_DEFAULTS = {
    'remove_background': True,
    'debleach': True,
    'remove_outliers_traces': True,
    'interpolate_traces': True,
    'fill_value_traces': 'bounds',
    'filter_traces': False,
    'filter_window_traces': 11,
    'tmac': True,
    'remove_first_pc_traces': True,
    'fix_edge_padding': False,
}

IMMOBILIZED_DEFAULTS = {
    'debleach': True,
    'remove_outliers_traces': False,
    'interpolate_traces': False,
    'filter_traces': False,
    'filter_window_traces': 11,
    'zscore_buffer_seconds': 10,
}

OUTLIER_WINDOW = 50       # samples on each side
OUTLIER_THRESHOLD = 1.5   # in units of the trace's standard deviation


def _expfn(x, a, b, c):
    return a * np.exp(b * x) + c


def debleach_params(x, time, maxfev=None):
    """Fit the bleaching curve a*exp(b*t) + c to one column; returns (a, b, c).

    If the fit fails, grows (b > 0) or is negative (a < 0), the curve is the
    column's mean (a = b = 0). ``maxfev`` is passed to ``scipy.optimize.curve_fit``
    (scipy's default when None).
    """
    valid = ~np.isnan(x)
    mean = np.mean(x[valid])
    kwargs = {} if maxfev is None else {'maxfev': maxfev}
    try:
        p = sopt.curve_fit(_expfn, time[valid], x[valid], p0=(1, -0.01, mean), **kwargs)[0]
        if p[1] > 0 or p[0] < 0:
            p = np.array([0., 0., mean])
    except Exception:
        p = np.array([0., 0., mean])
    return p


def fit_bleaching(traces, time, maxfev=None):
    """Bleaching-curve parameters (N, 3) for each column of traces (T, N); NaN for columns without data."""
    params = np.full((traces.shape[1], 3), np.nan)
    for n in range(traces.shape[1]):
        if np.any(~np.isnan(traces[:, n])):
            params[n] = debleach_params(traces[:, n], time, maxfev)
    return params


def debleach(traces, time, params=None, maxfev=None):
    """Divide each column (T, N) by its bleaching curve a*exp(b*t) + c.

    ``params`` (N, 3) are the curves to use, e.g. the ``bleach_params`` stored
    with the released data; when None they are fitted (``fit_bleaching``).
    Columns without data become 0, as in the original code.

    Refitting is not exactly reproducible across machines: for some slowly
    bleaching neurons the fit is poorly conditioned and ``curve_fit`` ends on
    slightly different curves (see preprocessing/README.md).
    """
    if params is None:
        params = fit_bleaching(traces, time, maxfev)
    out = np.zeros_like(traces)
    for n in range(traces.shape[1]):
        if not np.isnan(params[n]).any():
            out[:, n] = traces[:, n] / _expfn(time, *params[n])
    return out, params


def remove_outliers(traces, time=None, window=OUTLIER_WINDOW, threshold=OUTLIER_THRESHOLD):
    """Set to NaN samples further than threshold*std from the mean of their +-window neighbours.

    The first and last ``window`` samples are never flagged.
    """
    traces_corrected = traces.copy()
    valid = ~np.isnan(traces)
    std = np.nanstd(traces, axis=0)
    for n in range(traces.shape[1]):
        if np.any(valid[:, n]):
            rolling = np.lib.stride_tricks.sliding_window_view(traces[:, n], 2 * window + 1)
            window_mean = np.nanmean(np.concatenate([rolling[:, :window], rolling[:, window + 1:]], axis=1), axis=1)
            diff = np.abs(traces[window:-window, n] - window_mean)
            outliers = diff > threshold * std[n]
            traces_corrected[window:-window, n][outliers] = np.nan
    return traces_corrected


def interpolate(traces, time, fill_value=np.nan, per_column_bounds=False):
    """Linearly interpolate over NaNs in each column (T, N).

    ``fill_value`` sets the values before the first / after the last finite
    sample: NaN, or 'bounds' to hold the edge values. In the original code
    'bounds' is resolved from the first column that has data and then reused
    for every later column, so every later column is padded with that
    column's edge values. In the freely moving data that first column is the
    placeholder point (column 0), which is 0 after debleaching, so all neurons
    are padded with 0. This is reproduced by default (it is how the released
    traces were made); ``per_column_bounds=True`` holds each column's own
    edge values instead.
    """
    traces = np.array(traces, dtype=float)
    for n in range(traces.shape[1]):
        finite = np.isfinite(traces[:, n])
        if finite.sum() > 0:
            fv = fill_value
            if isinstance(fill_value, str) and fill_value == 'bounds':
                idx = np.where(finite)[0]
                fv = (traces[idx[0], n], traces[idx[-1], n])
                if not per_column_bounds:
                    fill_value = fv
            traces[:, n] = sintp.interp1d(time[finite], traces[finite, n], axis=0,
                                          fill_value=fv, bounds_error=False)(time)
    return traces


def filter_traces(traces, time, window=11, order=1, fill_value='extrapolate'):
    """Linearly interpolate NaNs, then Savitzky-Golay filter each column. All-NaN columns are unchanged."""
    smooth = np.zeros(traces.shape)
    for n in range(traces.shape[1]):
        valid = ~np.isnan(traces[:, n])
        if np.sum(valid) > 0:
            interp = sintp.interp1d(time[valid], traces[valid, n], axis=0, fill_value=fill_value)(time)
            smooth[:, n] = ssig.savgol_filter(interp, window, order)
        else:
            smooth[:, n] = traces[:, n]
    return smooth


def tmac_activity(red, green):
    """Two-channel motion artifact correction (Creamer et al. 2022); returns the inferred activity (T, N)."""
    try:
        from tmac.models import tmac_ac
    except ImportError as e:
        raise ImportError('TMAC is needed for tmac=True: pip install torch '
                          'git+https://github.com/Nondairy-Creamer/tmac.git') from e
    return tmac_ac(red, green)['a']


def remove_first_pc(activity):
    """z-score each neuron, then subtract the first principal component (T, N).

    NaNs are filled with the column mean before the PCA; all-NaN columns are kept as they are.
    """
    from sklearn.decomposition import PCA
    out = np.asarray(activity, dtype=float).copy()
    valid = np.any(np.isfinite(out), axis=0)
    X = out[:, valid]
    col_means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    if inds[0].size:
        X[inds] = np.take(col_means, inds[1])
    std = X.std(axis=0, ddof=1)
    std[std == 0] = 1.0
    Xz = (X - X.mean(axis=0)) / std
    pca = PCA(n_components=1, svd_solver='full', random_state=0)
    scores = pca.fit_transform(Xz)
    out[:, valid] = Xz - scores @ pca.components_
    return out


def zscore_run(trace, time, buffer_seconds=10, extra_samples=0):
    """z-score using the mean / std computed without the first and last ``buffer_seconds``."""
    buffer = int(buffer_seconds / (time[1] - time[0])) + extra_samples
    return (trace - np.nanmean(trace[buffer:-buffer], axis=0)) / np.nanstd(trace[buffer:-buffer], axis=0)


def _edge_mask(x):
    """True before the first and after the last finite sample of each column (T, N)."""
    finite = np.isfinite(x)
    started = np.cumsum(finite, axis=0) > 0
    not_ended = np.cumsum(finite[::-1], axis=0)[::-1] > 0
    return ~(started & not_ended) & finite.any(axis=0)


def preprocess_freely_moving(raw_traces, background, time, params=None, bleach_params=None, maxfev=None):
    """One freely moving worm. raw_traces, background: (2, T, N).

    ``bleach_params`` (2, N, 3): bleaching curves to use (the released ones are
    stored in the data files); refitted when None.
    ``params['fix_edge_padding']``: see the module docstring.
    Returns (traces (2, T, N), activity (T, N), settings used, bleach_params used or None).
    """
    p = dict(FREELY_MOVING_DEFAULTS, **(params or {}))
    traces = np.array(raw_traces, dtype=float)
    if p['remove_background']:
        traces = traces / background
    channels = [traces[0], traces[1]]
    used_bleach = None
    if p['debleach']:
        out = [debleach(c, time, None if bleach_params is None else bleach_params[i], maxfev)
               for i, c in enumerate(channels)]
        channels = [o[0] for o in out]
        used_bleach = np.stack([o[1] for o in out])
    if p['remove_outliers_traces']:
        channels = [remove_outliers(c, time) for c in channels]
    fix = p['fix_edge_padding']
    edges = np.stack([_edge_mask(c) for c in channels])          # untracked start / end, per channel
    if p['interpolate_traces']:
        fill = 'bounds' if fix else p['fill_value_traces']
        channels = [interpolate(c, time, fill, per_column_bounds=fix) for c in channels]
    if p['filter_traces']:
        channels = [filter_traces(c, time, p['filter_window_traces']) for c in channels]
    traces = np.stack(channels)
    if p['tmac']:
        if not np.all(np.isfinite(traces[:, :, np.isfinite(traces).any(axis=(0, 1))])):
            raise ValueError('TMAC needs traces without NaNs: keep interpolation on with --fill-value bounds')
        activity = tmac_activity(traces[0], traces[1])
    else:
        activity = traces[1] / traces[0]
    if fix:
        traces[edges] = np.nan
        activity[edges.any(axis=0)] = np.nan
    if p['remove_first_pc_traces']:
        activity = remove_first_pc(activity)
        if fix:
            activity[edges.any(axis=0)] = np.nan
    return traces, activity, p, used_bleach


def preprocess_immobilized_run(raw, time, params=None, bleach_params=None, maxfev=None):
    """One run of an immobilized worm. raw: (T, N); ``bleach_params`` (N, 3) or None to refit.

    Returns (traces (T, N), settings used, bleach_params used or None).
    """
    p = dict(IMMOBILIZED_DEFAULTS, **(params or {}))
    x = np.array(raw, dtype=float)
    used_bleach = None
    if p['debleach']:
        x, used_bleach = debleach(x, time, bleach_params, maxfev)
    if p['remove_outliers_traces']:
        x = remove_outliers(x, time)
    if p['interpolate_traces']:
        x = interpolate(x, time)
    if p['filter_traces']:
        x = filter_traces(x, time, p['filter_window_traces'])
    extra = p['filter_window_traces'] // 2 if p['filter_traces'] else 0
    x = zscore_run(x, time, p['zscore_buffer_seconds'], extra)
    return x, p, used_bleach
