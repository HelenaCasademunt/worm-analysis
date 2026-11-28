"""Trace processing steps that individual analyses apply on top of the released traces
(e.g. Savitzky-Golay smoothing before computing correlations).

The
preprocessing that turns ``raw_traces`` into ``traces`` / ``activity`` is in
preprocessing/ at the top of the repository.
"""
import numpy as np
import scipy.interpolate as sintp
import scipy.signal as ssig


def filter_traces(traces, time, window=11, order=1, fill_value='extrapolate'):
    """Linearly interpolate NaNs, then Savitzky-Golay filter (per column).

    Columns that are entirely NaN are returned unchanged.
    """
    smooth_traces = np.zeros(traces.shape)
    for n in range(traces.shape[1]):
        valid = ~np.isnan(traces[:, n])
        if np.sum(valid) > 0:
            interp = sintp.interp1d(time[valid], traces[valid, n], axis=0, fill_value=fill_value)(time)
            smooth_traces[:, n] = ssig.savgol_filter(interp, window, order)
        else:
            smooth_traces[:, n] = traces[:, n]
    return smooth_traces


def remove_outliers(traces, time, window=50, threshold=1.5):
    """Set to NaN points further than threshold*std from the mean of their +-window neighbours."""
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


def interp_nans(x):
    """Fill NaNs by linear interpolation (edges held constant), as np.interp does."""
    x = np.asarray(x, dtype=float)
    nans = np.isnan(x)
    if nans.any() and (~nans).any():
        x = x.copy()
        x[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(~nans), x[~nans])
    return x
