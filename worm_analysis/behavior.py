"""Freely moving behavior: reversals, pirouettes, bearing changes, run lengths.

Used for figure 2 (and the freely moving part of figure 3), and for the
dataset statistics quoted with figure 1.

Reversal annotation (stored in every freely moving file):
    reversal_start_indices[i], reversal_lengths[i]   reversal i spans frames
                                                      [start, start + length)
    reversal_groups[i]                               reversals with the same label
                                                      form one pirouette; a group of
                                                      size 1 is a single turn
The forward run between reversals i and i+1 spans [start_i + length_i, start_{i+1}).

Bearing = ``odor_angle_traj`` in degrees: the unsigned angle (0-180) between the
direction of travel (``trajectory_angle``) and the direction to the odor. For
worms without odor the end point of the trajectory is used as the "odor"
(``set_no_odor_bearing``).

Parameters (as in the paper figures):
    AVG_WINDOW_SEC = 5   bearing is averaged over this window before/after a turn;
                         converted to frames with the frame interval of the first
                         worm in the dataset list (``avg_window_frames``)
    MAX_TIME_GAP = 2 s   events spanning a gap in the recording longer than this
                         are skipped
"""
import numpy as np
import pandas as pd
import scipy.interpolate as sintp
from scipy.optimize import curve_fit

AVG_WINDOW_SEC = 5
MAX_TIME_GAP = 2.0
ODOR_STIMULI = ('DA2', 'IAA1')

# forward-run duration fit (fig. 2)
FIT_MAX_LENGTH = 100        # s, only runs up to this duration are histogrammed
FIT_N_BINS = 51             # number of bin edges
FIT_P0 = [0.1, 10, 0.01, 70]

# circular histograms of heading (fig. 2)
N_HEADING_BINS = 8


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------
def interpolate_array(array, time, fill_value=np.nan):
    """Linear interpolation over NaNs of a 1-D array (no extrapolation)."""
    finite = np.isfinite(array)
    if finite.sum() == 0:
        return array
    return sintp.interp1d(time[finite], array[finite], axis=0, fill_value=fill_value,
                          bounds_error=False)(time)


def get_odor_angle(positions, relative_angle, abs=True):
    """Angle between ``relative_angle`` and the direction from the worm to the origin (odor)."""
    radial_ang = np.arctan2(-positions[:, 1], -positions[:, 0])
    ang_diff = radial_ang - relative_angle
    ang_diff = np.where(ang_diff > np.pi, ang_diff - 2 * np.pi, ang_diff)
    ang_diff = np.where(ang_diff < -np.pi, ang_diff + 2 * np.pi, ang_diff)
    return np.abs(ang_diff) if abs else ang_diff


def set_no_odor_bearing(worm):
    """For a worm without odor, set ``odor_angle_traj`` relative to the trajectory end point.

    The positions are shifted so that the last finite position is the origin
    (``worm.positions`` is replaced by the shifted copy), then the bearing is
    computed as for odor worms.
    """
    end_position = worm.positions[-1]
    i = -2
    while ~np.isfinite(end_position[0]):
        end_position = worm.positions[i]
        i -= 1
        if i == 0:
            break
    worm.positions = worm.positions - end_position
    worm.odor_angle_traj = interpolate_array(get_odor_angle(worm.positions, worm.trajectory_angle),
                                             worm.time)
    return worm


def avg_window_frames(first_worm, window_sec=AVG_WINDOW_SEC):
    """Bearing averaging window in frames, from the frame interval of the first worm."""
    dt = np.mean(np.diff(first_worm.time))
    return int(window_sec / dt)


# ---------------------------------------------------------------------------
# Turn classification
# ---------------------------------------------------------------------------
def get_turn_types(worm):
    """Label every reversal of a worm.

    'single' (or 'single_guess' if it is the first/last reversal of the recording),
    'pirouette_first', 'pirouette_<j>' (j-th reversal of a pirouette),
    'pirouette_last_<j>' (last reversal; the pirouette has j+1 reversals), or
    'pirouette_unknown' / 'pirouette_last' for pirouettes cut by the recording edges.
    """
    unique_groups = np.unique(worm.reversal_groups)
    turn_types = [''] * len(worm.reversal_groups)
    for group in unique_groups:
        group_indices = np.where(np.array(worm.reversal_groups) == group)[0]
        if len(group_indices) == 1:
            gi = group_indices[0]
            turn_types[gi] = 'single'
            if gi == 0 or gi == len(worm.reversal_groups) - 1:
                turn_types[gi] = 'single_guess'
        else:
            group_indices = np.sort(group_indices)
            if 0 in group_indices:
                for i in group_indices:
                    turn_types[i] = 'pirouette_unknown'
                turn_types[group_indices[-1]] = 'pirouette_last'
            else:
                for j, i in enumerate(group_indices):
                    if j == 0:
                        turn_types[i] = 'pirouette_first'
                    elif j == len(group_indices) - 1:
                        if i == len(worm.reversal_groups) - 1:
                            turn_types[i] = 'pirouette_unknown'
                        else:
                            turn_types[i] = f'pirouette_last_{j}'
                    else:
                        turn_types[i] = f'pirouette_{j}'
    return turn_types


def pirouette_lengths(turn_types):
    """Number of reversals of every complete pirouette (from 'pirouette_last_<j>' labels)."""
    return [int(t.split('_')[-1]) + 1 for t in turn_types if 'pirouette_last_' in t]


def turn_counts(turn_types):
    """(# single turns, # reversals in pirouettes, # complete pirouettes) of one worm."""
    return (sum(1 for t in turn_types if t.startswith('single')),
            sum(1 for t in turn_types if t.startswith('pirouette')),
            sum(1 for t in turn_types if t.startswith('pirouette_last_')))


# ---------------------------------------------------------------------------
# Bearing before / after turns and along forward runs
# ---------------------------------------------------------------------------
def _gap_too_long(time, a, b, max_gap=MAX_TIME_GAP):
    return np.max(np.diff(time[a:b])) > max_gap


def reversal_bearings(worm, window):
    """Mean bearing (deg) in ``window`` frames before and after each reversal.

    One row per usable reversal with columns before, after, type ('single',
    'first', 'middle', 'last', or 'unknown' for pirouette members at the
    recording edges), group_size, and group_at_edge (the pirouette contains the
    first or last reversal of the recording).
    """
    groups = np.array(worm.reversal_groups)
    bearing = np.array(worm.odor_angle_traj) / np.pi * 180
    time = np.array(worm.time)
    rows = []
    for group in np.unique(groups):
        members = np.where(groups == group)[0]
        size = len(members)
        at_edge = members[0] == 0 or members[-1] == len(groups) - 1
        for j, rev_idx in enumerate(members):
            start = worm.reversal_start_indices[rev_idx]
            end = start + worm.reversal_lengths[rev_idx]
            if start < window or end + window > len(bearing):
                continue
            if _gap_too_long(time, start - window, end + window):
                continue
            before = np.nanmean(bearing[start - window:start])
            after = np.nanmean(bearing[end:end + window])
            if not (np.isfinite(before) and np.isfinite(after)):
                continue
            if size == 1:
                label = 'single'
            elif j == 0:
                label = 'unknown' if rev_idx == 0 else 'first'
            elif j == size - 1:
                label = 'unknown' if rev_idx == len(groups) - 1 else 'last'
            else:
                label = 'middle'
            rows.append(dict(before=before, after=after, type=label, group_size=size,
                             group_at_edge=at_edge))
    return rows


def pirouette_bearings(worm, window):
    """Mean bearing (deg) before the first and after the last reversal of every turn.

    One row per pirouette ('pirouette') or single turn ('single'); pirouettes
    that touch the recording edges are skipped.
    """
    groups = np.array(worm.reversal_groups)
    bearing = np.array(worm.odor_angle_traj) / np.pi * 180
    time = np.array(worm.time)
    rows = []
    for group in np.unique(groups):
        members = np.where(groups == group)[0]
        size = len(members)
        first, last = members[0], members[-1]
        first_start = worm.reversal_start_indices[first]
        last_end = worm.reversal_start_indices[last] + worm.reversal_lengths[last]
        if first_start < window or last_end + window > len(bearing):
            continue
        if _gap_too_long(time, first_start - window, last_end + window):
            continue
        if size > 1 and (first == 0 or last == len(groups) - 1):
            continue
        before = np.nanmean(bearing[first_start - window:first_start])
        after = np.nanmean(bearing[last_end:last_end + window])
        if np.isfinite(before) and np.isfinite(after):
            rows.append(dict(before=before, after=after,
                             type='pirouette' if size > 1 else 'single', size=size))
    return rows


def forward_run_bearings(worm, window, max_gap=MAX_TIME_GAP):
    """Bearing (deg) at the start and end of forward runs between two turns.

    Only runs between reversals of different turns (not inside pirouettes),
    at least 2*window frames long and without recording gaps. Also returns
    the path length (mm) of the run.
    """
    starts = np.array(worm.reversal_start_indices)
    lengths = np.array(worm.reversal_lengths)
    groups = np.array(worm.reversal_groups)
    bearing = np.array(worm.odor_angle_traj) / np.pi * 180
    time = np.array(worm.time)
    positions = np.array(worm.positions)
    rows = []
    for i in range(len(starts) - 1):
        if groups[i] == groups[i + 1]:
            continue
        fw_start = starts[i] + lengths[i]
        fw_end = starts[i + 1]
        if fw_end - fw_start < 2 * window:
            continue
        if np.any(np.diff(time[fw_start:fw_end]) > max_gap):
            continue
        b_start = np.nanmean(bearing[fw_start:fw_start + window])
        b_end = np.nanmean(bearing[fw_end - window:fw_end])
        if not (np.isfinite(b_start) and np.isfinite(b_end)):
            continue
        diffs = np.diff(positions[fw_start:fw_end], axis=0)
        rows.append(dict(before=b_start, after=b_end,
                         distance=np.nansum(np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2))))
    return rows


def quadrant_stats(before, after):
    """Fraction of events ending toward (<90 deg) / away from the odor, split by the starting bearing."""
    toward, away = before < 90, before >= 90
    out = {'n (θ_i < 90)': int(np.sum(toward))}
    out['P(θ_f < 90 | θ_i < 90)'] = np.mean(after[toward] < 90) if toward.any() else np.nan
    out['P(θ_f > 90 | θ_i < 90)'] = np.mean(after[toward] >= 90) if toward.any() else np.nan
    out['n (θ_i > 90)'] = int(np.sum(away))
    out['P(θ_f < 90 | θ_i > 90)'] = np.mean(after[away] < 90) if away.any() else np.nan
    out['P(θ_f > 90 | θ_i > 90)'] = np.mean(after[away] >= 90) if away.any() else np.nan
    return out


def turn_count_category(n):
    """Pirouette size category used to color the bearing scatter plots."""
    return '2-3' if n <= 3 else ('4-6' if n <= 6 else '7+')


# ---------------------------------------------------------------------------
# Forward / backward segments
# ---------------------------------------------------------------------------
def cumulative_distance(positions):
    """Cumulative path length (mm); NaN positions propagate (np.cumsum)."""
    d = np.sqrt(np.sum(np.diff(positions, axis=0) ** 2, axis=1))
    return np.cumsum(np.concatenate([[0], d]))


def speed_p95(worm):
    """95th percentile of the signed center-of-mass speed (for speed normalisation)."""
    cm_speed = np.array(worm.cm_speed)
    return np.percentile(cm_speed[np.isfinite(cm_speed)], 95)


def segments(worm, max_gap=MAX_TIME_GAP):
    """Forward runs and reversals of one worm.

    Forward segment i: frames [start_i + len_i, start_{i+1}], skipped if negative
    or if the recording has a gap > max_gap inside it; 'pirouette' if reversals i
    and i+1 belong to the same pirouette. Backward segments: reversals 1..n-2
    (the first and last reversal are excluded), skipped on gaps; 'pirouette' if
    the reversal belongs to a pirouette. ``frames`` is the duration in frames,
    ``distance`` the path length (mm), ``in_bounds`` whether the segment end is
    inside the recording (required for the distance analysis).
    """
    time = np.asarray(worm.time)
    starts, lens, groups = worm.reversal_start_indices, worm.reversal_lengths, worm.reversal_groups
    unique_groups, counts = np.unique(groups, return_counts=True)
    pirouette_groups = set(unique_groups[counts > 1])
    cum_dist = cumulative_distance(worm.positions)
    rows = []

    def add(direction, a, b, pirouette):
        in_bounds = b < len(cum_dist)
        rows.append(dict(direction=direction, frames=b - a, pirouette=pirouette, in_bounds=in_bounds,
                         distance=cum_dist[b] - cum_dist[a] if in_bounds else np.nan))

    for i in range(len(starts) - 1):
        a, b = starts[i] + lens[i], starts[i + 1]
        if b < a or np.max(np.diff(time[a:b + 1]), initial=0) > max_gap:
            continue
        add('forward', a, b, groups[i] == groups[i + 1])
    for i in range(1, len(lens) - 1):
        a, b = starts[i], starts[i] + lens[i]
        if b < a or np.max(np.diff(time[a:b + 1]), initial=0) > max_gap:
            continue
        add('backward', a, b, groups[i] in pirouette_groups)
    return rows


def double_exp(x, a1, tau1, a2, tau2):
    return a1 * np.exp(-x / tau1) + a2 * np.exp(-x / tau2)


def fit_double_exponential(lengths, max_length=FIT_MAX_LENGTH, n_bins=FIT_N_BINS, p0=FIT_P0):
    """Fit a1*exp(-x/tau1) + a2*exp(-x/tau2) to the duration histogram, in log space.

    Histogram: bins from min(lengths) to max_length, density, runs <= max_length.
    Returns dict(a1, tau1, a2, tau2, r2_log, n_used, bin_width, bin_centers, hist).
    """
    lengths = np.asarray(lengths)
    bins = np.linspace(np.min(lengths), max_length, n_bins)
    hist, edges = np.histogram(lengths[lengths <= max_length], bins=bins, density=True)
    centers = (edges[:-1] + edges[1:]) / 2
    mask = hist > 0
    log_model = lambda x, a1, tau1, a2, tau2: np.log(double_exp(x, a1, tau1, a2, tau2))
    popt, _ = curve_fit(log_model, centers[mask], np.log(hist[mask]), p0=p0, maxfev=10000)
    log_hist = np.log(hist[mask])
    log_fit = np.log(double_exp(centers[mask], *popt))
    r2 = 1 - np.sum((log_hist - log_fit) ** 2) / np.sum((log_hist - np.mean(log_hist)) ** 2)
    a1, tau1, a2, tau2 = popt
    return dict(a1=a1, tau1=tau1, a2=a2, tau2=tau2, r2_log=r2,
                n_used=int(np.sum(lengths <= max_length)), bin_width=edges[1] - edges[0],
                bin_centers=centers, hist=hist)


# ---------------------------------------------------------------------------
# Heading distributions (circular histograms)
# ---------------------------------------------------------------------------
def heading_bin_edges(n_bins=N_HEADING_BINS):
    """Bin edges centred on 0, ±45, ... deg (first edge at -pi/n_bins)."""
    width = 2 * np.pi / n_bins
    return np.array([-np.pi / n_bins + i * width for i in range(n_bins)])


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def circular_hist_counts(x, bin_edges):
    """Counts per (wrapping) bin, and the area-proportional radius sqrt(count/N/pi).

    N is the number of samples passed (NaN samples count in N but in no bin).
    """
    x = wrap(x)
    bin_edges = wrap(bin_edges)
    n_bins = len(bin_edges)
    counts = np.zeros(n_bins)
    for i in range(n_bins):
        start, end = bin_edges[i], bin_edges[(i + 1) % n_bins]
        mask = ((x >= start) & (x < end)) if start < end else ((x >= start) | (x < end))
        counts[i] = np.sum(mask)
    return counts, (counts / x.size / np.pi) ** 0.5


def heading_samples(worm):
    """Heading samples (rad) of one worm for the circular histograms.

    Returns a dict of arrays (only valid frames):
      'traj_to_odor'   signed angle between direction of travel and direction to odor
      'traj_vs_start'  direction of travel relative to the initial direction to the odor
      'traj'           raw direction of travel (no-odor controls)
      'head_vs_start'  head direction (wormang + headang) relative to the initial
                       direction to the odor
      'head'           raw head direction (no-odor controls)
    Odor-relative entries are pre-wrapped to [-pi, pi) as in the figure code.
    """
    valid = np.isfinite(worm.trajectory_angle)
    initial = np.arctan2(-worm.positions[0, 1], -worm.positions[0, 0])
    head = (worm.wormang + worm.headang) % (2 * np.pi)
    head_valid = np.isfinite(head)
    return {
        'traj_to_odor': wrap(get_odor_angle(worm.positions, worm.trajectory_angle, abs=False)[valid]),
        'traj_vs_start': wrap((worm.trajectory_angle - initial)[valid]),
        'traj': worm.trajectory_angle[valid],
        'head_vs_start': wrap((head - initial)[head_valid]),
        'head': head[head_valid],
    }


# ---------------------------------------------------------------------------
# Odor exposure statistics (fig. 1)
# ---------------------------------------------------------------------------
def odor_exposure_summary(worm):
    """Per-worm numbers quoted with fig. 1 (odor worms only).

    odor_time_h: time since the odor drop was placed at recording start (h);
    recording_min: recording length (min); c_init / c_final / c_max_over_min:
    modelled concentration at the worm (NaNs removed for the ratio).
    """
    c = np.asarray(worm.concentration)
    c_valid = c[~np.isnan(c)]
    return dict(dataset=worm.dataset_name, stimulus=worm.stimulus,
                odor_time_h=-worm.odor_time / 3600, recording_min=np.nanmax(worm.time) / 60,
                c_init=c[0], c_final=c[-1],
                c_min=c_valid.min(), c_max=c_valid.max(),
                c_max_over_min=(c_valid.max() / c_valid.min()
                                if len(c_valid) and c_valid.min() != 0 else np.nan))


def events_table(rows, worm, **extra):
    """Rows of one worm as a DataFrame with worm / stimulus columns."""
    df = pd.DataFrame(rows)
    df.insert(0, 'stimulus', worm.stimulus)
    df.insert(0, 'worm', worm.dataset_name)
    for k, v in extra.items():
        df[k] = v
    return df
