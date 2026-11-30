"""Fictive locomotion of immobilized worms from AVA activity (figure 3).

Data: ``load_ava_recordings()`` - AVA activity of immobilized worms receiving
six 10 s odor pulses per run, with manually proofread AVA transitions:
'p' (AVA rises: forward -> backward) and 't' (AVA falls: backward -> forward).
``forward[k]`` is the fictive state at frame k; at a transition frame it is
the state *after* the transition.

Transition rates (``transition_rates``): for each stimulus onset (transitions
to forward) or offset (transitions to backward), the event qualifies if the
worm was in the opposite state from 3 s before to 3 s after the reference
time; transitions are then counted in [ref + 3 s, ref + 8 s]. The control uses
one reference before the first pulse (22 s), so its counting window is the
5 s before the first stimulus. Rates = counts / (qualifying events * 5 s).
Bars are bootstrap means +- SD over recordings (10000 resamples, seed 42);
test vs control: Wilcoxon signed-rank test on per-recording rates.

Segment durations (``segment_durations``): time between consecutive
transitions; the first and last segment of each recording are excluded.
"""
import numpy as np
from scipy import stats

TARGET_STIMULUS = '10^-5 diacetyl'
STIMULUS_TIMES = np.array([30, 70, 110, 150, 190, 230])   # pulse onsets (s)
STIMULUS_ENDS = STIMULUS_TIMES + 10                         # pulse offsets (s)
DELAY_BUFFER = 3            # s after the reference before counting starts
TIME_BUFFER = 5             # s counting window
STATE_CHECK_DURATION = 3    # s before the reference the state must hold
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 42
HEATMAP_PRE = STATE_CHECK_DURATION
HEATMAP_POST = 20
HEATMAP_DT = 0.5


def recordings_for_stimulus(processed, stimulus=TARGET_STIMULUS):
    """Indices of the recordings with the given stimulus, and the number of animals.

    The last two characters of a recording name are the run number.
    """
    idx = np.where(np.array(processed['stimuli']) == stimulus)[0]
    animals = np.array([processed['dataset_names'][i][:-2] for i in idx])
    return idx, len(np.unique(animals))


def is_in_state_before(times, forward, ref_time, required_forward, duration, delay):
    """True if the worm is in the required state for all frames in [ref - duration, ref + delay)."""
    mask = (times >= ref_time - duration) & (times < ref_time + delay)
    if np.sum(mask) == 0:
        return False
    return np.all(forward[mask]) if required_forward else np.all(~forward[mask])


def _transition_times(extrema_dict, times, n, transition_type):
    forward = extrema_dict['all_forward_manual'][n]
    extrema = extrema_dict['all_extrema'][n].copy()
    extrema.sort()
    is_forward = forward[extrema]
    ext_times = times[extrema]
    return ext_times[is_forward] if transition_type == 'forward' else ext_times[~is_forward]


def _reference_times(transition_type, condition):
    if condition == 'test':
        return STIMULUS_TIMES if transition_type == 'forward' else STIMULUS_ENDS
    return [STIMULUS_TIMES[0] - TIME_BUFFER - DELAY_BUFFER]


def per_recording_counts(processed, extrema_dict, indices, transition_type='forward', condition='test'):
    """Transition counts and number of qualifying reference times per recording.

    transition_type 'forward' (at stimulus onset, worm must be reversing before)
    or 'backward' (at offset, worm must be moving forward before);
    condition 'test' or 'control'.
    """
    counts, qualifying = [], []
    required_forward = transition_type == 'backward'
    for n in indices:
        forward = extrema_dict['all_forward_manual'][n]
        times = processed['times'][n]
        tt = _transition_times(extrema_dict, times, n, transition_type)
        c = q = 0
        for ref in _reference_times(transition_type, condition):
            if is_in_state_before(times, forward, ref, required_forward, STATE_CHECK_DURATION, DELAY_BUFFER):
                q += 1
                c += np.sum((tt >= ref + DELAY_BUFFER) & (tt <= ref + DELAY_BUFFER + TIME_BUFFER))
        counts.append(c)
        qualifying.append(q)
    return np.array(counts), np.array(qualifying)


def transition_rates(processed, extrema_dict, stimulus=TARGET_STIMULUS):
    """Test vs control transition rates (fig. 3).

    Returns a dict keyed by 'forward' / 'backward' with qualifying-event counts,
    bootstrap mean and SD of the rate (1/s) for test and control, the Wilcoxon
    p-value and the number of paired recordings.
    """
    indices, n_animals = recordings_for_stimulus(processed, stimulus)
    n = len(indices)
    data = {}
    for tt in ('forward', 'backward'):
        for cond in ('test', 'control'):
            counts, events = per_recording_counts(processed, extrema_dict, indices, tt, cond)
            data[tt, cond] = (counts, events * TIME_BUFFER, events)

    # bootstrap over recordings (fixed seed and order, for reproducible numbers)
    np.random.seed(BOOTSTRAP_SEED)
    order = [('forward', 'test'), ('forward', 'control'), ('backward', 'test'), ('backward', 'control')]
    boot = {k: np.empty(N_BOOTSTRAP) for k in order}
    for i in range(N_BOOTSTRAP):
        idx = np.random.choice(n, size=n, replace=True)
        for k in order:
            counts, window, _ = data[k]
            w = window[idx]
            valid = w > 0
            boot[k][i] = np.sum(counts[idx][valid]) / np.sum(w[valid]) if valid.any() else 0

    out = {'n_recordings': n, 'n_animals': n_animals}
    for tt in ('forward', 'backward'):
        (ct, wt, et), (cc, wc, ec) = data[tt, 'test'], data[tt, 'control']
        valid = (wt > 0) & (wc > 0)
        if valid.sum() >= 2:
            _, p = stats.wilcoxon(ct[valid] / wt[valid], cc[valid] / wc[valid])
        else:
            p = 1.0
        out[tt] = dict(test_events=int(et.sum()), control_events=int(ec.sum()),
                       test_mean=np.mean(boot[tt, 'test']), test_sd=np.std(boot[tt, 'test']),
                       control_mean=np.mean(boot[tt, 'control']), control_sd=np.std(boot[tt, 'control']),
                       wilcoxon_p=p, n_paired=int(valid.sum()))
    return out


def qualifying_events(processed, extrema_dict, indices, transition_type='forward', condition='test',
                      start_state=None, track_transition_type=None):
    """AVA traces around every qualifying reference time and the time to the next transition.

    Traces are linearly interpolated on ref + arange(-3, 20, 0.5) s. ``next_t``
    is the time from the reference to the first tracked transition at or after
    ref + 3 s (inf if none); events with next_t <= 8 s are the counted ones.
    start_state overrides the required prior state ('forward'/'backward');
    track_transition_type overrides which transition type is searched.
    """
    required_forward = (transition_type == 'backward') if start_state is None else (start_state == 'forward')
    track = track_transition_type or transition_type
    heatmap_t = np.arange(-HEATMAP_PRE, HEATMAP_POST, HEATMAP_DT)
    traces_out, next_t = [], []
    for n in indices:
        forward = extrema_dict['all_forward_manual'][n]
        times = processed['times'][n]
        trace = processed['traces'][n]
        tt = _transition_times(extrema_dict, times, n, track)
        for ref in _reference_times(transition_type, condition):
            if not is_in_state_before(times, forward, ref, required_forward, STATE_CHECK_DURATION, DELAY_BUFFER):
                continue
            traces_out.append(np.interp(ref + heatmap_t, times, trace))
            future = tt[tt >= ref + DELAY_BUFFER]
            next_t.append(future[0] - ref if len(future) else np.inf)
    return np.array(traces_out), np.array(next_t)


def fraction_counted(next_t):
    """(# events with a transition inside the counting window, # events)."""
    return int(np.sum(next_t <= DELAY_BUFFER + TIME_BUFFER)), len(next_t)


def segment_durations(processed, extrema_dict):
    """Forward and backward segment durations (s) per stimulus.

    Returns {stimulus: (forward_durations, backward_durations, n_recordings)}.
    """
    fwd, bwd = {}, {}
    for n in range(len(extrema_dict['all_forward_manual'])):
        forward = extrema_dict['all_forward_manual'][n]
        extrema = extrema_dict['all_extrema'][n].copy()
        extrema.sort()
        lengths = np.diff(processed['times'][n][extrema])[1:-1]
        is_fwd = forward[extrema[:-1]][1:-1]
        stim = processed['stimuli'][n]
        fwd.setdefault(stim, []).append(lengths[is_fwd])
        bwd.setdefault(stim, []).append(lengths[~is_fwd])
    return {s: (np.concatenate(fwd[s]), np.concatenate(bwd[s]), len(fwd[s])) for s in fwd}
