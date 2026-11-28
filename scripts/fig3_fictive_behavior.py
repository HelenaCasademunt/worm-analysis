"""Figure 3: fictive locomotion (AVA activity) of immobilized worms.

Prints and saves to results/fig3_fictive_behavior/:
  transition_rates.csv       odor-evoked vs spontaneous transition rates
                             (bootstrap mean +- SD) and Wilcoxon p-values
  counted_fractions.csv      % of qualifying events followed by a transition,
                             split by the starting state
  segment_durations.csv      forward/backward segment durations, immobilized
                             (10^-5 diacetyl) and freely moving
  qualifying_events.npz      AVA traces around each qualifying event and the
                             time to the next transition (heatmap panels)

Usage: python scripts/fig3_fictive_behavior.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worm_analysis import ava_transitions as at  # noqa: E402
from worm_analysis import behavior as bh  # noqa: E402
from worm_analysis.config import results_path  # noqa: E402
from worm_analysis.data import iter_freely_moving, load_ava_recordings  # noqa: E402

OUT = 'fig3_fictive_behavior'


def main():
    processed, extrema = load_ava_recordings()

    # --- transition rates ------------------------------------------------------
    rates = at.transition_rates(processed, extrema)
    print(f"{rates['n_recordings']} recordings ({at.TARGET_STIMULUS}) from {rates['n_animals']} animals")
    rows = []
    for tt, label in (('forward', 'To forward at onset'), ('backward', 'To backward at offset')):
        r = rates[tt]
        print(f"{label}: qualifying events test={r['test_events']}, control={r['control_events']}; "
              f"rate test={r['test_mean']:.4f} ± {r['test_sd']:.4f} /s, "
              f"control={r['control_mean']:.4f} ± {r['control_sd']:.4f} /s; "
              f"Wilcoxon p = {r['wilcoxon_p']:.4f} ({r['n_paired']} paired recordings)")
        rows.append(dict(transition=label, **r))
    pd.DataFrame(rows).to_csv(results_path(OUT, 'transition_rates.csv'), index=False)

    # --- qualifying events (heatmaps) and fraction counted -------------------
    idx, _ = at.recordings_for_stimulus(processed)
    events = {
        'forward_test': at.qualifying_events(processed, extrema, idx, 'forward', 'test'),
        'backward_test': at.qualifying_events(processed, extrema, idx, 'backward', 'test'),
        'forward_control': at.qualifying_events(processed, extrema, idx, 'forward', 'control'),
        'backward_control': at.qualifying_events(processed, extrema, idx, 'backward', 'control'),
        'onset_start_forward': at.qualifying_events(processed, extrema, idx, 'forward', 'test',
                                                    start_state='forward', track_transition_type='backward'),
        'offset_start_backward': at.qualifying_events(processed, extrema, idx, 'backward', 'test',
                                                      start_state='backward', track_transition_type='forward'),
    }
    np.savez(results_path(OUT, 'qualifying_events.npz'),
             time=np.arange(-at.HEATMAP_PRE, at.HEATMAP_POST, at.HEATMAP_DT),
             **{f'{k}_traces': v[0] for k, v in events.items()},
             **{f'{k}_next_t': v[1] for k, v in events.items()})
    rows = []
    for name, key, label in (('Onset', 'onset_start_forward', 'Starting forward (tracking backward)'),
                             ('Onset', 'forward_test', 'Starting backward (tracking forward)'),
                             ('Offset', 'backward_test', 'Starting forward (tracking backward)'),
                             ('Offset', 'offset_start_backward', 'Starting backward (tracking forward)')):
        n_counted, n = at.fraction_counted(events[key][1])
        print(f'{name} - {label}: {n_counted}/{n} ({100 * n_counted / n:.1f}%) counted as transition')
        rows.append(dict(reference=name, start=label, counted=n_counted, events=n))
    pd.DataFrame(rows).to_csv(results_path(OUT, 'counted_fractions.csv'), index=False)

    # --- segment durations ------------------------------------------------------
    rows = []
    print('\nImmobilized segment durations (first/last segment per recording excluded):')
    for stim, (fwd, bwd, n_rec) in at.segment_durations(processed, extrema).items():
        print(f'  {stim} ({n_rec} recordings): {len(fwd)} forward segments, {len(bwd)} backward segments')
        rows += [dict(dataset='immobilized', stimulus=stim, direction='forward', duration_s=x) for x in fwd]
        rows += [dict(dataset='immobilized', stimulus=stim, direction='backward', duration_s=x) for x in bwd]
    for worm in iter_freely_moving():
        dt = np.mean(np.diff(worm.time))
        rows += [dict(dataset='freely moving', stimulus=worm.stimulus, direction=s['direction'],
                      duration_s=s['frames'] * dt) for s in bh.segments(worm)]
    seg = pd.DataFrame(rows)
    seg.to_csv(results_path(OUT, 'segment_durations.csv'), index=False)
    imm = seg[(seg.dataset == 'immobilized') & (seg.stimulus == at.TARGET_STIMULUS)]
    fm = seg[seg.dataset == 'freely moving']
    for label, sub in ((f'Immobilized, {at.TARGET_STIMULUS}', imm),
                       ('Freely moving, DA2+IAA1', fm[fm.stimulus.isin(['DA2', 'IAA1'])]),
                       ('Freely moving, DA2+IAA1+None', fm)):
        print(f'{label}:')
        for d in ('forward', 'backward'):
            x = sub[sub.direction == d].duration_s
            print(f'  {d}: n={len(x)}, mean={x.mean():.1f} s, std={x.std(ddof=0):.1f} s')
    return rates, events, seg


if __name__ == '__main__':
    main()
