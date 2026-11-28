"""Fig. 6 - sensory neurons.

1. AWA / AWC responses to 10 s diacetyl pulses in immobilized NeuroPAL worms
   (mean +- SEM / SD over all pulses).
2. AWA adaptive-threshold model in freely moving worms: per-worm tau fit,
   mean tau per odor, R^2 with the mean tau, and correlation of AWA / AWC with
   C_ADT = C - T_tau.

Outputs (results/fig6_sensory/):
    pulse_responses_NeuroPAL_<neuron>.csv   time, mean, sd, sem, n_valid
    cadt_per_worm.csv                       per-worm fit and correlation values
    cadt_mean_tau.csv                       mean tau per odor (frames and s)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from worm_analysis import config, sensory
from worm_analysis.data import iter_freely_moving, load_neuropal_worms


def save_pulse_responses(worms, strain, match_lr):
    for neuron in sensory.PULSE_NEURONS:
        traces, times, n_worms = sensory.get_triggered_activity(worms, neuron, match_lr=match_lr)
        print(f'{strain} {neuron}: {n_worms} worms, {traces.shape[0]} pulses')
        s = sensory.pulse_response_summary(traces)
        pd.DataFrame({'time': times, 'mean': s['mean'], 'sd': s['sd'], 'sem': s['sem'], 'n_valid': s['n_valid']}) \
            .to_csv(config.results_path('fig6_sensory', f'pulse_responses_{strain}_{neuron}.csv'), index=False)


def main():
    print('=== Pulse responses (NeuroPAL) ===')
    save_pulse_responses(load_neuropal_worms(), 'NeuroPAL', match_lr=True)

    print('\n=== AWA adaptive-threshold model ===')
    worms = [w for w in iter_freely_moving(stimuli=sensory.CADT_STIMULI) if sensory.awa_eligible(w)]
    worm_info, mean_tau = sensory.run_cadt_analysis(worms)
    del worms
    df = pd.DataFrame(worm_info)
    df['tau_s'] = df['tau'] / sensory.FS
    for _, r in df.iterrows():
        print(f"{r.dataset_name} ({r.stimulus}): tau={r.tau_s:.1f} s, R2={r.r2:.3f}, fit_ok={r.fit_ok} | "
              f"mean-tau fit: slope={r.slope:.4f}, R2={r.r2_mean_tau:.4f} | r(AWA)={r.r_awa:.3f}, r(AWC)={r.r_awc:.3f}")
    for odor, mt in mean_tau.items():
        n = int(df[(df.stimulus == odor) & df.fit_ok].shape[0])
        print(f'Mean tau {odor}: {mt / sensory.FS:.1f} s ({n} successful fits)')
    for odor in sensory.CADT_STIMULI:
        d = df[df.stimulus == odor]
        print(f"{odor}: R2 (mean tau) median {np.nanmedian(d.r2_mean_tau):.3f} (n={d.r2_mean_tau.notna().sum()}); "
              f"r(AWA) median {np.nanmedian(d.r_awa):.3f} (n={d.r_awa.notna().sum()}); "
              f"r(AWC) median {np.nanmedian(d.r_awc):.3f} (n={d.r_awc.notna().sum()})")
    for name in sensory.EXAMPLE_WORMS:
        r = df[df.dataset_name == name].iloc[0]
        print(f'Example {name}: r(AWA)={r.r_awa_example:.2f}, r(AWC)={r.r_awc_example:.2f}')
    df.to_csv(config.results_path('fig6_sensory', 'cadt_per_worm.csv'), index=False)
    pd.DataFrame({'stimulus': list(mean_tau), 'mean_tau_frames': list(mean_tau.values()),
                  'mean_tau_s': [v / sensory.FS for v in mean_tau.values()]}) \
        .to_csv(config.results_path('fig6_sensory', 'cadt_mean_tau.csv'), index=False)
    print(f'\nResults written to {os.path.join(config.RESULTS_DIR, "fig6_sensory")}')


if __name__ == '__main__':
    main()
