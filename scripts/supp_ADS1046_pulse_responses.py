"""Supplement - AWA / AWC pulse responses in ADS1046 immobilized worms, next to NeuroPAL.

ADS1046 neurons are matched by exact neuron ID (no L/R in this strain). Each
strain uses its own mean frame interval for the common time axis.

Outputs (results/supp_ADS1046/): pulse_responses_<strain>_<neuron>.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from worm_analysis import config, sensory
from worm_analysis.data import load_ads1046_worms, load_neuropal_worms


def main():
    for strain, worms, match_lr in [('NeuroPAL', load_neuropal_worms(), True),
                                    ('ADS1046', load_ads1046_worms(), False)]:
        for neuron in sensory.PULSE_NEURONS:
            traces, times, n_worms = sensory.get_triggered_activity(worms, neuron, match_lr=match_lr)
            print(f'{strain} {neuron}: {n_worms} worms, {traces.shape[0]} pulses')
            s = sensory.pulse_response_summary(traces)
            pd.DataFrame({'time': times, 'mean': s['mean'], 'sd': s['sd'], 'sem': s['sem'],
                          'n_valid': s['n_valid']}) \
                .to_csv(config.results_path('supp_ADS1046', f'pulse_responses_{strain}_{neuron}.csv'), index=False)
    print(f'Results written to {os.path.join(config.RESULTS_DIR, "supp_ADS1046")}')


if __name__ == '__main__':
    main()
