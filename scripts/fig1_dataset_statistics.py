"""Figure 1: dataset statistics for the freely moving odor-gradient recordings.

For the diacetyl (DA2) and isoamyl alcohol (IAA1) worms prints the number of
worms, the time since the odor was placed when the recording started, the
recording length, and the range of modelled odor concentration experienced by
the worms. Saves results/fig1_dataset_statistics/odor_exposure.csv.

The odor gradient is modelled as point-source diffusion:
    C(r, t) = N0 / (4 pi d Df (t + ti)) * exp(-r^2 / (4 Df (t + ti)))
with ti = -odor_time, Df = 1e-3 mm^2/s, d = 10, N0 = 1 (see worm_analysis.data).

Usage: python scripts/fig1_dataset_statistics.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worm_analysis.behavior import odor_exposure_summary  # noqa: E402
from worm_analysis.config import results_path  # noqa: E402
from worm_analysis.data import iter_freely_moving  # noqa: E402

LABELS = {'DA2': 'Diacetyl', 'IAA1': 'Isoamyl alcohol'}


def main():
    rows, conc = [], {s: [] for s in LABELS}
    stim_counts = {}
    for worm in iter_freely_moving():
        stim_counts[worm.stimulus] = stim_counts.get(worm.stimulus, 0) + 1
        if worm.stimulus not in LABELS:
            continue
        rows.append(odor_exposure_summary(worm))
        c = np.asarray(worm.concentration)
        conc[worm.stimulus].append(c[~np.isnan(c)])
    df = pd.DataFrame(rows)
    df.to_csv(results_path('fig1_dataset_statistics', 'odor_exposure.csv'), index=False)

    print('Worms per stimulus:', stim_counts)
    for stim, label in LABELS.items():
        d = df[df.stimulus == stim]
        print(f'\n{label}: n={len(d)}')
        for col, unit in (('odor_time_h', 'h'), ('recording_min', 'min')):
            x = d[col]
            print(f'  {col}: min={x.min():.2f} {unit}, mean={x.mean():.2f} {unit}, '
                  f'median={x.median():.2f} {unit}, max={x.max():.2f} {unit}')
        c = np.concatenate(conc[stim])
        print(f'  pooled concentration: min={c.min():.4g}, max={c.max():.4g}, max/min={c.max() / c.min():.4g}')
        print('  per-worm max/min concentration:')
        for _, r in d.sort_values('c_max_over_min', ascending=False).iterrows():
            print(f'    {r.dataset}: {r.c_max_over_min:.4g}')
    lower = df[df.c_final < df.c_init]
    print('\nWorms with final concentration below initial:')
    for _, r in lower.iterrows():
        print(f'  {r.dataset} ({r.stimulus}): init={r.c_init:.4g}, final={r.c_final:.4g}')
    return df, {s: np.concatenate(v) for s, v in conc.items()}


if __name__ == '__main__':
    main()
