"""Recompute the immobilized ``traces`` from ``raw_traces`` (NeuroPAL and ADS1046 worms).

Reads data/immobilized/<strain>/data_<worm>.npy and writes the same files, with
new ``traces`` and ``analysis_params``, to <out>/immobilized/<strain>/. Every
other field is copied unchanged, and the other data subfolders are copied to
<out> so that the analyses can run on it:

    python preprocessing/preprocess_immobilized.py --out data_preprocessed --filter-window 5
    WORM_ANALYSIS_DATA=data_preprocessed WORM_ANALYSIS_RESULTS=results_filtered python scripts/run_all.py

Without options the released traces are reproduced (debleaching uses the
bleaching curves stored with the data; --refit-bleaching fits them again).
``AVA_traces`` and the fictive-behavior annotations are kept from the released files.
"""
import argparse
import os

import numpy as np

from common import DEFAULT_OUT, prepare_output, config
import traces as tr

from worm_analysis.data import ADS1046_WORMS, NEUROPAL_WORMS

STRAINS = {'NeuroPAL': NEUROPAL_WORMS, 'ADS1046': ADS1046_WORMS}


def main():
    D = tr.IMMOBILIZED_DEFAULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=DEFAULT_OUT, help='output data folder (default: <repo>/data_preprocessed)')
    ap.add_argument('--strains', nargs='*', default=list(STRAINS), choices=list(STRAINS))
    ap.add_argument('--debleach', action=argparse.BooleanOptionalAction, default=D['debleach'],
                    help='divide by a fitted exponential bleaching curve')
    ap.add_argument('--outliers', action=argparse.BooleanOptionalAction, default=D['remove_outliers_traces'],
                    help='remove outlier samples (> 1.5 std from the +-50-sample mean)')
    ap.add_argument('--interpolate', action=argparse.BooleanOptionalAction, default=D['interpolate_traces'],
                    help='interpolate over NaNs')
    ap.add_argument('--filter-window', type=int, default=None,
                    help='Savitzky-Golay filter the traces with this window (off by default)')
    ap.add_argument('--zscore-buffer', type=float, default=D['zscore_buffer_seconds'],
                    help='seconds at each end of a run left out of the z-scoring mean / std')
    ap.add_argument('--refit-bleaching', action='store_true',
                    help='fit the bleaching curves again instead of using the released ones')
    ap.add_argument('--maxfev', type=int, default=None, help='curve_fit evaluations when refitting')
    a = ap.parse_args()

    params = {'debleach': a.debleach, 'remove_outliers_traces': a.outliers,
              'interpolate_traces': a.interpolate, 'filter_traces': a.filter_window is not None,
              'filter_window_traces': a.filter_window or D['filter_window_traces'],
              'zscore_buffer_seconds': a.zscore_buffer}
    print('Settings:', params)
    prepare_output(a.out, [f'immobilized/{s}' for s in a.strains])
    for strain in a.strains:
        for name in STRAINS[strain]:
            path = config.require(os.path.join(config.IMMOBILIZED_DIR, strain, f'data_{name}.npy'))
            d = np.load(path, allow_pickle=True).item()
            new, bleach = [], []
            for r, (raw, t) in enumerate(zip(d['raw_traces'], d['times'])):
                stored = None if a.refit_bleaching else d['bleach_params'][r]
                x, used, b = tr.preprocess_immobilized_run(raw, t, params, stored, a.maxfev)
                new.append(x)
                bleach.append(b)
            d['traces'] = new
            if params['debleach']:
                d['bleach_params'] = bleach
            d['analysis_params'] = dict(d['analysis_params'], **used, refit_bleaching=a.refit_bleaching)
            np.save(os.path.join(a.out, 'immobilized', strain, f'data_{name}.npy'), d, allow_pickle=True)
            print(f'  {strain} {name}: {len(new)} runs')
    print(f'Written to {os.path.join(os.path.abspath(a.out), "immobilized")}')


if __name__ == '__main__':
    main()
