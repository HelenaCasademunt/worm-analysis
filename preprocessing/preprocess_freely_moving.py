"""Recompute the freely moving ``traces`` and ``activity`` from ``raw_traces``.

Reads data/freely_moving/data_<worm>.npy and writes the same files, with new
``traces``, ``activity`` and ``analysis_params``, to <out>/freely_moving/.
Every other field (behavior, positions, neuron labels, ...) is copied
unchanged, and the other data subfolders are copied to <out> so that the
analyses can run on it:

    python preprocessing/preprocess_freely_moving.py --out data_preprocessed --no-tmac
    WORM_ANALYSIS_DATA=data_preprocessed WORM_ANALYSIS_RESULTS=results_no_tmac python scripts/run_all.py

Without options the released traces are reproduced (debleaching uses the
bleaching curves stored with the data; --refit-bleaching fits them again).
TMAC takes ~20 s per worm (~15 min for all 41 worms; --jobs runs worms in parallel).

Note: ``recorded_neuron_*`` and ``active_neuron_*`` are kept from the released
files; they are not recomputed from the new traces.
"""
import argparse
import os

import numpy as np

from common import DEFAULT_OUT, prepare_output, config
import traces as tr

from worm_analysis.data import FREELY_MOVING_WORMS


def process_worm(name, out_dir, params, refit, maxfev):
    path = config.require(os.path.join(config.FREELY_MOVING_DIR, f'data_{name}.npy'))
    d = np.load(path, allow_pickle=True).item()
    traces, activity, used, bleach = tr.preprocess_freely_moving(
        d['raw_traces'], d['background'], d['time'], params,
        bleach_params=None if refit else d['bleach_params'], maxfev=maxfev)
    d['traces'] = traces
    d['activity'] = activity
    if bleach is not None:
        d['bleach_params'] = bleach
    d['analysis_params'] = dict(d['analysis_params'], **used, refit_bleaching=refit)
    np.save(os.path.join(out_dir, 'freely_moving', f'data_{name}.npy'), d, allow_pickle=True)
    return name


def main():
    D = tr.FREELY_MOVING_DEFAULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=DEFAULT_OUT, help='output data folder (default: <repo>/data_preprocessed)')
    ap.add_argument('--worms', nargs='*', default=FREELY_MOVING_WORMS, help='default: all 41')
    ap.add_argument('--background', action=argparse.BooleanOptionalAction, default=D['remove_background'],
                    help='divide by the background fluorescence profile')
    ap.add_argument('--debleach', action=argparse.BooleanOptionalAction, default=D['debleach'],
                    help='divide by a fitted exponential bleaching curve')
    ap.add_argument('--outliers', action=argparse.BooleanOptionalAction, default=D['remove_outliers_traces'],
                    help='remove outlier samples (> 1.5 std from the +-50-sample mean)')
    ap.add_argument('--interpolate', action=argparse.BooleanOptionalAction, default=D['interpolate_traces'],
                    help='interpolate over NaNs')
    ap.add_argument('--fill-value', default=D['fill_value_traces'], choices=['bounds', 'nan'],
                    help="values outside the first/last finite sample when interpolating")
    ap.add_argument('--fix-edge-padding', action='store_true',
                    help='pad untracked start/end stretches with each neuron\'s own first/last value '
                         '(not 0, as in the released traces) and set them to NaN in traces and activity')
    ap.add_argument('--filter-window', type=int, default=None,
                    help='Savitzky-Golay filter the traces with this window (off by default)')
    ap.add_argument('--tmac', action=argparse.BooleanOptionalAction, default=D['tmac'],
                    help='TMAC motion correction; --no-tmac uses green / red')
    ap.add_argument('--remove-first-pc', action=argparse.BooleanOptionalAction, default=D['remove_first_pc_traces'],
                    help='z-score and remove the first principal component of the activity')
    ap.add_argument('--refit-bleaching', action='store_true',
                    help='fit the bleaching curves again instead of using the released ones')
    ap.add_argument('--maxfev', type=int, default=None, help='curve_fit evaluations when refitting')
    ap.add_argument('--jobs', type=int, default=1, help='worms processed in parallel')
    a = ap.parse_args()

    params = {'remove_background': a.background, 'debleach': a.debleach,
              'remove_outliers_traces': a.outliers, 'interpolate_traces': a.interpolate,
              'fill_value_traces': np.nan if a.fill_value == 'nan' else 'bounds',
              'filter_traces': a.filter_window is not None,
              'filter_window_traces': a.filter_window or D['filter_window_traces'],
              'tmac': a.tmac, 'remove_first_pc_traces': a.remove_first_pc,
              'fix_edge_padding': a.fix_edge_padding}
    print('Settings:', params)
    prepare_output(a.out, ['freely_moving'])
    if a.jobs > 1:
        from joblib import Parallel, delayed
        done = Parallel(n_jobs=a.jobs, verbose=5)(
            delayed(process_worm)(w, a.out, params, a.refit_bleaching, a.maxfev) for w in a.worms)
    else:
        done = []
        for w in a.worms:
            print(f'  {w}', flush=True)
            done.append(process_worm(w, a.out, params, a.refit_bleaching, a.maxfev))
    print(f'{len(done)} worms written to {os.path.join(os.path.abspath(a.out), "freely_moving")}')


if __name__ == '__main__':
    main()
