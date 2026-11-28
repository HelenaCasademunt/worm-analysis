"""Check that the default preprocessing reproduces the released traces.

Recomputes ``traces`` (and, for freely moving worms, ``activity``) from
``raw_traces`` with the default settings and reports, per worm, whether the
NaN pattern is identical, the largest absolute difference, and the lowest
correlation between a recomputed and a released neuron trace. Nothing is written.

With --refit-bleaching the bleaching curves are fitted again instead of
taking the stored ones; this shows how much refitting on your machine changes.

Usage:  python preprocessing/check_release.py [--datasets fm neuropal ads1046] [--refit-bleaching] [--jobs N]
"""
import argparse
import os
import warnings

import numpy as np

from common import config
import traces as tr

from worm_analysis.data import ADS1046_WORMS, FREELY_MOVING_WORMS, NEUROPAL_WORMS


def compare(a, b):
    """(same NaN pattern, max |a - b|, min over neurons of corr(a, b)); time is the second-to-last axis."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    m = fa & fb
    worst = float(np.abs(a[m] - b[m]).max()) if m.any() else 0.0
    min_r = 1.0
    a2 = a.reshape(-1, *a.shape[-2:]).transpose(0, 2, 1).reshape(-1, a.shape[-2])
    b2 = b.reshape(-1, *b.shape[-2:]).transpose(0, 2, 1).reshape(-1, b.shape[-2])
    for x, y in zip(a2, b2):
        k = np.isfinite(x) & np.isfinite(y)
        if k.sum() > 10 and np.abs(x[k] - y[k]).max() > 1e-6 and x[k].std() > 0 and y[k].std() > 0:
            min_r = min(min_r, float(np.corrcoef(x[k], y[k])[0, 1]))
    return np.array_equal(fa, fb), worst, min_r


def fmt(c):
    return f'{c[0]!s:5} {c[1]:8.2g} {c[2]:7.4f}'


def check_fm(name, refit, maxfev):
    warnings.filterwarnings('ignore')
    d = np.load(os.path.join(config.FREELY_MOVING_DIR, f'data_{name}.npy'), allow_pickle=True).item()
    traces, activity, _, _ = tr.preprocess_freely_moving(
        d['raw_traces'], d['background'], d['time'],
        bleach_params=None if refit else d['bleach_params'], maxfev=maxfev)
    return name, compare(traces, d['traces']), compare(activity, d['activity'])


def check_immobilized(strain, name, refit, maxfev):
    warnings.filterwarnings('ignore')
    d = np.load(os.path.join(config.IMMOBILIZED_DIR, strain, f'data_{name}.npy'), allow_pickle=True).item()
    same, worst, min_r = True, 0.0, 1.0
    for i, (raw, t, old) in enumerate(zip(d['raw_traces'], d['times'], d['traces'])):
        stored = None if refit else d['bleach_params'][i]
        s, w, r = compare(tr.preprocess_immobilized_run(raw, t, bleach_params=stored, maxfev=maxfev)[0], old)
        same, worst, min_r = same and s, max(worst, w), min(min_r, r)
    return name, (same, worst, min_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='*', default=['fm', 'neuropal', 'ads1046'])
    ap.add_argument('--refit-bleaching', action='store_true')
    ap.add_argument('--maxfev', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    if 'fm' in a.datasets:
        print(f'Freely moving       {"traces":^30s}   {"activity":^30s}')
        print(f'{"":17s}' + '  same NaNs  max|diff|   min r ' * 2)
        for name, t, act in Parallel(n_jobs=a.jobs)(delayed(check_fm)(w, a.refit_bleaching, a.maxfev) for w in FREELY_MOVING_WORMS):
            print(f'  {name:16s}    {fmt(t)}       {fmt(act)}')
    for key, strain, worms in [('neuropal', 'NeuroPAL', NEUROPAL_WORMS), ('ads1046', 'ADS1046', ADS1046_WORMS)]:
        if key in a.datasets:
            print(f'{strain} traces:   same NaNs  max|diff|   min r')
            for name, c in Parallel(n_jobs=a.jobs)(delayed(check_immobilized)(strain, n, a.refit_bleaching, a.maxfev) for n in worms):
                print(f'  {name:16s}    {fmt(c)}')


if __name__ == '__main__':
    main()
