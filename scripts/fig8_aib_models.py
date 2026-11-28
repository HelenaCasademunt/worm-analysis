"""Fig. 8: linear models of AIB activity (freely moving, NeuroPAL and ADS1046).

Fits, for each dataset family, AIB ~ AVA (+ a second neuron, or many neurons with
ElasticNet), scores the fits within worms (held-out data) and across worms
(coefficients transferred to other worms), and prints the summary tables.
See worm_analysis/aib_model.py for the model definition.

Results are saved to results/fig8_aib/aib_linear_model_fit_results_<dataset>.pkl
(same keys as the files the figures were drawn from) and, with --convolution,
results/fig8_aib/aib_convolution_model_fit_results.pkl.

Usage:
    python scripts/fig8_aib_models.py                       # all three datasets
    python scripts/fig8_aib_models.py --datasets neuropal ads1046
    python scripts/fig8_aib_models.py --datasets fm --convolution
"""
import argparse
import os
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_analysis import aib_model, config  # noqa: E402
from worm_analysis.data import iter_freely_moving, load_ads1046_worms, load_neuropal_worms  # noqa: E402

FM_KEYS = ['dataset_name', 'stimulus', 'time', 'neuron_names', 'recorded_neuron_names',
           'activity', 'analysis_params']


def load_fm_light():
    """Freely moving worms with only the attributes the model needs (saves memory)."""
    return [SimpleNamespace(**{k: getattr(w, k) for k in FM_KEYS}) for w in iter_freely_moving()]


def _median_str(vals):
    return f'{np.median(vals):6.3f} (n={len(vals):3d})' if len(vals) else '   n/a        '


def print_summary(results, title):
    print(f'\n{"=" * 78}\n{title}\n{"=" * 78}')
    within, transfer = results['summary_within'], results['summary_transfer']
    groups = [g for g, _ in results.get('STIM_GROUPS', [])] or [None]
    for group in groups:
        if group:
            print(f'-- {group}')
        print(f'  {"model":<22} {"within-worm median r":<24} {"cross-worm transfer median r"}')
        for key, label, _ in results['SUMMARY_CONDITIONS']:
            w = within[key][group] if group else within[key]
            t = transfer[key][group] if group else transfer[key]
            mark = '*' if key in aib_model.PLOT_CONDITIONS else ' '
            print(f' {mark}{label:<22} {_median_str(w):<24} {_median_str(t)}')
    print('  (* = shown in the paper figure)')


def print_ranking(stats, title, n=aib_model.N_TOP_NEURONS):
    print(f'\nSecond-neuron screen (AIB ~ AVA + X), {title}: top {n} of {len(stats)}')
    print(f'  {"rank":<5} {"neuron":<10} {"label":<8} {"median r":>9} {"n worms":>8}')
    for i, s in enumerate(stats[:n]):
        print(f'  {i + 1:<5} {s["neuron"]:<10} {s["label"]:<8} {s["median_corr"]:>9.3f} {s["n_worms"]:>8}')
    for s in stats[n:]:
        if s['label'] in ('AWA', 'AWC'):
            print(f'  {stats.index(s) + 1:<5} {s["neuron"]:<10} {s["label"]:<8} {s["median_corr"]:>9.3f} {s["n_worms"]:>8}')


def save(results, name):
    path = config.results_path('fig8_aib', name)
    with open(path, 'wb') as f:
        pickle.dump(results, f)
    print(f'saved {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=['fm', 'neuropal', 'ads1046'],
                        choices=['fm', 'neuropal', 'ads1046'])
    parser.add_argument('--convolution', action='store_true',
                        help='also fit the convolution model to the freely moving data (slow)')
    args = parser.parse_args()

    if 'neuropal' in args.datasets:
        t0 = time.time()
        res = aib_model.run_linear_pipeline(aib_model.NeuroPALFamily(load_neuropal_worms()))
        print_ranking(res['rankings']['All'], 'NeuroPAL')
        print_summary(res, 'AIB models - NeuroPAL immobilized (train runs 1+3, test run 2)')
        save(res, 'aib_linear_model_fit_results_neuropal.pkl')
        print(f'({time.time() - t0:.0f} s)')

    if 'ads1046' in args.datasets:
        t0 = time.time()
        res = aib_model.run_linear_pipeline(aib_model.ADS1046Family(load_ads1046_worms()))
        print_ranking(res['rankings']['All'], 'ADS1046')
        print_summary(res, 'AIB models - ADS1046 immobilized (train runs 1+3, test run 2)')
        save(res, 'aib_linear_model_fit_results_ADS1046.pkl')
        print(f'({time.time() - t0:.0f} s)')

    if 'fm' in args.datasets or args.convolution:
        fm_family = aib_model.FreelyMovingFamily(load_fm_light())
    if 'fm' in args.datasets:
        t0 = time.time()
        res = aib_model.run_linear_pipeline(fm_family)
        for group, stats in res['rankings'].items():
            print_ranking(stats, f'freely moving, {group}')
        print_summary(res, 'AIB models - freely moving (test = central quarter of each recording)')
        save(res, 'aib_linear_model_fit_results_freely_moving.pkl')
        print(f'({time.time() - t0:.0f} s)')

    if args.convolution:
        t0 = time.time()
        res = aib_model.run_convolution_model(fm_family)
        print('\nConvolution model, median test r (shared kernel / independent kernel):')
        for group, entries in res['corr_data'].items():
            print(f'-- {group}')
            for entry, label in zip(res['plot_entries'], res['plot_labels']):
                v = entries[entry]
                indep = v.get('indep')
                print(f'  {label:<14} {_median_str(v["shared"])}  '
                      f'{_median_str(indep) if indep is not None else ""}')
        save(res, 'aib_convolution_model_fit_results.pkl')
        print(f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
