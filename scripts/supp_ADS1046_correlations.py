"""Supplement: correlation analyses repeated with the ADS1046 immobilized worms.

Analyses (paper_figures/ADS1046_immobilized in the lab code), each run twice:
without (main) and with ("_with_unguessed") atlas labels that have no identity guess.
  1. average matrices FM | NeuroPAL | ADS1046 on the three-way common set, with
     immobilized behavior rows and orders (FM, NeuroPAL); FM vs ADS1046 on their
     own common set (correlation_matrices_ADS1046.py)
  2. distances within / between FM, NeuroPAL, ADS1046 with all Mann-Whitney U
     tests (correlation_matrix_distances_ADS1046.py)
  3. FM corr(speed) vs -corr(AVA) for NeuroPAL and ADS1046: three-way neuron set,
     per-neuron Mann-Whitney U, 2D scatter means
     (behavior_boxplots_stimulus_ADS1046.py, scatter_2d_colormap_ADS1046.py)
Run once:
  4. PCA cumulative variance, FM | NeuroPAL | ADS1046 (cumulative_variance_explained_ADS1046.py)
  5. NeuroPAL average vs individual ADS1046 worms (corr_neuropal_avg_vs_ads_individuals.py)

Outputs go to results/supp_ADS1046/.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

try:
    import worm_analysis  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_analysis import config
from worm_analysis import correlations as wc

# nanmean over neurons absent from every worm (NaN entries) is expected
warnings.filterwarnings('ignore', message='Mean of empty slice')

OUT = 'supp_ADS1046'


def out(name):
    return config.results_path(OUT, name)


def print_table(rows, cols):
    df = pd.DataFrame(rows)
    if len(df):
        print(df[cols].to_string(index=False))
    return df


def matrices(fm, np_res, ads_res, mapping, include_unguessed, sfx):
    fm_ids = wc.fm_id_sets_by_stimulus(fm, mapping)
    np_ids = wc.immobilized_id_set(np_res, include_unguessed)
    ads_ids = wc.immobilized_id_set(ads_res, include_unguessed)
    common = sorted(np_ids.intersection(ads_ids, *fm_ids.values()))
    common_fm_ads = sorted(ads_ids.intersection(*fm_ids.values()))
    print(f'Common neurons (FM x NeuroPAL x ADS1046): {len(common)}')
    print(f'Common neurons (FM x ADS1046 only): {len(common_fm_ads)}')
    avg_fm, _, _ = wc.average_matrix(fm, common, mapping)
    avg_np, _, _ = wc.average_matrix(np_res, common)
    avg_ads, _, _ = wc.average_matrix(ads_res, common)
    arrays = {'common_neurons': np.array(common, dtype=object),
              'avg_corr_fm': avg_fm, 'avg_corr_neuropal': avg_np, 'avg_corr_ads1046': avg_ads,
              'behavior_neuropal': wc.average_immobilized_behavior(np_res, common),
              'behavior_ads1046': wc.average_immobilized_behavior(ads_res, common),
              'order_fm': wc.cluster_order(avg_fm), 'order_neuropal': wc.cluster_order(avg_np),
              'common_fm_ads1046': np.array(common_fm_ads, dtype=object)}
    if len(common_fm_ads) >= wc.MIN_COMMON_NEURONS:
        a_fm, _, _ = wc.average_matrix(fm, common_fm_ads, mapping)
        a_ads, _, _ = wc.average_matrix(ads_res, common_fm_ads)
        arrays.update({'avg_corr_fm_fm_ads1046': a_fm, 'avg_corr_ads1046_fm_ads1046': a_ads,
                       'order_fm_fm_ads1046': wc.cluster_order(a_fm)})
    np.savez(out(f'correlation_matrices{sfx}.npz'), **arrays)


def distances(fm, np_res, ads_res, mapping, include_unguessed, sfx):
    fm_ids = wc.fm_id_set(fm, mapping)
    np_ids = wc.immobilized_id_set(np_res, include_unguessed)
    ads_ids = wc.immobilized_id_set(ads_res, include_unguessed)
    c_fm_np, c_fm_ads, c_np_ads = sorted(fm_ids & np_ids), sorted(fm_ids & ads_ids), sorted(np_ids & ads_ids)
    print(f'Common neurons FM x NeuroPAL: {len(c_fm_np)}, FM x ADS1046: {len(c_fm_ads)}, '
          f'NeuroPAL x ADS1046: {len(c_np_ads)}')
    groups = [wc.pairwise_distances(fm, fm, c_fm_np, mapping, mapping),
              wc.pairwise_distances(np_res, np_res, c_fm_np),
              wc.pairwise_distances(ads_res, ads_res, c_fm_ads),
              wc.pairwise_distances(fm, np_res, c_fm_np, mapping, None),
              wc.pairwise_distances(fm, ads_res, c_fm_ads, mapping, None),
              wc.pairwise_distances(np_res, ads_res, c_np_ads)]
    labels = ['FM within', 'NeuroPAL within', 'ADS1046 within',
              'FM vs NeuroPAL', 'FM vs ADS1046', 'NeuroPAL vs ADS1046']
    print('Pairs: ' + ', '.join(f'{l}: {len(g)}' for l, g in zip(labels, groups)))
    print('Mann-Whitney U (two-sided), all pairs (figure brackets: FM-w/FM-NP, NP-w/FM-NP, '
          'FM-w/FM-ADS, ADS-w/FM-ADS, NP-w/NP-ADS, ADS-w/NP-ADS):')
    rows = print_table(wc.mann_whitney_pairs(groups, labels), ['group_1', 'group_2', 'p', 'stars'])
    rows.to_csv(out(f'distances_mann_whitney{sfx}.csv'), index=False)
    np.savez(out(f'distances{sfx}.npz'), **{l.replace(' ', '_'): g for l, g in zip(labels, groups)})


def speed_vs_ava(fm, np_res, ads_res, mapping, include_unguessed, sfx):
    fm_speed = wc.fm_speed_correlations(fm, mapping)
    np_ava = wc.immobilized_ava_correlations(np_res, include_unguessed)
    ads_ava = wc.immobilized_ava_correlations(ads_res, include_unguessed)
    print(f'FM (odor worms): {len(fm_speed)} neurons, NeuroPAL: {len(np_ava)}, ADS1046: {len(ads_ava)}')
    three = wc.neurons_in_all(fm_speed, np_ava, ads_ava, sort_by=np_ava)
    print(f'Three-way neuron set: {len(three)} neurons: {three}')
    saved = {'three_way_neurons': three}
    for label, imm in [('NeuroPAL', np_ava), ('ADS1046', ads_ava)]:
        neurons = wc.neurons_in_all(fm_speed, imm)
        print(f'FM vs {label}: {len(neurons)} neurons; Mann-Whitney U per neuron:')
        rows = print_table(wc.per_neuron_mann_whitney(fm_speed, imm, neurons),
                           ['neuron', 'n_fm', 'n_imm', 'mean_fm', 'mean_imm', 'p', 'stars'])
        rows.to_csv(out(f'speed_vs_ava_{label}{sfx}.csv'), index=False)
        saved[label] = {'neurons': neurons, 'minus_ava_corr': {n: imm[n] for n in neurons}}
    saved['fm_speed_corr'] = fm_speed
    np.save(out(f'speed_vs_ava_values{sfx}.npy'), saved, allow_pickle=True)


def pca():
    rows = []
    for label, d in [('Freely moving (odor)', wc.fm_pca_results()),
                     ('NeuroPAL immobilized', wc.immobilized_pca_results('NeuroPAL')),
                     ('ADS1046 immobilized', wc.immobilized_pca_results('ADS1046'))]:
        a = np.array(list(d.values()))
        print(f'{label}: {len(a)} worms; cumulative % variance PCs 1-{wc.N_PCS} (mean +- std):')
        print('  ' + '  '.join(f'{m:.1f}+-{s:.1f}' for m, s in zip(a.mean(0), a.std(0))))
        rows += [{'group': label, 'pc': i + 1, 'mean': a[:, i].mean(), 'std': a[:, i].std(),
                  'n_worms': len(a)} for i in range(wc.N_PCS)]
    pd.DataFrame(rows).to_csv(out('cumulative_variance_explained.csv'), index=False)


def neuropal_vs_ads(np_res, ads_res):
    r = wc.neuropal_average_vs_ads1046(np_res, ads_res)
    print(f"Common neurons (NeuroPAL x ADS1046): {len(r['common'])}")
    ind = r['median_abs_r_neuropal_individuals']
    print('Median |off-diagonal| correlation:')
    print(f"  NeuroPAL average:     {r['median_abs_r_neuropal_average']:.3f}")
    print(f'  NeuroPAL individuals: {np.median(ind):.3f} (range {min(ind):.3f}-{max(ind):.3f})')
    print(f"  ADS1046 average:      {r['median_abs_r_ads1046_average']:.3f}")
    for w in r['ads1046_worms']:
        print(f"  {w['dataset_name']}: median|r|={w['median_abs_r']:.3f}, pattern corr with "
              f"NeuroPAL avg = {w['pattern_corr']:.3f}, slope = {w['slope']:.2f}")
    pd.DataFrame(r['ads1046_worms']).to_csv(out('neuropal_average_vs_ads1046.csv'), index=False)
    np.savez(out('neuropal_average_vs_ads1046.npz'), common=np.array(r['common'], dtype=object),
             average_neuropal=r['average_neuropal'], order=r['order'],
             **{f'ads1046_{k}': v for k, v in r['ads1046_matrices'].items()})


def main():
    fm = wc.fm_correlation_results()
    np_res = wc.immobilized_correlation_results('NeuroPAL')
    ads_res = wc.immobilized_correlation_results('ADS1046')
    for include_unguessed in (False, True):
        sfx = '_with_unguessed' if include_unguessed else ''
        print(f"\n{'=' * 70}\nINCLUDE_UNGUESSED = {include_unguessed}\n{'=' * 70}")
        mapping = wc.fm_id_mapping(fm, variant='ADS1046', include_unguessed=include_unguessed)
        print('\n--- 1. Average correlation matrices ---')
        matrices(fm, np_res, ads_res, mapping, include_unguessed, sfx)
        print('\n--- 2. Distances between correlation matrices ---')
        distances(fm, np_res, ads_res, mapping, include_unguessed, sfx)
        print('\n--- 3. FM speed correlation vs immobilized AVA anti-correlation ---')
        speed_vs_ava(fm, np_res, ads_res, mapping, include_unguessed, sfx)
    print('\n=== 4. PCA cumulative variance explained ===')
    pca()
    print('\n=== 5. NeuroPAL average vs individual ADS1046 worms ===')
    neuropal_vs_ads(np_res, ads_res)
    print(f'\nResults in {os.path.join(config.RESULTS_DIR, OUT)}')


if __name__ == '__main__':
    main()
