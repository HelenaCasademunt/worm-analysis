"""Figs. 4-5: correlation structure in freely moving vs immobilized (NeuroPAL) worms.

Analyses (paper_figures/fig4_5_correlations in the lab code):
  1. average correlation matrices on the common neuron set, all freely moving
     worms / each stimulus / NeuroPAL, with behavior rows and clustering orders
     (correlation_matrices.py)
  2. distances between worms' matrices: FM within, NeuroPAL within, FM vs NeuroPAL,
     Mann-Whitney U (correlation_matrix_distances.py)
  3. the same by stimulus, and odor / odor-vs-none / NeuroPAL / FM-vs-NeuroPAL
     (correlation_matrix_distances_by_stimulus.py)
  4. per-neuron FM corr(speed) (odor worms) vs NeuroPAL -corr(AVA), per-neuron
     Mann-Whitney U and the means of the 2D scatter (behavior_boxplots_stimulus.py,
     scatter_2d_colormap.py)
  5. cumulative variance explained by the first 10 PCs (cumulative_variance_explained.py)

Needs the per-worm results: run scripts/compute_correlations.py first (or they are
computed here on first use). Outputs go to results/fig4_5_correlations/.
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

OUT = 'fig4_5_correlations'
STIM_LABELS = {'DA2': 'DA', 'IAA1': 'IAA', 'None': 'None'}


def out(name):
    return config.results_path(OUT, name)


def print_table(rows, cols):
    df = pd.DataFrame(rows)
    if len(df):
        print(df[cols].to_string(index=False))
    return df


def correlation_matrices(fm, imm, mapping):
    by_stim = wc.results_by_stimulus(fm)
    for s, rs in by_stim.items():
        print(f'  {s}: {len(rs)} worms')
    fm_ids = wc.fm_id_sets_by_stimulus(fm, mapping)
    common = sorted(wc.immobilized_id_set(imm).intersection(*fm_ids.values()))
    print(f'Common neurons (NeuroPAL x every FM stimulus group): {len(common)}')

    avg_fm, count_fm, _ = wc.average_matrix(fm, common, mapping)
    avg_imm, count_imm, _ = wc.average_matrix(imm, common)
    order_fm, order_imm = wc.cluster_order(avg_fm), wc.cluster_order(avg_imm)
    arrays = {'common_neurons': np.array(common, dtype=object),
              'avg_corr_fm': avg_fm, 'count_fm': count_fm,
              'avg_corr_neuropal': avg_imm, 'count_neuropal': count_imm,
              'order_fm': order_fm, 'order_neuropal': order_imm,
              'behavior_fm': wc.average_fm_behavior_corr(fm, mapping, common, wc.FM_BEHAVIOR_KEYS_BASE),
              'behavior_neuropal': wc.average_immobilized_behavior(imm, common)}
    for s, rs in by_stim.items():
        keys = wc.FM_BEHAVIOR_KEYS_BASE if s == 'None' else wc.FM_BEHAVIOR_KEYS_STIMULUS
        avg, count, _ = wc.average_matrix(rs, common, mapping)
        arrays[f'avg_corr_{s}'] = avg
        arrays[f'count_{s}'] = count
        arrays[f'behavior_{s}'] = wc.average_fm_behavior_corr(rs, mapping, common, keys)
    # per-animal matrices on the common neurons (shown in FM order)
    for name, group in [('neuropal', imm)] + [(s, by_stim[s]) for s in wc.STIMULI]:
        for r in group:
            m = wc.aligned_matrix(r, common, None if name == 'neuropal' else mapping.get(r['dataset_name']))
            if m is not None:
                arrays[f'individual_{name}_{r["dataset_name"]}'] = m
    np.savez(out('correlation_matrices.npz'), **arrays)
    print('Behavior rows: FM all / None = speed, head curvature; DA2, IAA1 = + bearing, '
          'concentration; NeuroPAL = -corr(AVA) (fictive speed), corr(odor)')
    print('FM clustering order:', [common[i] for i in order_fm])
    return common


def distances(fm, imm, mapping):
    fm_ids = wc.fm_id_set(fm, mapping)
    common = sorted(fm_ids & wc.immobilized_id_set(imm))
    print(f'Common neurons (FM x NeuroPAL): {len(common)}')

    groups = [wc.pairwise_distances(fm, fm, common, mapping, mapping),
              wc.pairwise_distances(imm, imm, common),
              wc.pairwise_distances(fm, imm, common, mapping, None)]
    labels = ['FM within', 'NeuroPAL within', 'FM vs NeuroPAL']
    print(f'Pairs: ' + ', '.join(f'{l}: {len(g)}' for l, g in zip(labels, groups)))
    print('Mann-Whitney U (two-sided):')
    rows = print_table(wc.mann_whitney_pairs(groups, labels, [(0, 1), (0, 2), (1, 2)]),
                       ['group_1', 'group_2', 'n_1', 'n_2', 'p', 'stars'])
    rows.to_csv(out('distances_mann_whitney.csv'), index=False)
    np.savez(out('distances.npz'), **{l.replace(' ', '_'): g for l, g in zip(labels, groups)})

    # by stimulus
    by_stim = wc.results_by_stimulus(fm)
    within = {s: wc.pairwise_distances(by_stim[s], by_stim[s], common, mapping, mapping)
              for s in wc.STIMULI if len(by_stim[s]) >= 2}
    between = {f'{a} vs {b}': wc.pairwise_distances(by_stim[a], by_stim[b], common, mapping, mapping)
               for i, a in enumerate(wc.STIMULI) for b in wc.STIMULI[i + 1:]}
    groups1 = list(within.values()) + list(between.values())
    labels1 = [STIM_LABELS[s] for s in within] + \
              [' vs '.join(STIM_LABELS[x] for x in k.split(' vs ')) for k in between]
    print('\nBy stimulus, pairs: ' + ', '.join(f'{l}: {len(g)}' for l, g in zip(labels1, groups1)))
    rows1 = print_table(wc.mann_whitney_pairs(groups1, labels1),
                        ['group_1', 'group_2', 'p', 'stars'])
    rows1.to_csv(out('distances_by_stimulus_mann_whitney.csv'), index=False)

    odor = by_stim['DA2'] + by_stim['IAA1']
    groups2 = [wc.pairwise_distances(odor, odor, common, mapping, mapping),
               wc.pairwise_distances(odor, by_stim['None'], common, mapping, mapping),
               wc.pairwise_distances(imm, imm, common),
               wc.pairwise_distances(odor, imm, common, mapping, None)]
    labels2 = ['Odor (FM)', 'Odor vs none (FM)', 'Immob.', 'FM vs immob.']
    print('\nOdor / immobilized, pairs: ' + ', '.join(f'{l}: {len(g)}' for l, g in zip(labels2, groups2)))
    rows2 = print_table(wc.mann_whitney_pairs(groups2, labels2), ['group_1', 'group_2', 'p', 'stars'])
    rows2.to_csv(out('distances_odor_immobilized_mann_whitney.csv'), index=False)
    np.savez(out('distances_by_stimulus.npz'),
             **{l.replace(' ', '_'): g for l, g in zip(labels1 + labels2, groups1 + groups2)})


def speed_vs_ava(fm, imm, mapping):
    fm_speed = wc.fm_speed_correlations(fm, mapping)
    imm_ava = wc.immobilized_ava_correlations(imm)
    print(f'FM (odor worms): {len(fm_speed)} neurons with speed correlations')
    print(f'NeuroPAL: {len(imm_ava)} neurons with AVA correlations')
    neurons = wc.neurons_in_all(fm_speed, imm_ava)
    print(f'{len(neurons)} neurons with >= {wc.MIN_WORMS_PER_NEURON} worms in both '
          f'(sorted by mean NeuroPAL -corr(AVA))')
    print('Mann-Whitney U per neuron (FM corr(speed) vs NeuroPAL -corr(AVA)):')
    rows = print_table(wc.per_neuron_mann_whitney(fm_speed, imm_ava, neurons),
                       ['neuron', 'n_fm', 'n_imm', 'mean_fm', 'mean_imm', 'p', 'stars'])
    rows.to_csv(out('speed_vs_ava_per_neuron.csv'), index=False)
    np.save(out('speed_vs_ava_values.npy'),
            {'neurons': neurons, 'fm_speed_corr': {n: fm_speed[n] for n in neurons},
             'neuropal_minus_ava_corr': {n: imm_ava[n] for n in neurons}}, allow_pickle=True)


def pca():
    fm = wc.fm_pca_results()
    imm = wc.immobilized_pca_results('NeuroPAL')
    rows = []
    for label, d in [('Freely moving (odor)', fm), ('NeuroPAL immobilized', imm)]:
        a = np.array(list(d.values()))
        print(f'{label}: {len(a)} worms; cumulative % variance, PCs 1-{wc.N_PCS} (mean +- std):')
        print('  ' + '  '.join(f'{m:.1f}+-{s:.1f}' for m, s in zip(a.mean(0), a.std(0))))
        for i in range(wc.N_PCS):
            rows.append({'group': label, 'pc': i + 1, 'mean': a[:, i].mean(), 'std': a[:, i].std(),
                         'n_worms': len(a)})
    pd.DataFrame(rows).to_csv(out('cumulative_variance_explained.csv'), index=False)


def main():
    fm = wc.fm_correlation_results()
    imm = wc.immobilized_correlation_results('NeuroPAL')
    mapping = wc.fm_id_mapping(fm, variant='fig4_5')
    print(f'{len(fm)} freely moving worms, {len(imm)} NeuroPAL worms')
    print('\n=== 1. Average correlation matrices ===')
    correlation_matrices(fm, imm, mapping)
    print('\n=== 2-3. Distances between correlation matrices ===')
    distances(fm, imm, mapping)
    print('\n=== 4. FM speed correlation vs immobilized AVA anti-correlation ===')
    speed_vs_ava(fm, imm, mapping)
    print('\n=== 5. PCA cumulative variance explained ===')
    pca()
    print(f'\nResults in {os.path.join(config.RESULTS_DIR, OUT)}')


if __name__ == '__main__':
    main()
