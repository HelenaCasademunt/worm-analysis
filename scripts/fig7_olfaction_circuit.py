"""Fig. 7 - olfactory circuit.

1. Correlation of AWA with every other neuron, per stimulus (DA, IAA, no odor) and
   odor vs no odor, with per-neuron Mann-Whitney U tests.
2. Correlation with speed, AVA, AIY and AIB, per stimulus and odor vs no odor.
3. Neurons whose AWA correlation depends on the stimulus, placed on the connectome
   (Varshney 2011 with L/R separate and merged; Witvliet 2021 union), and the
   connectome partners of AIB.

Input: per-worm correlation results (``correlations.fm_correlation_results``; computed
and cached on first use).

Outputs (results/fig7_olfaction_circuit/):
    awa_correlation_by_stimulus.csv, awa_correlation_odor_vs_none.csv
    <target>_correlation_by_stimulus.csv, <target>_correlation_odor_vs_none.csv  (speed, AVA, AIY, AIB)
    awa_significance.csv                   per neuron ID: significant DA vs IAA / odor vs none
    connectome_<name>_nodes.csv            node label, x, z, colour for each layout
    aib_connectome_partners.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from worm_analysis import config
from worm_analysis import olfaction_circuit as oc
from worm_analysis.data import iter_freely_moving

OUT = 'fig7_olfaction_circuit'


def report(df, pairs, title, path):
    print(f'\n=== {title}: {len(df)} neurons ===')
    for a, b in pairs:
        p = df[f'p_{a}_vs_{b}']
        print(f'  {a} vs {b}: {int((p < oc.ALPHA).sum())}/{len(df)} significant (Mann-Whitney U, p<0.05)')
    df.to_csv(config.results_path(OUT, path), index=False)


def main(results=None):
    if results is None:
        from worm_analysis.correlations import fm_correlation_results
        results = fm_correlation_results()
    worm_meta = oc.freely_moving_metadata(iter_freely_moving())

    # --- 1. AWA correlation with other neurons ---
    neurons, corr = oc.awa_correlations(results, worm_meta)
    kept, corr_k = oc.filter_min_worms(neurons, corr)
    print(f'AWA: {len(neurons)} common neurons, {len(kept)} after MIN_WORMS={oc.MIN_WORMS} '
          f'(dropped: {sorted(set(neurons) - set(kept))})')
    df = oc.pairwise_mannwhitney(kept, corr_k).sort_values('median_IAA1', ascending=False)
    report(df, oc.STIM_PAIRS, 'AWA correlation by stimulus', 'awa_correlation_by_stimulus.csv')
    df = oc.pairwise_mannwhitney(kept, oc.pool_odor(corr_k), pairs=[('Odor', 'None')])
    report(df.sort_values('median_Odor', ascending=False), [('Odor', 'None')],
           'AWA correlation odor vs none', 'awa_correlation_odor_vs_none.csv')

    # --- 2. Correlation panels ---
    panels = {'speed': oc.collect_speed_correlations(results, worm_meta)}
    for t in oc.NEURON_TARGETS:
        panels[t] = oc.collect_neuron_correlations(results, worm_meta, t)
    for name, by_stim in panels.items():
        neurons, lists = oc.to_lists(by_stim)
        print(f'\n{name}: {len(neurons)} neurons before filtering')
        n_sep, l_sep = oc.filter_separate(neurons, lists)
        order = oc.sort_by_median_odor(n_sep, l_sep)
        df = oc.pairwise_mannwhitney(n_sep, l_sep).iloc[order]
        report(df, oc.STIM_PAIRS, f'{name} correlation by stimulus', f'{name}_correlation_by_stimulus.csv')
        n_com, l_com = oc.filter_combined(neurons, lists)
        order = oc.sort_by_median_odor(n_com, l_com)
        df = oc.pairwise_mannwhitney(n_com, oc.pool_odor_lists(l_com), pairs=[('Odor', 'None')]).iloc[order]
        report(df, [('Odor', 'None')], f'{name} correlation odor vs none', f'{name}_correlation_odor_vs_none.csv')

    # --- 3. Connectome ---
    sig = oc.awa_significance(results, worm_meta)
    pd.DataFrame([{'neuron': n, 'sig_DA_vs_IAA': a, 'sig_odor_vs_none': b} for n, (a, b) in sig.items()]) \
        .to_csv(config.results_path(OUT, 'awa_significance.csv'), index=False)
    labels, _, Ag, Ac = oc.load_varshney()
    layouts = {
        'varshney': (labels, Ag, Ac, False, -1),
        'varshney_LR_merged': (*oc.merge_lr(labels, Ag, Ac, oc.varshney_lr_class), True, 1),
        'witvliet_union': (*oc.load_witvliet_union(), True, -1),
    }
    for name, (labs, ag, ac, merged, xsign) in layouts.items():
        x, z, _ = oc.signal_flow_layout(ag, ac)
        color = oc.color_connectome_nodes(labs, sig, merged=merged)
        counts = {c: sum(v == c for v in color.values()) for c in ['gold', 'both', 'purple', 'black']}
        print(f'\nConnectome {name}: {len(color)} highlighted nodes {counts}')
        print('  ' + ', '.join(labs[i] for i in sorted(color)))
        pd.DataFrame({'label': labs, 'x': xsign * x, 'z': z, 'color': [color.get(i, '') for i in range(len(labs))]}) \
            .to_csv(config.results_path(OUT, f'connectome_{name}_nodes.csv'), index=False)
        if name == 'witvliet_union':
            partners = oc.aib_partners(labs, ag, ac)
            for k, v in partners.items():
                print(f'  AIB {k}: {len(v)} - {", ".join(v)}')
            pd.DataFrame([{'neuron': n, 'connection': k} for k, v in partners.items() for n in v]) \
                .to_csv(config.results_path(OUT, 'aib_connectome_partners.csv'), index=False)
    print(f'\nResults written to {os.path.join(config.RESULTS_DIR, OUT)}')


if __name__ == '__main__':
    main()
