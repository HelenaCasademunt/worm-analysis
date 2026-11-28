"""Compute the per-worm correlation results used by figs. 4, 5, 7 and the ADS1046 supplement.

Writes to results/correlations/:
    fm_correlations.npy             41 freely moving worms (neuron-neuron + neuron-behavior)
    NeuroPAL_correlations.npy       8 NeuroPAL immobilized worms (+ corr with AVA and odor)
    ADS1046_correlations.npy        4 ADS1046 immobilized worms
    fm_pca_cumulative_variance.npy  PCA of the freely moving odor worms

Takes a few minutes (reads the ~1.2 GB of freely moving data once).
Usage: python scripts/compute_correlations.py
"""
import os
import sys

try:
    import worm_analysis  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from worm_analysis import correlations as wc


def main():
    print('Freely moving worms:')
    fm = wc.fm_correlation_results(recompute=True)
    print(f'  {len(fm)} worms')
    for strain in ('NeuroPAL', 'ADS1046'):
        res = wc.immobilized_correlation_results(strain, recompute=True)
        print(f'{strain}: {len(res)} worms, '
              + ', '.join(f"{r['dataset_name']} ({r['n_neurons']} neurons)" for r in res))
    print('PCA of freely moving odor worms...')
    pca = wc.fm_pca_results(recompute=True)
    print(f'  {len(pca)} worms')


if __name__ == '__main__':
    main()
