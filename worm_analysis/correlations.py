"""Neuron-neuron and neuron-behavior correlations (figs. 4-5 and the ADS1046 supplement).

All correlations are plain Pearson r. Averages across worms are element-wise
``nanmean`` of r (no Fisher z). Statistics are two-sided Mann-Whitney U tests
without multiple-comparison correction.

Per-worm correlation results (cached in ``results/correlations/``, recomputed
when the data folder changes)
    compute_fm_correlations / fm_correlation_results
        freely moving: activity smoothed (linear NaN interpolation + Savitzky-Golay,
        window 11, order 1), first/last 100 frames excluded, recorded neurons with
        atlas labels ('a<N>'); correlation with speed, head curvature and, for odor
        worms, bearing (odor_angle_head) and concentration. Behaviors are not
        smoothed; a behavior is dropped for a worm if it has NaNs in the window.
    compute_immobilized_correlations / immobilized_correlation_results
        immobilized: runs concatenated (each run already z-scored), Pearson r over
        timepoints valid in both signals (>= 50). References: AVA activity and the
        odor on/off array.
        NeuroPAL: letter-only names, proofread_flags != -1, left/right averaged.
        ADS1046: every present atlas column, no left/right averaging.

Across-worm analyses (used by scripts/fig4_5_correlations.py and
scripts/supp_ADS1046_correlations.py)
    fm_id_mapping, mapped_names, immobilized_id_set, fm_id_sets_by_stimulus
                                    raw label -> neuron ID, common neuron sets
    average_matrix, aligned_matrix  average correlation matrices (worms with < 3
                                    of the common neurons are skipped)
    average_fm_behavior_corr, average_immobilized_behavior
                                    behavior rows under the matrices
                                    (immobilized: -corr(AVA) = "fictive speed", corr(odor))
    cluster_order                   neuron order: average linkage on 1 - |r|
    pairwise_distances              Frobenius distance / n between worm matrices
                                    on their shared common neurons (>= 3)
    fm_speed_correlations, immobilized_ava_correlations, neurons_in_both
                                    per-neuron FM corr(speed) (odor worms) vs
                                    immobilized -corr(AVA)
    fm_pca_cumulative_variance, immobilized_pca_cumulative_variance
                                    cumulative variance explained by the first 10 PCs
    neuropal_average_vs_ads1046     NeuroPAL average matrix vs individual ADS1046 worms
"""
import os
from itertools import combinations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu
from scipy.stats import zscore as scipy_zscore
from sklearn.decomposition import PCA

from . import config
from .data import FREELY_MOVING_WORMS, iter_freely_moving, load_immobilized
from .neuron_ids import canonical_is_guessed, is_raw_label, neuron_id_from_index
from .preprocessing import filter_traces

# --- freely moving per-worm correlations -----------------------------------
FM_SMOOTH_WINDOW = 11            # Savitzky-Golay window (frames), polyorder 1
BOUNDARY_EXCLUDE = 100           # frames excluded at each end
FM_BEHAVIORS_ALL = ['speed', 'headang']
FM_BEHAVIORS_STIMULUS = ['odor_angle_head', 'concentration']   # odor worms only

# --- immobilized per-worm correlations -------------------------------------
MIN_VALID_SAMPLES = 50           # minimum timepoints valid in both signals
MIN_STD = 1e-10                  # constant reference/neuron -> NaN
UNPAIRED_NEURONS = {'ALA', 'AQR', 'AVG', 'AVL', 'I3', 'I4', 'M1', 'M4', 'M5',
                    'RID', 'RIH', 'RIR', 'RIS', 'RMED', 'RMEV'}

# --- across-worm analyses ----------------------------------------------------
MIN_COMMON_NEURONS = 3           # worms / worm pairs need >= 3 of the common neurons
MIN_WORMS_PER_NEURON = 2         # speed vs -AVA comparison: worms per neuron and group
FM_BEHAVIOR_KEYS_BASE = ['speed', 'headang']
FM_BEHAVIOR_KEYS_STIMULUS = ['speed', 'headang', 'odor_angle_head', 'concentration']
STIMULI = ['DA2', 'IAA1', 'None']

# --- PCA ---------------------------------------------------------------------
N_PCS = 10                       # PCs reported
MAX_PCS = 20                     # PCs fitted
MIN_PCA_NEURONS = 3
MIN_PCA_TIMEPOINTS = 100


# =============================================================================
# Per-worm correlations
# =============================================================================
def compute_fm_correlations(worm):
    """Correlation matrix and neuron-behavior correlations for one freely moving worm.

    Returns a dict with dataset_name, stimulus, neuron_names (raw labels, matrix
    order), corr_matrix, n_neurons, behavior_corr (n_neurons x n_behaviors),
    behavior_names; None if the worm has fewer than 2 recorded atlas neurons.
    """
    activity = filter_traces(worm.activity, worm.time, window=FM_SMOOTH_WINDOW)
    recorded = [n for n in worm.recorded_neuron_names if n[0] == 'a']
    n_neurons = len(recorded)
    if n_neurons < 2:
        return None
    start, end = BOUNDARY_EXCLUDE, activity.shape[0] - BOUNDARY_EXCLUDE
    traces = [activity[start:end, np.where(worm.neuron_names == n)[0][0]] for n in recorded]

    corr_matrix = np.zeros((n_neurons, n_neurons))
    for i in range(n_neurons):
        corr_matrix[i, i] = 1.0
        for j in range(i + 1, n_neurons):
            corr_matrix[i, j] = corr_matrix[j, i] = np.corrcoef(traces[i], traces[j])[0, 1]

    candidates = FM_BEHAVIORS_ALL + (FM_BEHAVIORS_STIMULUS if worm.stimulus != 'None' else [])
    behavior_names, behavior_traces = [], []
    for name in candidates:
        raw = getattr(worm, name, None)
        if raw is None:
            continue
        b = np.array(raw[start:end], dtype=float)
        if not np.any(np.isnan(b)):
            behavior_names.append(name)
            behavior_traces.append(b)
    behavior_corr = np.zeros((n_neurons, len(behavior_names)))
    for ni in range(n_neurons):
        for bi, b in enumerate(behavior_traces):
            behavior_corr[ni, bi] = np.corrcoef(traces[ni], b)[0, 1]

    return {'dataset_name': worm.dataset_name, 'stimulus': worm.stimulus,
            'neuron_names': recorded, 'corr_matrix': corr_matrix, 'n_neurons': n_neurons,
            'behavior_corr': behavior_corr, 'behavior_names': behavior_names}


def _cache_is_current(path):
    """A cache is reused only if it was computed from the current data folder."""
    stamp = path + '.data_dir'
    return os.path.exists(path) and os.path.exists(stamp) and \
        open(stamp, encoding='utf-8').read().strip() == config.DATA_DIR


def _write_stamp(path):
    with open(path + '.data_dir', 'w', encoding='utf-8') as f:
        f.write(config.DATA_DIR)


def _cached(path, compute, recompute):
    if not recompute and _cache_is_current(path):
        return list(np.load(path, allow_pickle=True))
    results = compute()
    np.save(path, np.array(results, dtype=object), allow_pickle=True)
    _write_stamp(path)
    return results


def fm_correlation_results(recompute=False, verbose=True):
    """Per-worm freely moving correlation results (41 worms, fixed order), cached."""
    def compute():
        out = []
        for worm in iter_freely_moving(FREELY_MOVING_WORMS):
            if verbose:
                print(f'  correlations: {worm.dataset_name}')
            r = compute_fm_correlations(worm)
            if r is not None:
                out.append(r)
        return out
    return _cached(config.results_path('correlations', 'fm_correlations.npy'), compute, recompute)


def base_neuron_name(name):
    """NeuroPAL L/R pair name -> class name ('AVAL' -> 'AVA'); unpaired names unchanged."""
    if name in UNPAIRED_NEURONS:
        return name
    if len(name) > 1 and name[-1] in ('L', 'R'):
        return name[:-1]
    return name


def neuropal_concatenated_traces(worm, use_proofread_flags=True):
    """Runs concatenated, letter-only names, L/R pairs averaged; columns sorted by class name."""
    valid = np.array([name.isalpha() for name in worm.neuron_names])
    if use_proofread_flags and worm.proofread_flags is not None:
        valid &= np.array(worm.proofread_flags) != -1
    valid_idx = np.where(valid)[0]
    groups = {}
    for i, idx in enumerate(valid_idx):
        groups.setdefault(base_neuron_name(worm.neuron_names[idx]), []).append(i)
    raw = np.concatenate([worm.traces[r][:, valid_idx] for r in range(worm.n_runs)], axis=0)
    names = sorted(groups)
    traces = np.full((raw.shape[0], len(names)), np.nan)
    for j, name in enumerate(names):
        traces[:, j] = np.nanmean(raw[:, groups[name]], axis=1)
    return traces, names


def ads1046_concatenated_traces(worm, guessed_only=False):
    """Runs concatenated, present atlas columns in column order (no L/R averaging).

    guessed_only: also drop labels without an identity guess (names that are numbers).
    """
    present = np.array([is_raw_label(str(r)) for r in worm.raw_label_names])
    if guessed_only:
        present &= np.array([canonical_is_guessed(str(n)) for n in worm.neuron_names])
    cols = np.where(present)[0]
    traces = np.concatenate([worm.traces[r][:, cols] for r in range(worm.n_runs)], axis=0)
    return traces, [str(worm.neuron_names[i]) for i in cols]


def concatenated_traces(worm):
    """Strain-appropriate concatenated traces (see the two functions above)."""
    if worm.strain == 'NeuroPAL':
        return neuropal_concatenated_traces(worm)
    return ads1046_concatenated_traces(worm)


def reference_signals(worm):
    """Concatenated AVA activity and odor on/off array (None if a run is missing)."""
    ava = None
    if worm.AVA_traces is not None:
        runs = [np.asarray(t) for t in worm.AVA_traces if t is not None and not np.all(np.isnan(t))]
        if len(runs) == worm.n_runs:
            ava = np.concatenate(runs)
    stim = None
    if worm.stimulus_array is not None:
        runs = [s for s in worm.stimulus_array if s is not None]
        if len(runs) == worm.n_runs:
            stim = np.concatenate(runs).astype(float)
    return ava, stim


def _pair_corr(x, y):
    valid = ~(np.isnan(x) | np.isnan(y))
    if valid.sum() < MIN_VALID_SAMPLES:
        return np.nan
    return np.corrcoef(x[valid], y[valid])[0, 1]


def _reference_corr(x, ref):
    valid = ~(np.isnan(x) | np.isnan(ref))
    x, ref = x[valid], ref[valid]
    if len(x) < MIN_VALID_SAMPLES or np.std(ref) < MIN_STD or np.std(x) < MIN_STD:
        return np.nan
    return np.corrcoef(x, ref)[0, 1]


def compute_immobilized_correlations(worm):
    """Correlation matrix and correlations with AVA / odor for one immobilized worm.

    Returns a dict with dataset_name, neuron_names, corr_matrix, corr_ava,
    corr_stimulus, n_neurons, n_timepoints, n_runs; None if < 2 neurons.
    """
    traces, names = concatenated_traces(worm)
    n, T = len(names), traces.shape[0]
    if n < 2:
        return None
    corr = np.full((n, n), np.nan)
    for i in range(n):
        valid_i = ~np.isnan(traces[:, i])
        corr[i, i] = 1.0 if valid_i.sum() >= MIN_VALID_SAMPLES else np.nan
        for j in range(i + 1, n):
            corr[i, j] = corr[j, i] = _pair_corr(traces[:, i], traces[:, j])
    ava, stim = reference_signals(worm)
    corr_ava = np.full(n, np.nan)
    corr_stim = np.full(n, np.nan)
    if ava is not None and len(ava) == T:
        corr_ava = np.array([_reference_corr(traces[:, i], ava) for i in range(n)])
    if stim is not None and len(stim) == T:
        corr_stim = np.array([_reference_corr(traces[:, i], stim) for i in range(n)])
    return {'dataset_name': worm.dataset_name, 'neuron_names': names, 'corr_matrix': corr,
            'corr_ava': corr_ava, 'corr_stimulus': corr_stim, 'n_neurons': n,
            'n_timepoints': T, 'n_runs': worm.n_runs}


def immobilized_correlation_results(strain='NeuroPAL', recompute=False):
    """Per-worm immobilized correlation results for one strain, cached."""
    def compute():
        out = []
        for worm in load_immobilized(strain, verbose=False):
            r = compute_immobilized_correlations(worm)
            if r is not None:
                out.append(r)
        return out
    return _cached(config.results_path('correlations', f'{strain}_correlations.npy'), compute, recompute)


# =============================================================================
# Neuron names across worms
# =============================================================================
def is_unguessed_name(name):
    """Numeric labels (e.g. '16') are consistent across worms but have no identity guess."""
    return str(name).isdigit()


def fm_id_mapping(results, variant='fig4_5', include_unguessed=False):
    """{dataset: {raw label: neuron ID}} for freely moving results.

    variant 'fig4_5'  (fig. 4-5 scripts): IDs as returned by neuron_id_from_index;
                      unguessed labels map to ints and labels missing from the table
                      to 'a<N>', which never match immobilized names.
    variant 'ADS1046' (ADS1046 supplement): IDs as strings; 'a<N>' dropped; numeric
                      (unguessed) IDs dropped unless include_unguessed.
    """
    out = {}
    for r in results:
        m = {}
        for raw in r['neuron_names']:
            nid = neuron_id_from_index(raw)
            if variant == 'fig4_5':
                if nid != '?':
                    m[raw] = nid
            else:
                nid = str(nid)
                if nid == '?' or nid.startswith('a'):
                    continue
                if is_unguessed_name(nid) and not include_unguessed:
                    continue
                m[raw] = nid
        out[r['dataset_name']] = m
    return out


def mapped_names(result, mapping=None):
    """Neuron names of a result, raw labels replaced by IDs where the mapping has one."""
    names = [str(n) for n in result['neuron_names']]
    if mapping is None:
        return names
    return [mapping.get(n, n) for n in names]


def immobilized_id_set(results, include_unguessed=True):
    """All neuron names present in a set of immobilized results."""
    ids = set()
    for r in results:
        for name in r['neuron_names']:
            name = str(name)
            if is_unguessed_name(name) and not include_unguessed:
                continue
            ids.add(name)
    return ids


def results_by_stimulus(results):
    """{'DA2': [...], 'IAA1': [...], 'None': [...]} for freely moving results."""
    groups = {s: [] for s in STIMULI}
    for r in results:
        if r['stimulus'] in groups:
            groups[r['stimulus']].append(r)
    return groups


def fm_id_set(results, mappings):
    """Union of neuron IDs over freely moving results."""
    ids = set()
    for r in results:
        ids.update(mappings.get(r['dataset_name'], {}).values())
    return ids


def fm_id_sets_by_stimulus(results, mappings):
    """{stimulus: union of neuron IDs over that group's worms}."""
    return {s: fm_id_set(rs, mappings) for s, rs in results_by_stimulus(results).items() if rs}


# =============================================================================
# Average matrices, behavior rows, clustering
# =============================================================================
def aligned_matrix(result, common, mapping=None, min_neurons=MIN_COMMON_NEURONS):
    """One worm's correlation matrix placed on the common neuron list (NaN where absent).

    Returns None if fewer than min_neurons of the common neurons are present.
    """
    names = mapped_names(result, mapping)
    available = [n for n in common if n in names]
    if len(available) < min_neurons:
        return None
    idx = [names.index(n) for n in available]
    ci = [common.index(n) for n in available]
    full = np.full((len(common), len(common)), np.nan)
    full[np.ix_(ci, ci)] = result['corr_matrix'][np.ix_(idx, idx)]
    return full


def average_matrix(results, common, mappings=None, min_neurons=MIN_COMMON_NEURONS):
    """nanmean of aligned matrices -> (average, count of worms per entry, stack)."""
    stack = []
    for r in results:
        m = aligned_matrix(r, common, None if mappings is None else mappings.get(r['dataset_name']),
                           min_neurons)
        if m is not None:
            stack.append(m)
    stack = np.array(stack)
    return np.nanmean(stack, axis=0), np.sum(~np.isnan(stack), axis=0), stack


def average_fm_behavior_corr(results, mappings, common, behavior_keys):
    """Average neuron-behavior correlation (n_common x n_keys) across freely moving worms."""
    rows = []
    for r in results:
        names = mapped_names(r, mappings.get(r['dataset_name']))
        full = np.full((len(common), len(behavior_keys)), np.nan)
        for bi, key in enumerate(behavior_keys):
            if key not in r['behavior_names']:
                continue
            src_b = r['behavior_names'].index(key)
            for ni, neuron in enumerate(common):
                if neuron in names:
                    full[ni, bi] = r['behavior_corr'][names.index(neuron), src_b]
        rows.append(full)
    if not rows:
        return np.full((len(common), len(behavior_keys)), np.nan)
    return np.nanmean(rows, axis=0)


def average_immobilized_behavior(results, common):
    """Average [-corr(AVA) ("fictive speed"), corr(odor)] per common neuron."""
    rows = []
    for r in results:
        names = mapped_names(r)
        full = np.full((len(common), 2), np.nan)
        for ni, neuron in enumerate(common):
            if neuron in names:
                i = names.index(neuron)
                if not np.isnan(r['corr_ava'][i]):
                    full[ni, 0] = -r['corr_ava'][i]
                if not np.isnan(r['corr_stimulus'][i]):
                    full[ni, 1] = r['corr_stimulus'][i]
        rows.append(full)
    if not rows:
        return np.full((len(common), 2), np.nan)
    return np.nanmean(rows, axis=0)


def cluster_order(corr_matrix):
    """Leaf order of average-linkage clustering on 1 - |r| (NaN treated as r = 0)."""
    c = np.nan_to_num(corr_matrix, nan=0.0)
    d = 1 - np.abs(c)
    d = (d + d.T) / 2
    np.fill_diagonal(d, 0)
    return leaves_list(linkage(squareform(d, checks=False), method='average'))


# =============================================================================
# Distances between worms
# =============================================================================
def normalized_frobenius_distance(mat1, mat2):
    """||A - B||_F / n."""
    return np.linalg.norm(mat1 - mat2, 'fro') / mat1.shape[0]


def pairwise_distances(results1, results2, common, mappings1=None, mappings2=None,
                       min_neurons=MIN_COMMON_NEURONS):
    """Distances between all worm pairs (within a group if results1 is results2).

    Each pair is compared on the common neurons present in both worms (>= min_neurons).
    """
    pairs = combinations(results1, 2) if results1 is results2 else \
        ((a, b) for a in results1 for b in results2)
    common = set(common)
    out = []
    for r1, r2 in pairs:
        n1 = mapped_names(r1, None if mappings1 is None else mappings1.get(r1['dataset_name']))
        n2 = mapped_names(r2, None if mappings2 is None else mappings2.get(r2['dataset_name']))
        shared = sorted(set(n1) & set(n2) & common, key=str)
        if len(shared) < min_neurons:
            continue
        i1 = [n1.index(n) for n in shared]
        i2 = [n2.index(n) for n in shared]
        out.append(normalized_frobenius_distance(r1['corr_matrix'][np.ix_(i1, i1)],
                                                 r2['corr_matrix'][np.ix_(i2, i2)]))
    return np.array(out)


def significance_stars(p, ns='n.s.'):
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ns


def mann_whitney_pairs(groups, labels, pairs=None):
    """Two-sided Mann-Whitney U for group pairs (all pairs by default).

    Returns a list of dicts (group_1, group_2, n_1, n_2, U, p, stars); empty groups skipped.
    """
    pairs = list(combinations(range(len(groups)), 2)) if pairs is None else pairs
    rows = []
    for i, j in pairs:
        if len(groups[i]) == 0 or len(groups[j]) == 0:
            continue
        u, p = mannwhitneyu(groups[i], groups[j], alternative='two-sided')
        rows.append({'group_1': labels[i], 'group_2': labels[j], 'n_1': len(groups[i]),
                     'n_2': len(groups[j]), 'U': u, 'p': p, 'stars': significance_stars(p)})
    return rows


# =============================================================================
# Freely moving speed correlation vs immobilized AVA anti-correlation
# =============================================================================
def fm_speed_correlations(results, mappings):
    """{neuron ID: [corr(neuron, speed) per odor worm]} (raw 'a<N>' labels skipped)."""
    out = {}
    for r in results:
        if 'speed' not in r['behavior_names'] or r['stimulus'] == 'None':
            continue
        si = r['behavior_names'].index('speed')
        for i, name in enumerate(mapped_names(r, mappings.get(r['dataset_name'], {}))):
            if isinstance(name, str) and name[0] == 'a':
                continue
            v = r['behavior_corr'][i, si]
            if not np.isnan(v):
                out.setdefault(name, []).append(v)
    return out


def immobilized_ava_correlations(results, include_unguessed=True):
    """{neuron: [-corr(neuron, AVA) per immobilized worm]}."""
    out = {}
    for r in results:
        for i, name in enumerate(mapped_names(r)):
            if is_unguessed_name(name) and not include_unguessed:
                continue
            v = r['corr_ava'][i]
            if not np.isnan(v):
                out.setdefault(name, []).append(-v)
    return out


def neurons_in_all(*groups, min_worms=MIN_WORMS_PER_NEURON, sort_by=None):
    """Neurons with >= min_worms values in every group, sorted by the mean of ``sort_by``."""
    common = sorted(set.intersection(*[set(g) for g in groups]))
    keep = [n for n in common if all(len(g[n]) >= min_worms for g in groups)]
    sort_by = groups[-1] if sort_by is None else sort_by
    keep.sort(key=lambda n: np.mean(sort_by[n]))
    return keep


def per_neuron_mann_whitney(fm_corr, imm_corr, neurons):
    """Per-neuron two-sided Mann-Whitney U: FM corr(speed) vs immobilized -corr(AVA)."""
    rows = []
    for n in neurons:
        u, p = mannwhitneyu(fm_corr[n], imm_corr[n], alternative='two-sided')
        rows.append({'neuron': n, 'n_fm': len(fm_corr[n]), 'n_imm': len(imm_corr[n]),
                     'mean_fm': np.mean(fm_corr[n]), 'mean_imm': np.mean(imm_corr[n]),
                     'U': u, 'p': p, 'stars': significance_stars(p, ns='ns')})
    return rows


# =============================================================================
# PCA: cumulative variance explained
# =============================================================================
def fm_pca_cumulative_variance(worm):
    """Cumulative % variance of the first N_PCS PCs (recorded neurons, smoothed, z-scored).

    Unlike the correlation matrices, all recorded columns are used (also those
    without an atlas label).
    """
    activity = filter_traces(worm.activity, worm.time, window=FM_SMOOTH_WINDOW)
    cols = np.where(np.any(np.isfinite(activity), axis=0))[0]
    recorded = np.array([i in worm.recorded_neuron_indices for i in cols])
    traces = activity[BOUNDARY_EXCLUDE:-BOUNDARY_EXCLUDE, cols][:, recorded]
    z = scipy_zscore(traces, axis=0, nan_policy='omit')
    pca = PCA(n_components=min(MAX_PCS, z.shape[1]), svd_solver='full', random_state=0).fit(z)
    return np.cumsum(pca.explained_variance_ratio_[:N_PCS]) * 100


def fm_pca_results(recompute=False, stimuli=('DA2', 'IAA1')):
    """{dataset: cumulative variance} for freely moving odor worms, cached."""
    path = config.results_path('correlations', 'fm_pca_cumulative_variance.npy')
    if not recompute and _cache_is_current(path):
        return np.load(path, allow_pickle=True).item()
    out = {w.dataset_name: fm_pca_cumulative_variance(w)
           for w in iter_freely_moving(FREELY_MOVING_WORMS, stimuli=stimuli)}
    np.save(path, out, allow_pickle=True)
    _write_stamp(path)
    return out


def immobilized_pca_cumulative_variance(traces):
    """Cumulative % variance for concatenated immobilized traces (rows with any NaN dropped).

    Returns None for < 3 neurons or < 100 complete timepoints.
    """
    if traces.shape[1] < MIN_PCA_NEURONS:
        return None
    clean = traces[~np.any(np.isnan(traces), axis=1)]
    if clean.shape[0] < MIN_PCA_TIMEPOINTS:
        return None
    z = scipy_zscore(clean, axis=0, nan_policy='omit')
    n = min(MAX_PCS, z.shape[1], z.shape[0] - 1)
    pca = PCA(n_components=n, svd_solver='full', random_state=0).fit(z)
    return np.cumsum(pca.explained_variance_ratio_[:N_PCS]) * 100


def immobilized_pca_results(strain):
    """{dataset: cumulative variance}. NeuroPAL: L/R averaged; ADS1046: guessed labels only."""
    out = {}
    for worm in load_immobilized(strain, verbose=False):
        if strain == 'NeuroPAL':
            traces, _ = neuropal_concatenated_traces(worm)
        else:
            traces, _ = ads1046_concatenated_traces(worm, guessed_only=True)
        cum = immobilized_pca_cumulative_variance(traces)
        if cum is not None:
            out[worm.dataset_name] = cum
    return out


# =============================================================================
# NeuroPAL average vs individual ADS1046 worms
# =============================================================================
def neuropal_average_vs_ads1046(neuropal_results, ads_results):
    """Is the ADS1046 correlation structure the NeuroPAL one, only weaker?

    Common neurons: NeuroPAL x ADS1046 (identified names only). Returns the
    common list, the NeuroPAL average and its cluster order, the individual ADS1046
    matrices, and: median |r| (off-diagonal) of the NeuroPAL average, of each NeuroPAL
    worm and of the ADS1046 average; per ADS1046 worm the median |r|, the pattern
    correlation with the NeuroPAL average and the slope of a linear fit
    (ADS1046 r vs NeuroPAL average r) over shared entries.
    """
    common = sorted(n for n in immobilized_id_set(neuropal_results) & immobilized_id_set(ads_results)
                    if not n.isdigit())
    np_mats = np.array([aligned_matrix(r, common, min_neurons=0) for r in neuropal_results])
    avg_np = np.nanmean(np_mats, axis=0)
    ads_mats = {r['dataset_name']: aligned_matrix(r, common, min_neurons=0) for r in ads_results}
    tri = np.triu_indices(len(common), k=1)

    def offdiag(m):
        v = m[tri]
        return v[~np.isnan(v)]

    np_indiv = [np.median(np.abs(offdiag(m))) for m in np_mats]
    ads_avg = np.nanmean(np.array(list(ads_mats.values())), axis=0)
    per_worm = []
    for name, m in ads_mats.items():
        a, b = m[tri], avg_np[tri]
        ok = ~(np.isnan(a) | np.isnan(b))
        per_worm.append({'dataset_name': name, 'median_abs_r': np.median(np.abs(offdiag(m))),
                         'pattern_corr': np.corrcoef(a[ok], b[ok])[0, 1],
                         'slope': np.polyfit(b[ok], a[ok], 1)[0]})
    return {'common': common, 'average_neuropal': avg_np, 'order': cluster_order(avg_np),
            'ads1046_matrices': ads_mats,
            'median_abs_r_neuropal_average': np.median(np.abs(offdiag(avg_np))),
            'median_abs_r_neuropal_individuals': np_indiv,
            'median_abs_r_ads1046_average': np.median(np.abs(offdiag(ads_avg))),
            'ads1046_worms': per_worm}
