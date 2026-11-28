"""Olfactory circuit analyses (fig. 7).

All functions start from the per-worm freely moving correlation results
(``correlations.fm_correlation_results()``: Pearson r between smoothed,
edge-trimmed traces of recorded neurons, and with behavior) and a
``worm_meta`` dict {dataset_name: {'stimulus': ..., 'recorded_neuron_names': ...}}
(see ``freely_moving_metadata``).

AWA correlation with other neurons
    awa_correlations           per-worm r(AWA, X) for neurons X recorded in at least one
                               worm of every stimulus group (DA2, IAA1, None);
                               worms need >= 3 of those neurons.
    filter_min_worms           keep neurons with >= MIN_WORMS worms in every group.
    pairwise_mannwhitney       two-sided Mann-Whitney U per neuron between groups
                               (no multiple-comparison correction), DA vs None,
                               IAA vs None, DA vs IAA, and odor (DA+IAA) vs None.

Correlation panels (speed, AVA, AIY, AIB)
    collect_speed_correlations / collect_neuron_correlations
                               r with speed (signed velocity) or with a target neuron,
                               per stimulus, for recorded identified neurons
                               (union over worms); filter_separate / filter_combined
                               apply MIN_WORMS per stimulus or to odor/none.

Connectome
    awa_significance           neuron classes whose AWA correlation differs between
                               DA and IAA ('purple') or between an odor and None
                               ('black'); no MIN_WORMS filter.
    load_varshney / merge_lr / load_witvliet_union
                               connectome adjacency matrices (gap junctions, chemical).
    signal_flow_layout         Varshney et al. 2011 layout: y = signal-flow depth,
                               x = 2nd eigenvector of the normalised Laplacian.
    color_connectome_nodes     node classes for the significance figure.
    aib_partners               chemical presynaptic / gap-junction partners of AIB.
"""
import os

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import mannwhitneyu

from . import config
from .neuron_ids import neuron_id_from_index

STIMULI = ['DA2', 'IAA1', 'None']
STIM_PAIRS = [('DA2', 'None'), ('IAA1', 'None'), ('DA2', 'IAA1')]
MIN_WORMS = 3           # per group, for the box-plot panels
MIN_COMMON_NEURONS = 3  # per worm, for aligning correlation matrices
ALPHA = 0.05
TARGET = 'AWA'
NEURON_TARGETS = ['AVA', 'AIY', 'AIB']

# Witvliet et al. 2021 datasets 7 and 8 (adults); non-neuronal nodes excluded
WITVLIET_FILES = ['witvliet_2020_7.csv', 'witvliet_2020_8.csv']
WITVLIET_EXCLUDE = ('BWM', 'CEPsh', 'GLR', 'CAN')
# Varshney et al. 2011 self-connections removed before computing the layout
VARSHNEY_SELF_LOOPS = [94, 106, 216]

# Neuron sets highlighted in the figure panels (display only)
AIB_PRESYNAPTIC_NEURONS = {
    'ADA', 'ADF', 'ADL', 'AIA', 'AIN', 'AIY', 'AIZ', 'AQR', 'ASE', 'ASG',
    'ASH', 'ASI', 'ASK', 'AVH', 'AVK', 'AWA', 'AWC', 'BAG', 'DVC', 'FLP',
    'IL2V', 'PVP', 'PVT', 'RIB', 'RIC', 'RIF', 'RIG', 'RIM', 'RIS', 'RMF',
    'RMG', 'SAAV', 'SDQ', 'URX', 'URYV',
}
CUSTOM_CONNECTOME_NEURONS = [
    'AVE', 'AFD', 'RIG', 'RIM', 'RIS', 'RIV', 'RME', 'DVC', 'FLP', 'PVT',
    'ADA', 'ADL', 'AIA', 'AIN', 'AIZ', 'ASE', 'ASG', 'ASH', 'ASI', 'ASK',
    'AVK', 'AWC', 'BAG', 'PVP', 'RIC', 'SDQ', 'RIB', 'RMF', 'AIB',
]
SPEED_CONNECTOME_NEURONS = ['RID', 'IL1', 'RMDV']


# =============================================================================
# Inputs
# =============================================================================
def freely_moving_metadata(worms):
    """{dataset_name: {'stimulus', 'recorded_neuron_names'}} from an iterable of worms."""
    return {w.dataset_name: {'stimulus': w.stimulus,
                             'recorded_neuron_names': None if w.recorded_neuron_names is None
                             else list(w.recorded_neuron_names)}
            for w in worms}


def results_by_stimulus(results, worm_meta):
    out = {s: [] for s in STIMULI}
    for r in results:
        stim = worm_meta.get(r['dataset_name'], {}).get('stimulus')
        if stim in out:
            out[stim].append(r)
    return out


# =============================================================================
# AWA correlation with other neurons
# =============================================================================
def _id_mapping(result):
    return {n: str(neuron_id_from_index(n)) for n in result['neuron_names']}


def _aligned_matrices(results, mappings, common):
    mats = []
    for r in results:
        m = mappings[r['dataset_name']]
        names = [m.get(n, n) for n in r['neuron_names']]
        available = [n for n in common if n in names]
        if len(available) >= MIN_COMMON_NEURONS:
            idx = [names.index(n) for n in available]
            full = np.full((len(common), len(common)), np.nan)
            cidx = [common.index(n) for n in available]
            full[np.ix_(cidx, cidx)] = r['corr_matrix'][np.ix_(idx, idx)]
            mats.append(full)
    return np.array(mats)


def awa_correlations(results, worm_meta, target=TARGET):
    """Per-worm correlation of ``target`` with every other common neuron.

    Common neurons = neuron IDs recorded in at least one worm of each of DA2, IAA1
    and None. Returns (other_neurons, {stimulus: array [n_worms, n_neurons]}),
    NaN where a worm lacks the pair. Digit-only (unguessed) IDs are excluded.
    """
    by_stim = results_by_stimulus(results, worm_meta)
    mappings = {r['dataset_name']: _id_mapping(r) for r in results}
    ids = {s: set().union(*[set(mappings[r['dataset_name']].values()) for r in rs]) for s, rs in by_stim.items()}
    common = sorted(ids['DA2'] & ids['IAA1'] & ids['None'])
    mats = {s: _aligned_matrices(rs, mappings, common) for s, rs in by_stim.items()}
    t = common.index(target)
    others = [n for n in common if n != target and not n.isdigit()]
    oidx = [common.index(n) for n in others]
    return others, {s: mats[s][:, t, oidx] for s in STIMULI}


def filter_min_worms(neurons, corr, min_worms=MIN_WORMS):
    """Keep neurons with >= min_worms finite values in every group of ``corr``."""
    keep = [i for i in range(len(neurons)) if all(np.sum(~np.isnan(c[:, i])) >= min_worms for c in corr.values())]
    return [neurons[i] for i in keep], {s: c[:, keep] for s, c in corr.items()}


def _mwu(v1, v2):
    v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
    v1, v2 = v1[~np.isnan(v1)], v2[~np.isnan(v2)]
    if len(v1) >= 2 and len(v2) >= 2:
        return mannwhitneyu(v1, v2, alternative='two-sided')[1]
    return np.nan


def pairwise_mannwhitney(neurons, corr, pairs=STIM_PAIRS):
    """DataFrame of per-neuron p-values for each pair of groups, plus medians and counts.

    ``corr``: {group: array [n_worms, n_neurons]} or {group: list of per-neuron arrays}.
    """
    def col(group, i):
        c = corr[group]
        return np.asarray(c[:, i] if isinstance(c, np.ndarray) else c[i], float)

    rows = []
    for i, n in enumerate(neurons):
        row = {'neuron': n}
        for g in corr:
            v = col(g, i)
            v = v[~np.isnan(v)]
            row[f'n_{g}'] = len(v)
            row[f'median_{g}'] = np.median(v) if len(v) else np.nan
        for a, b in pairs:
            row[f'p_{a}_vs_{b}'] = _mwu(col(a, i), col(b, i))
        rows.append(row)
    return pd.DataFrame(rows)


def pool_odor(corr):
    """{'Odor': DA2+IAA1 rows, 'None': None rows} from per-stimulus arrays."""
    return {'Odor': np.concatenate([corr['DA2'], corr['IAA1']], axis=0), 'None': corr['None']}


# =============================================================================
# Correlation panels (speed, AVA, AIY, AIB)
# =============================================================================
def _recorded_mapping(result, worm_meta):
    rec = worm_meta.get(result['dataset_name'], {}).get('recorded_neuron_names')
    recorded_ids = set() if rec is None else {str(neuron_id_from_index(n)) for n in rec}
    mapping = {}
    for n in result['neuron_names']:
        nid = str(neuron_id_from_index(n))
        if nid != '?' and not nid.isdigit() and nid in recorded_ids:
            mapping[n] = nid
    return [str(mapping.get(n, n)) for n in result['neuron_names']]


def collect_speed_correlations(results, worm_meta, behavior='speed'):
    """{stimulus: {neuron ID: [r with behavior per worm]}} for recorded identified neurons."""
    out = {s: {} for s in STIMULI}
    for r in results:
        if 'behavior_corr' not in r or behavior not in list(r.get('behavior_names', [])):
            continue
        stim = worm_meta.get(r['dataset_name'], {}).get('stimulus')
        if stim not in out:
            continue
        b = list(r['behavior_names']).index(behavior)
        for i, name in enumerate(_recorded_mapping(r, worm_meta)):
            if name[0] == 'a':
                continue
            v = r['behavior_corr'][i, b]
            if not np.isnan(v):
                out[stim].setdefault(name, []).append(v)
    return out


def collect_neuron_correlations(results, worm_meta, target):
    """{stimulus: {neuron ID: [r with ``target`` per worm]}} for recorded identified neurons."""
    out = {s: {} for s in STIMULI}
    for r in results:
        stim = worm_meta.get(r['dataset_name'], {}).get('stimulus')
        if stim not in out:
            continue
        names = _recorded_mapping(r, worm_meta)
        if target not in names:
            continue
        t = names.index(target)
        for i, name in enumerate(names):
            if name[0] == 'a' or name == target:
                continue
            v = r['corr_matrix'][t, i]
            if not np.isnan(v):
                out[stim].setdefault(name, []).append(v)
    return out


def to_lists(corr_by_stimulus):
    """(neurons, {stimulus: [array per neuron]}) over the union of neurons."""
    neurons = sorted(set().union(*[d.keys() for d in corr_by_stimulus.values()]))
    return neurons, {s: [np.array(corr_by_stimulus[s].get(n, [])) for n in neurons] for s in STIMULI}


def filter_separate(neurons, lists, min_worms=MIN_WORMS):
    """Keep neurons with >= min_worms worms in each of DA2, IAA1 and None."""
    keep = [i for i in range(len(neurons)) if all(len(lists[s][i]) >= min_worms for s in STIMULI)]
    return [neurons[i] for i in keep], {s: [lists[s][i] for i in keep] for s in STIMULI}


def filter_combined(neurons, lists, min_worms=MIN_WORMS):
    """Keep neurons with >= min_worms worms in odor (DA2+IAA1) and in None."""
    keep = [i for i in range(len(neurons))
            if len(lists['DA2'][i]) + len(lists['IAA1'][i]) >= min_worms and len(lists['None'][i]) >= min_worms]
    return [neurons[i] for i in keep], {s: [lists[s][i] for i in keep] for s in STIMULI}


def pool_odor_lists(lists):
    return {'Odor': [np.concatenate([a, b]) for a, b in zip(lists['DA2'], lists['IAA1'])], 'None': lists['None']}


def sort_by_median_odor(neurons, lists):
    """Neuron order by descending median of pooled DA2+IAA1 values (figure order)."""
    med = [np.nanmedian(np.concatenate([lists['DA2'][i], lists['IAA1'][i]]))
           if len(lists['DA2'][i]) + len(lists['IAA1'][i]) else 0 for i in range(len(neurons))]
    return list(np.argsort(med)[::-1])


# =============================================================================
# Connectome
# =============================================================================
def awa_significance(results, worm_meta, alpha=ALPHA):
    """{neuron ID: (sig DA vs IAA, sig odor vs None)} for all common neurons (no MIN_WORMS filter).

    'odor vs None' = p(DA vs None) < alpha or p(IAA vs None) < alpha.
    """
    neurons, corr = awa_correlations(results, worm_meta)
    p = pairwise_mannwhitney(neurons, corr)
    out = {}
    for _, row in p.iterrows():
        sig_di = not np.isnan(row['p_DA2_vs_IAA1']) and row['p_DA2_vs_IAA1'] < alpha
        sig_o = any(not np.isnan(row[k]) and row[k] < alpha for k in ['p_DA2_vs_None', 'p_IAA1_vs_None'])
        out[row['neuron']] = (sig_di, sig_o)
    return out


def load_varshney(connectome_dir=None):
    """Varshney et al. 2011 hermaphrodite connectome: (labels, types, Ag gap, Ac chemical)."""
    d = connectome_dir or config.CONNECTOME_DIR
    conn = sio.loadmat(config.require(os.path.join(d, 'ConnOrdered_040903.mat'), 'connectome'))
    types = sio.loadmat(config.require(os.path.join(d, 'NeuronTypeOrdered_040903.mat'), 'connectome'))

    def dense(m):
        return m.toarray() if hasattr(m, 'toarray') else np.array(m, dtype=float)

    Ag, Ac = dense(conn['Ag_t_ordered']), dense(conn['A_init_t_ordered'])
    for i in VARSHNEY_SELF_LOOPS:
        Ag[i, i] = 0
    labels = [str(x[0]) for x in conn['Neuron_ordered'].flatten()]
    classes = [str(x[0]) for x in types['NeuronType_ordered'].flatten()]
    return labels, classes, Ag, Ac


def _merge_adjacency(A, full_to_merged, n_out):
    out = np.zeros((n_out, n_out))
    for i, j in zip(*np.nonzero(A)):
        out[full_to_merged[i], full_to_merged[j]] += A[i, j]
    return out


def merge_lr(labels, Ag, Ac, label_to_class):
    """Merge nodes by ``label_to_class`` (edges summed, self-loops removed).

    Returns (merged_labels in first-occurrence order, Ag_m, Ac_m).
    """
    merged, seen = [], set()
    for l in labels:
        c = label_to_class(l)
        if c not in seen:
            seen.add(c)
            merged.append(c)
    idx = {c: i for i, c in enumerate(merged)}
    f2m = np.array([idx[label_to_class(l)] for l in labels])
    Ag_m, Ac_m = _merge_adjacency(Ag, f2m, len(merged)), _merge_adjacency(Ac, f2m, len(merged))
    np.fill_diagonal(Ag_m, 0)
    np.fill_diagonal(Ac_m, 0)
    return merged, Ag_m, Ac_m


def varshney_lr_class(label):
    """L/R-merged Varshney class: strip any trailing L or R."""
    return label[:-1] if len(label) > 1 and label[-1] in ('L', 'R') else label


def _witvliet_adjacency(csv_path):
    df = pd.read_csv(csv_path, sep='\t')
    neurons = sorted(n for n in set(df['pre']) | set(df['post']) if not n.startswith(WITVLIET_EXCLUDE))
    keep = set(neurons)
    df = df[df['pre'].isin(keep) & df['post'].isin(keep)]
    idx = {n: i for i, n in enumerate(neurons)}
    Ag, Ac = np.zeros((len(neurons),) * 2), np.zeros((len(neurons),) * 2)
    for pre, post, typ, w in zip(df['pre'], df['post'], df['type'], df['synapses']):
        i, j = idx[pre], idx[post]
        if typ == 'electrical':
            Ag[i, j] += w
            Ag[j, i] += w
        else:
            Ac[i, j] += w
    return neurons, Ag, Ac


def load_witvliet_union(connectome_dir=None):
    """Union (element-wise max) of Witvliet datasets 7 and 8 with L/R pairs merged.

    Only labels with both an L and an R version are merged. Returns
    (merged_labels, Ag_m, Ac_m).
    """
    d = connectome_dir or config.CONNECTOME_DIR
    parts = [_witvliet_adjacency(config.require(os.path.join(d, f), 'connectome')) for f in WITVLIET_FILES]
    labels = sorted(set().union(*[set(p[0]) for p in parts]))
    pos = {l: i for i, l in enumerate(labels)}
    Ag, Ac = np.zeros((len(labels),) * 2), np.zeros((len(labels),) * 2)
    for names, ag, ac in parts:
        ix = np.array([pos[n] for n in names])
        Ag[np.ix_(ix, ix)] = np.maximum(Ag[np.ix_(ix, ix)], ag)
        Ac[np.ix_(ix, ix)] = np.maximum(Ac[np.ix_(ix, ix)], ac)
    label_set = set(labels)
    paired = {l[:-1] for l in labels
              if (l.endswith('L') and l[:-1] + 'R' in label_set) or (l.endswith('R') and l[:-1] + 'L' in label_set)}
    return merge_lr(labels, Ag, Ac, lambda l: l[:-1] if l.endswith(('L', 'R')) and l[:-1] in paired else l)


def signal_flow_layout(Ag, Ac):
    """(x, z, edges): Laplacian-eigenvector x, signal-flow depth z, and the (i, j) edges with C > 0.

    The figures plot -x for the L/R-separate Varshney and the Witvliet layouts
    and +x for the L/R-merged Varshney layout.
    """
    A = Ag + Ac
    C = (A + A.T) / 2
    deg = C.sum(axis=1)
    L = np.diag(deg) - C
    z = np.linalg.pinv(L) @ (C * np.sign(A - A.T)).sum(axis=1)
    d = np.diag(1.0 / np.sqrt(np.where(deg > 0, deg, 1)))
    x = d @ np.linalg.eigh(d @ L @ d)[1][:, 1]
    return x, z, np.array(np.where(C > 0)).T


def color_connectome_nodes(labels, significance, merged=True, target=TARGET):
    """{node index: 'gold' | 'both' | 'purple' | 'black'} for the significance figure.

    merged=False (L/R-separate Varshney): a neuron ID colours every label equal to it
    or to it plus one character; 'both' is shown as purple.
    """
    color = {}
    if merged:
        idx = {l: i for i, l in enumerate(labels)}
        for name, (sig_di, sig_o) in significance.items():
            if name not in idx:
                continue
            if sig_di and sig_o:
                color[idx[name]] = 'both'
            elif sig_di:
                color[idx[name]] = 'purple'
            elif sig_o:
                color[idx[name]] = 'black'
        if target in idx:
            color[idx[target]] = 'gold'
        return color
    cls_idx = {}
    for i, l in enumerate(labels):
        for c in [l, l[:-1]]:
            cls_idx.setdefault(c, []).append(i)
    for name, (sig_di, sig_o) in significance.items():
        c = 'purple' if sig_di else ('black' if sig_o else None)
        if c is None:
            continue
        for i in cls_idx.get(name, []):
            color[i] = c
    for i in cls_idx.get(target, []):
        color[i] = 'gold'
    return color


def aib_partners(labels, Ag_m, Ac_m, target='AIB'):
    """{'presynaptic_only', 'gap_only', 'both'}: sorted labels of AIB's connectome partners."""
    a = labels.index(target)
    chem = set(np.where(Ac_m[:, a] > 0)[0]) - {a}
    gap = (set(np.where(Ag_m[:, a] > 0)[0]) | set(np.where(Ag_m[a, :] > 0)[0])) - {a}
    name = lambda s: [labels[i] for i in sorted(s)]
    return {'presynaptic_only': name(chem - gap), 'gap_only': name(gap - chem), 'both': name(chem & gap)}
