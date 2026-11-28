"""Linear models predicting AIB activity from other neurons (fig. 8).

Model
-----
AIB(t) = b0 + sum_i b_i * X_i(t), with predictors X_i:

    ava_only         AVA                                         ordinary least squares
    ava_awa/ava_awc  AVA + AWA / AVA + AWC                       OLS (from the second-neuron screen)
    two              AVA + best second neuron (screen rank 1)    OLS
    presynaptic      neurons presynaptic to AIB (no AVA)         ElasticNetCV
    presynaptic_gap  presynaptic + gap-junction partners         ElasticNetCV
    connected        all neurons connected to AIB (incl. AVA)    ElasticNetCV
    all              every available neuron except AIB           ElasticNetCV

ElasticNetCV: l1_ratio = linspace(0.001, 1, 50), alphas = logspace(-5, 1, 50),
5-fold (contiguous, unshuffled) CV on the training samples, max_iter 10000.
The curated lists come from the Witvliet et al. 2020 connectome (datasets 7 and 8,
union, L/R collapsed).

Second-neuron screen: AIB ~ AVA + X for every other neuron X; neurons are ranked
by the median test correlation over worms (at least MIN_WORMS worms).

Within-worm score: Pearson r between AIB and the prediction on held-out samples.
Cross-worm transfer: the coefficients fitted in worm i are applied to the traces
of worm j (all ordered pairs i != j; for multi-neuron models only the features
both worms have are used, without refitting).

Three dataset families, fit independently (nothing is transferred between them):

    freely moving   traces = activity[100:-100] smoothed with a size-11 moving
                    average; samples kept where AIB, AVA and every recorded neuron
                    of the worm are finite; test = central quarter of the samples
                    (eighths 4-5), train = the rest; worms grouped by stimulus
                    (odor = DA2 + IAA1, no odor = None) for ranking (odor group),
                    transfer (within a group) and summaries. Transfer r is computed
                    on the whole target trace. MIN_WORMS = 10.
    NeuroPAL        per run: L/R average of the z-scored traces, moving average
                    of 11 samples; runs concatenated; samples where AIB and AVA are
                    finite (candidates that are not finite there are dropped);
                    train = runs 1 and 3, test = run 2. Transfer r is computed on
                    the target's test run. MIN_WORMS = 3.
    ADS1046         as NeuroPAL but single columns (no L/R) and a 6-sample moving
                    average (same duration as 11 samples at the NeuroPAL frame rate).

``time_lookup`` (immobilized) maps each worm to the times of the samples used
for the AVA-only fit (AIB & AVA finite). The original NeuroPAL script built it with
a stricter mask (all candidate neurons finite) that did not match the fitted
samples for 4 worms; the ADS1046 script already used the AIB & AVA mask, which
is used here for both.

A difference-of-exponentials convolution model (``run_convolution_model``) is
fit to the freely moving data as a comparison.
"""
from collections import defaultdict

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.metrics import r2_score

from .neuron_ids import get_neuron_id_label, is_raw_label

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
ALPHAS = np.logspace(-5, 1, 50)
L1_RATIOS = np.linspace(0.001, 1, 50)
N_TOP_NEURONS = 5
MIN_SAMPLES = 100           # valid samples needed per worm
MIN_SPLIT_SAMPLES = 50      # samples needed in train and in test

FM_TRIM = 100               # frames removed at each end (freely moving)
FM_SMOOTH = 11              # moving-average window (frames)
FM_MIN_WORMS = 10
FM_STIMULI = ['DA2', 'IAA1', 'None']
ODOR_STIMULI = ['DA2', 'IAA1']
NO_ODOR_STIMULI = ['None']
STIM_GROUPS = [('Odor', ODOR_STIMULI), ('No odor', NO_ODOR_STIMULI)]

IMM_MIN_WORMS = 3
NEUROPAL_SMOOTH = 11
ADS1046_SMOOTH = max(1, round(11 * 0.40 / 0.75))   # = 6, same duration at ~0.75 s/frame
TRAIN_RUNS = [0, 2]
TEST_RUN = 1

KERNEL_LEN = 100            # convolution model: kernel length (frames)
KERNEL_INIT = [(0.05, 0.15), (0.02, 0.1), (0.1, 0.3), (0.01, 0.05), (0.03, 0.5)]
KERNEL_BOUNDS = [(1e-3, 2.0), (1e-3, 2.0)]

# Witvliet 2020 union connectome (datasets 7 & 8), L/R collapsed
PRESYNAPTIC_NEURON_NAMES = [
    'ADA', 'ADF', 'ADL', 'AIA', 'AIN', 'AIY', 'AIZ', 'AQR', 'ASE', 'ASG',
    'ASH', 'ASI', 'ASK', 'AVH', 'AVK', 'AWA', 'AWC', 'BAG', 'DVC', 'FLP',
    'IL2V', 'PVP', 'PVT', 'RIB', 'RIC', 'RIF', 'RIG', 'RIM', 'RIS', 'RMF',
    'RMG', 'SAAV', 'SDQ', 'URX', 'URYV',
]
PRESYNAPTIC_GAP_NEURON_NAMES = [
    'ADA', 'ADF', 'ADL', 'AIA', 'AIN', 'AIY', 'AIZ', 'AQR', 'ASE', 'ASG',
    'ASH', 'ASI', 'ASK', 'AVE', 'AVH', 'AVK', 'AWA', 'AWC', 'BAG', 'DVC',
    'FLP', 'IL2V', 'PVP', 'PVT', 'RIB', 'RIC', 'RIF', 'RIG', 'RIM', 'RIS',
    'RIV', 'RMED', 'RMF', 'RMG', 'SAAV', 'SDQ', 'URX', 'URYV',
]
CONNECTED_NEURON_NAMES = [
    'ADA', 'ADF', 'ADL', 'AIA', 'AIN', 'AIY', 'AIZ', 'AQR', 'ASE', 'ASG',
    'ASH', 'ASI', 'ASK', 'AUA', 'AVA', 'AVB', 'AVE', 'AVH', 'AVK', 'AWA',
    'AWC', 'BAG', 'DVA', 'DVC', 'FLP', 'IL2V', 'PVP', 'PVT', 'RIA', 'RIB',
    'RIC', 'RIF', 'RIG', 'RIM', 'RIS', 'RIV', 'RMED', 'RMF', 'RMG', 'SAAD',
    'SAAV', 'SDQ', 'SIAD', 'SIBV', 'SMDD', 'SMDV', 'URX', 'URYV',
]
CURATED_LISTS = {'presynaptic': PRESYNAPTIC_NEURON_NAMES,
                 'presynaptic_gap': PRESYNAPTIC_GAP_NEURON_NAMES,
                 'connected': CONNECTED_NEURON_NAMES}

MULTI_CONDITIONS = ['ava_only', 'two', 'presynaptic', 'presynaptic_gap', 'connected', 'all']
SUMMARY_KEYS = ['ava_only', 'ava_awa', 'ava_awc', 'two', 'presynaptic', 'presynaptic_gap',
                'connected', 'all']
PLOT_CONDITIONS = ['ava_only', 'ava_awa', 'ava_awc', 'presynaptic', 'all']   # shown in the paper
HIGHLIGHT_COLORS = {'AWA': '#fd5025', 'AWC': '#06cc48'}
CONDITION_COLORS = {'ava_only': '#555555', 'two': '#3498db', 'presynaptic': '#27ae60',
                    'presynaptic_gap': '#2ecc71', 'connected': '#e67e22', 'all': '#9b59b6'}


# ---------------------------------------------------------------------------
# Dataset families: how traces, splits and neuron lists are built
# ---------------------------------------------------------------------------
def _eighths_split(n_samples):
    """Test = samples [3n/8, 5n/8), train = the rest."""
    eighth = n_samples // 8
    test_idx = np.arange(3 * eighth, 5 * eighth)
    train_idx = np.concatenate([np.arange(0, 3 * eighth), np.arange(5 * eighth, n_samples)])
    return train_idx, test_idx


def _run_split(run_labels_valid):
    test_idx = np.where(run_labels_valid == TEST_RUN)[0]
    train_idx = np.where(np.isin(run_labels_valid, TRAIN_RUNS))[0]
    return train_idx, test_idx


def _split_ok(train_idx, test_idx):
    return len(train_idx) >= MIN_SPLIT_SAMPLES and len(test_idx) >= MIN_SPLIT_SAMPLES


class FreelyMovingFamily:
    """Freely moving worms; neurons are raw atlas labels ('a10' = AIB, 'a5' = AVA)."""
    name = 'freely_moving'
    target, base = 'a10', 'a5'
    highlight = {'AWA': 'a13', 'AWC': 'a77'}
    min_worms = FM_MIN_WORMS
    stim_groups = STIM_GROUPS
    ranking_stimuli = ODOR_STIMULI          # the odor ranking picks the best second neuron
    transfer_on_test_only = False

    def __init__(self, worms):
        for w in worms:
            if not w.analysis_params.get('remove_first_pc_traces', False):
                raise ValueError(f'{w.dataset_name}: activity is not the fully preprocessed one')
        self.worms = [w for w in worms if w.stimulus in FM_STIMULI
                      and self.target in w.neuron_names and self.base in w.neuron_names]
        self._trace_cache = {}

    @staticmethod
    def label(neuron):
        return get_neuron_id_label(neuron)

    @staticmethod
    def annotated(worm):
        return [n for n in worm.recorded_neuron_names if isinstance(n, str) and n.startswith('a')]

    def trace(self, worm, neuron):
        """activity[TRIM:-TRIM] of one neuron, size-11 moving average; None if absent."""
        key = (worm.dataset_name, neuron)
        if key not in self._trace_cache:
            idx = np.where(worm.neuron_names == neuron)[0]
            self._trace_cache[key] = (None if len(idx) == 0 else
                                      uniform_filter1d(worm.activity[:, idx[0]][FM_TRIM:-FM_TRIM], size=FM_SMOOTH))
        return self._trace_cache[key]

    def prepare_screen(self, worm):
        candidates = [n for n in self.annotated(worm) if n not in (self.target, self.base)]
        raw = {}
        for n in [self.target, self.base] + candidates:
            tr = self.trace(worm, n)
            if tr is not None:
                raw[n] = tr
        valid = np.ones(len(raw[self.target]), dtype=bool)
        for tr in raw.values():
            valid &= ~np.isnan(tr)
        if np.sum(valid) < MIN_SAMPLES:
            return None
        traces = {n: raw[n][valid] for n in raw if n not in (self.target, self.base)}
        aib, ava = raw[self.target][valid], raw[self.base][valid]
        train_idx, test_idx = _eighths_split(len(aib))
        if not _split_ok(train_idx, test_idx):
            return None
        return dict(traces=traces, aib=aib, ava=ava, train_idx=train_idx, test_idx=test_idx, extra={})

    def prepare_multi(self, worm, neuron_list):
        raw = {}
        for n in [self.target] + list(neuron_list):
            tr = self.trace(worm, n)
            if tr is not None:
                raw[n] = tr
        available = [n for n in neuron_list if n in raw]
        if len(available) < 1:
            return None
        valid = np.ones(len(raw[self.target]), dtype=bool)
        for n in [self.target] + available:
            valid &= ~np.isnan(raw[n])
        if np.sum(valid) < MIN_SAMPLES:
            return None
        aib = raw[self.target][valid]
        X = np.column_stack([raw[n][valid] for n in available])
        train_idx, test_idx = _eighths_split(len(aib))
        if not _split_ok(train_idx, test_idx):
            return None
        return X, aib, available, train_idx, test_idx

    @staticmethod
    def _base_names(label):
        """SAAVL -> [SAAVL, SAAV, SAA]: strip a trailing L/R, then a trailing D/V."""
        candidates, base = [label], label
        if base.endswith(('L', 'R')):
            base = base[:-1]
            candidates.append(base)
        if base.endswith(('D', 'V')):
            base = base[:-1]
            candidates.append(base)
        return candidates

    def neurons_for(self, worm, neuron_names):
        names = set(neuron_names)
        return [n for n in self.annotated(worm) if n != self.target
                and any(b in names for b in self._base_names(get_neuron_id_label(n)))]

    def all_neurons(self, worm):
        return [n for n in self.annotated(worm) if n != self.target]

    def trace_info(self, r):
        return {k: r[k] for k in ('worm_name', 'stimulus', 'aib', 'y_pred', 'test_idx', 'corr_test')}


class _ImmobilizedFamily:
    """Shared logic of the NeuroPAL and ADS1046 families (per-run traces, run split)."""
    target, base = 'AIB', 'AVA'
    highlight = {'AWA': 'AWA', 'AWC': 'AWC'}
    min_worms = IMM_MIN_WORMS
    stim_groups = [('All', None)]
    ranking_stimuli = None
    transfer_on_test_only = True
    smooth = 1

    def __init__(self, worms):
        self.worms = [w for w in worms if w.n_runs >= 3
                      and self.has_neuron(w, self.target) and self.has_neuron(w, self.base)]
        self._trace_cache = {}

    @staticmethod
    def label(neuron):
        return neuron

    @staticmethod
    def stimulus_label(worm):
        return worm.stimulus if isinstance(worm.stimulus, str) else 'mixed'

    # subclasses define pair_indices, column_indices, neuron_bases and neurons_for

    def has_neuron(self, worm, neuron):
        return len(self.pair_indices(worm, neuron)) > 0

    def trace(self, worm, neuron):
        """Per-run average of the neuron's columns, moving average, runs concatenated."""
        key = (worm.dataset_name, neuron)
        if key not in self._trace_cache:
            indices = self.column_indices(worm, neuron)
            if not indices:
                self._trace_cache[key] = None
            else:
                runs = []
                for r in range(worm.n_runs):
                    avg = np.nanmean([worm.traces[r][:, i] for i in indices], axis=0)
                    if self.smooth > 1:
                        avg = uniform_filter1d(avg, size=self.smooth)
                    runs.append(avg)
                self._trace_cache[key] = np.concatenate(runs)
        return self._trace_cache[key]

    @staticmethod
    def run_labels(worm):
        return np.concatenate([np.full(worm.traces[i].shape[0], i) for i in range(worm.n_runs)])

    def prepare_screen(self, worm):
        candidates = [b for b in self.neuron_bases(worm) if b not in (self.target, self.base)]
        aib_trace, ava_trace = self.trace(worm, self.target), self.trace(worm, self.base)
        if aib_trace is None or ava_trace is None:
            return None
        traces = {}
        for b in candidates:
            tr = self.trace(worm, b)
            if tr is not None and len(tr) == len(aib_trace):
                traces[b] = tr
        run_labels = self.run_labels(worm)
        stimulus = np.concatenate(worm.stimulus_array) if worm.stimulus_array is not None else None
        valid = np.isfinite(aib_trace) & np.isfinite(ava_trace)
        if np.sum(valid) < MIN_SAMPLES:
            return None
        # candidates not finite wherever AIB and AVA are valid are dropped
        traces = {n: tr[valid] for n, tr in traces.items() if np.all(np.isfinite(tr[valid]))}
        run_labels_valid = run_labels[valid]
        train_idx, test_idx = _run_split(run_labels_valid)
        if not _split_ok(train_idx, test_idx):
            return None
        return dict(traces=traces, aib=aib_trace[valid], ava=ava_trace[valid],
                    train_idx=train_idx, test_idx=test_idx,
                    extra={'run_labels': run_labels_valid,
                           'stimulus_valid': stimulus[valid] if stimulus is not None else None})

    def prepare_multi(self, worm, neuron_list):
        if worm.n_runs < 3:
            return None
        aib_trace = self.trace(worm, self.target)
        if aib_trace is None:
            return None
        raw = {}
        for b in neuron_list:
            tr = self.trace(worm, b)
            if tr is not None and len(tr) == len(aib_trace):
                raw[b] = tr
        available = [n for n in neuron_list if n in raw]
        if len(available) < 1:
            return None
        valid = np.isfinite(aib_trace)
        for n in available:
            valid &= np.isfinite(raw[n])
        if np.sum(valid) < MIN_SAMPLES:
            return None
        X = np.column_stack([raw[n][valid] for n in available])
        train_idx, test_idx = _run_split(self.run_labels(worm)[valid])
        if not _split_ok(train_idx, test_idx):
            return None
        return X, aib_trace[valid], available, train_idx, test_idx

    def all_neurons(self, worm):
        return [b for b in self.neuron_bases(worm) if b != self.target]

    def trace_info(self, r):
        return {'worm_name': r['worm_name'], 'stimulus': r.get('stimulus', ''), 'aib': r['aib'],
                'y_pred': r['y_pred'], 'train_idx': r['train_idx'], 'test_idx': r['test_idx'],
                'run_labels': r.get('run_labels'), 'stimulus_valid': r.get('stimulus_valid'),
                'corr_test': r['corr_test']}

    def time_lookup(self):
        """Times of the AIB & AVA-valid samples (the samples of the AVA-only fit)."""
        lookup = {}
        for worm in self.worms:
            if self.prepare_screen(worm) is None:
                continue
            valid = np.isfinite(self.trace(worm, self.target)) & np.isfinite(self.trace(worm, self.base))
            lookup[worm.dataset_name] = np.concatenate(worm.times)[valid]
        return lookup


class NeuroPALFamily(_ImmobilizedFamily):
    """NeuroPAL worms: names carry L/R; a neuron's trace is the L/R average."""
    name = 'neuropal'
    smooth = NEUROPAL_SMOOTH

    @staticmethod
    def index(worm, name):
        name = name.upper()
        idx = np.where(worm.neuron_names == name)[0]
        return int(idx[0]) if len(idx) else None

    def pair_indices(self, worm, base):
        out = []
        for suffix in ('L', 'R'):
            idx = self.index(worm, base + suffix)
            if idx is not None:
                out.append(idx)
        return out

    def column_indices(self, worm, base):
        """L and R columns; unpaired neurons (RIG, RIS, ...) fall back to the exact name."""
        indices = self.pair_indices(worm, base)
        if not indices:
            idx = self.index(worm, base)
            if idx is not None:
                indices = [idx]
        return indices

    @staticmethod
    def neuron_bases(worm):
        """Bases of names ending in L/R (proofread-bad 'BAD_*' excluded); unpaired names are not included."""
        bases = set()
        for name in worm.neuron_names:
            if isinstance(name, str) and len(name) > 1 and not name.startswith('BAD_'):
                b = name.rstrip('?')
                if b.endswith(('L', 'R')) and len(b) > 1:
                    bases.add(b[:-1])
        return sorted(bases)

    def neurons_for(self, worm, neuron_names):
        """Bases matching the list (directly or after stripping D/V), plus unpaired exact names."""
        names = set(neuron_names)
        matched = [b for b in self.neuron_bases(worm) if b != self.target
                   and (b in names or (b.endswith(('D', 'V')) and len(b) > 1 and b[:-1] in names))]
        matched_set = set(matched)
        for name in neuron_names:
            if name not in matched_set and self.index(worm, name) is not None:
                matched.append(name)
        return matched


class ADS1046Family(_ImmobilizedFamily):
    """ADS1046 worms: one column per neuron ID, no L/R (never strip or add L/R)."""
    name = 'ads1046'
    smooth = ADS1046_SMOOTH

    @staticmethod
    def present(worm, i):
        return is_raw_label(str(worm.raw_label_names[i]))

    def index(self, worm, name):
        name = str(name).upper()
        for idx in np.where(np.char.upper(worm.neuron_names.astype(str)) == name)[0]:
            if self.present(worm, idx):
                return int(idx)
        return None

    def pair_indices(self, worm, name):
        idx = self.index(worm, name)
        return [] if idx is None else [idx]

    column_indices = pair_indices

    def neuron_bases(self, worm):
        """Every present column with a guessed (non-numeric) neuron ID."""
        return sorted({str(n) for i, n in enumerate(worm.neuron_names)
                       if self.present(worm, i) and not str(n).isdigit()})

    def neurons_for(self, worm, neuron_names):
        """Exact match, data name minus D/V in the list, or list entry minus D/V equals the name."""
        names = set(neuron_names)
        names_dv = {n[:-1] for n in neuron_names if n.endswith(('D', 'V')) and len(n) > 1}
        return [b for b in self.neuron_bases(worm) if b != self.target
                and (b in names or (b.endswith(('D', 'V')) and len(b) > 1 and b[:-1] in names)
                     or b in names_dv)]


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit_ols(X, y, train_idx, test_idx):
    """OLS fit on the training samples; prediction on all samples."""
    model = LinearRegression(fit_intercept=True)
    model.fit(X[train_idx], y[train_idx])
    y_pred = model.predict(X)
    return model, y_pred, {
        'y_pred': y_pred,
        'r2_train': r2_score(y[train_idx], y_pred[train_idx]),
        'r2_test': r2_score(y[test_idx], y_pred[test_idx]),
        'corr_test': np.corrcoef(y[test_idx], y_pred[test_idx])[0, 1],
    }


def fit_multi_neuron(X, aib, train_idx, test_idx, use_elastic_net=False):
    """OLS or ElasticNetCV fit of AIB on the columns of X."""
    if use_elastic_net:
        model = ElasticNetCV(l1_ratio=L1_RATIOS, alphas=ALPHAS, cv=5, max_iter=10000, n_jobs=-1)
    else:
        model = LinearRegression(fit_intercept=True)
    model.fit(X[train_idx], aib[train_idx])
    y_pred = model.predict(X)
    return {'y_pred': y_pred,
            'r2_test': r2_score(aib[test_idx], y_pred[test_idx]),
            'corr_test': np.corrcoef(aib[test_idx], y_pred[test_idx])[0, 1],
            'coef': model.coef_, 'intercept': model.intercept_}


def rank_neurons(all_results, stimuli=None, min_worms=IMM_MIN_WORMS, label=lambda n: n):
    """Neurons with >= min_worms worms, sorted by median test correlation (descending)."""
    stats = []
    for neuron, res_list in all_results.items():
        res = [r for r in res_list if stimuli is None or r['stimulus'] in stimuli]
        if len(res) < min_worms:
            continue
        corrs = [r['corr_test'] for r in res]
        r2s = [r['r2_test'] for r in res]
        stats.append({'neuron': neuron, 'label': label(neuron),
                      'median_corr': np.median(corrs), 'mean_corr': np.mean(corrs),
                      'median_r2': np.median(r2s), 'mean_r2': np.mean(r2s), 'n_worms': len(res)})
    stats.sort(key=lambda s: s['median_corr'], reverse=True)
    return stats


def _in_group(r, stimuli):
    return stimuli is None or r['stimulus'] in stimuli


def _stimulus(family, worm):
    return worm.stimulus if isinstance(family, FreelyMovingFamily) else family.stimulus_label(worm)


def _transfer_corr(family, pred, r_target):
    """Transfer r: whole target trace (freely moving) or target test run (immobilized)."""
    if family.transfer_on_test_only:
        t = r_target['test_idx']
        return np.corrcoef(pred[t], r_target['aib'][t])[0, 1]
    return np.corrcoef(pred, r_target['aib'])[0, 1]


def _multi_prediction(r_source, r_target):
    """Prediction for the target from the source coefficients of the common features (or None)."""
    common = [f for f in r_source['features'] if f in r_target['features']]
    if len(common) == 0:
        return None, 0
    pred = np.zeros(len(r_target['aib'])) + r_source['intercept']
    for f in common:
        pred += r_source['coef'][r_source['features'].index(f)] * r_target['X'][:, r_target['features'].index(f)]
    return pred, len(common)


def _pair_prediction(cond, r_source, r_target):
    if cond == 'ava_only':
        return r_source['coef'] * r_target['ava'] + r_source['intercept']
    return r_source['coef_ava'] * r_target['ava'] + r_source['coef_x'] * r_target['x'] + r_source['intercept']


def run_linear_pipeline(family, verbose=True):
    """Fit all models for one dataset family; returns the result dict (same keys as the paper pkls)."""
    grouped = isinstance(family, FreelyMovingFamily)
    say = print if verbose else (lambda *a, **k: None)
    say(f'[{family.name}] {len(family.worms)} worms have {family.target} and {family.base}')

    # --- second-neuron screen and AVA-only baseline -------------------------
    all_results = defaultdict(list)
    ava_only_results = []
    for worm in family.worms:
        prep = family.prepare_screen(worm)
        if prep is None:
            continue
        aib, ava, tr, te = prep['aib'], prep['ava'], prep['train_idx'], prep['test_idx']
        base = {'worm_name': worm.dataset_name, 'stimulus': _stimulus(family, worm), 'aib': aib,
                'ava': ava, 'train_idx': tr, 'test_idx': te, **prep['extra']}
        for neuron, x in prep['traces'].items():
            model, _, fit = fit_ols(np.column_stack([ava, x]), aib, tr, te)
            all_results[neuron].append({**base, 'x': x, 'coef_ava': model.coef_[0],
                                        'coef_x': model.coef_[1], 'intercept': model.intercept_, **fit})
        model, _, fit = fit_ols(ava[:, None], aib, tr, te)
        ava_only_results.append({**base, 'coef': model.coef_[0], 'intercept': model.intercept_, **fit})

    rankings = {}
    for group_label, stimuli in family.stim_groups:
        rankings[group_label] = rank_neurons(all_results, stimuli, family.min_worms, family.label)
    neuron_stats = rank_neurons(all_results, family.ranking_stimuli, family.min_worms, family.label)
    top_neurons = [s['neuron'] for s in neuron_stats[:N_TOP_NEURONS]]
    best_second = top_neurons[0] if top_neurons else None
    best_second_label = family.label(best_second) if best_second else '?'
    say(f'[{family.name}] best second predictor: {best_second_label}')

    # --- transfer of the single-neuron models --------------------------------
    eligible = [s['neuron'] for s in neuron_stats]
    within_results, transfer_results = {}, {}
    for neuron in eligible:
        within_results[neuron], transfer_results[neuron] = {}, {}
        for group_label, stimuli in family.stim_groups:
            res = [r for r in all_results[neuron] if _in_group(r, stimuli)]
            within_results[neuron][group_label] = [r['corr_test'] for r in res]
            transfer_results[neuron][group_label] = []
            if len(res) < 2:
                continue
            for i, rs in enumerate(res):
                for j, rt in enumerate(res):
                    if i != j:
                        transfer_results[neuron][group_label].append(
                            _transfer_corr(family, _pair_prediction('pair', rs, rt), rt))
    ava_only_within, ava_only_transfer = {}, {}
    for group_label, stimuli in family.stim_groups:
        res = [r for r in ava_only_results if _in_group(r, stimuli)]
        ava_only_within[group_label] = [r['corr_test'] for r in res]
        ava_only_transfer[group_label] = []
        if len(res) < 2:
            continue
        for i, rs in enumerate(res):
            for j, rt in enumerate(res):
                if i != j:
                    ava_only_transfer[group_label].append(
                        _transfer_corr(family, _pair_prediction('ava_only', rs, rt), rt))

    # --- multi-neuron models --------------------------------------------------
    multi_results = {c: [] for c in MULTI_CONDITIONS}
    for worm in family.worms:
        lists = {'ava_only': ([family.base], False),
                 'two': ([family.base, best_second], False) if best_second is not None else None,
                 'all': (family.all_neurons(worm), True)}
        for cond, names in CURATED_LISTS.items():
            lists[cond] = (family.neurons_for(worm, names), True)
        for cond in MULTI_CONDITIONS:
            if lists[cond] is None:
                continue
            neuron_list, use_enet = lists[cond]
            prep = family.prepare_multi(worm, neuron_list)
            if prep is None:
                continue
            X, aib, features, tr, te = prep
            multi_results[cond].append({'worm_name': worm.dataset_name, 'stimulus': _stimulus(family, worm),
                                        'aib': aib, 'X': X, 'features': features, 'train_idx': tr,
                                        'test_idx': te, 'n_features': len(features),
                                        **fit_multi_neuron(X, aib, tr, te, use_elastic_net=use_enet)})

    multi_within, multi_transfer = {}, {}
    for cond in MULTI_CONDITIONS:
        multi_within[cond], multi_transfer[cond] = {}, {}
        for group_label, stimuli in family.stim_groups:
            res = [r for r in multi_results[cond] if _in_group(r, stimuli)]
            multi_within[cond][group_label] = [r['corr_test'] for r in res]
            multi_transfer[cond][group_label] = []
            if len(res) < 2:
                continue
            for i, rs in enumerate(res):
                for j, rt in enumerate(res):
                    if i == j:
                        continue
                    pred, n_common = _multi_prediction(rs, rt)
                    if pred is None:
                        continue
                    corr = _transfer_corr(family, pred, rt)
                    if not np.isnan(corr):
                        multi_transfer[cond][group_label].append(corr)

    # --- summaries ------------------------------------------------------------
    awa, awc = family.highlight['AWA'], family.highlight['AWC']
    summary_conditions = [
        ('ava_only', f'{family.label(family.base)} only', CONDITION_COLORS['ava_only']),
        ('ava_awa', f'{family.label(family.base)}+{family.label(awa)}', HIGHLIGHT_COLORS['AWA']),
        ('ava_awc', f'{family.label(family.base)}+{family.label(awc)}', HIGHLIGHT_COLORS['AWC']),
        ('two', f'{family.label(family.base)}+{best_second_label}', CONDITION_COLORS['two']),
        ('presynaptic', 'Presynaptic', CONDITION_COLORS['presynaptic']),
        ('presynaptic_gap', 'Presynaptic + gap', CONDITION_COLORS['presynaptic_gap']),
        ('connected', 'Connected', CONDITION_COLORS['connected']),
        ('all', 'All neurons', CONDITION_COLORS['all']),
    ]
    summary_within, summary_transfer = {}, {}
    for key in SUMMARY_KEYS:
        if key == 'ava_only':
            w, t = ava_only_within, ava_only_transfer
        elif key in ('ava_awa', 'ava_awc'):
            neuron = awa if key == 'ava_awa' else awc
            w, t = within_results.get(neuron, {}), transfer_results.get(neuron, {})
        else:
            w, t = multi_within[key], multi_transfer[key]
        summary_within[key] = {g: list(w.get(g, [])) for g, _ in family.stim_groups}
        summary_transfer[key] = {g: list(t.get(g, [])) for g, _ in family.stim_groups}

    sources = {'ava_only': ava_only_results, 'ava_awa': all_results.get(awa, []),
               'ava_awc': all_results.get(awc, []), **{c: multi_results[c] for c in MULTI_CONDITIONS[1:]}}
    trace_data = {key: [family.trace_info(r) for r in sources[key]] for key in SUMMARY_KEYS}

    best_transfer_traces = {}
    for key in SUMMARY_KEYS:
        best_transfer_traces[key] = []
        for _, stimuli in family.stim_groups:
            res = [r for r in sources[key] if _in_group(r, stimuli)]
            if len(res) < 2:
                continue
            for j, rt in enumerate(res):
                best_corr, best_pred, best_source = -np.inf, None, None
                for i, rs in enumerate(res):
                    if i == j:
                        continue
                    if key in ('ava_only', 'ava_awa', 'ava_awc'):
                        pred = _pair_prediction(key, rs, rt)
                    else:
                        pred, _ = _multi_prediction(rs, rt)
                        if pred is None:
                            continue
                    corr = _transfer_corr(family, pred, rt)
                    if not np.isnan(corr) and corr > best_corr:
                        best_corr, best_pred, best_source = corr, pred.copy(), rs['worm_name']
                if best_pred is not None:
                    best_transfer_traces[key].append({'target_worm': rt['worm_name'],
                                                      'stimulus': rt.get('stimulus', ''),
                                                      'y_pred_transfer': best_pred,
                                                      'corr_transfer': best_corr,
                                                      'source_worm': best_source})

    results = {
        'summary_within': summary_within if grouped else {k: v['All'] for k, v in summary_within.items()},
        'summary_transfer': summary_transfer if grouped else {k: v['All'] for k, v in summary_transfer.items()},
        'SUMMARY_CONDITIONS': summary_conditions,
        'aib_label': family.label(family.target),
        'base_label': family.label(family.base),
        'trace_data': trace_data,
        'best_transfer_traces': best_transfer_traces,
        # not in the original pkls: rankings for reporting
        'rankings': rankings,
        'best_second': best_second,
    }
    if grouped:
        results['STIM_GROUPS'] = STIM_GROUPS
    else:
        results['time_lookup'] = family.time_lookup()
        results['TRAIN_RUNS'] = TRAIN_RUNS
        results['TEST_RUN'] = TEST_RUN
    return results


# ---------------------------------------------------------------------------
# Convolution model (freely moving)
# ---------------------------------------------------------------------------
def make_kernel(alpha1, alpha2, length=KERNEL_LEN):
    """k(s) = exp(-alpha1 s) - exp(-alpha2 s), s = 0..length-1 (frames)."""
    s = np.arange(length, dtype=float)
    return np.exp(-alpha1 * s) - np.exp(-alpha2 * s)


def causal_convolve(signal, kernel):
    """y[t] = sum_s signal[t-s] kernel[s]; the first len(kernel)-1 samples lack full history."""
    return np.convolve(signal, kernel, mode='full')[:len(signal)]


def _prepare_conv(family, worm):
    """As the linear screen, plus the first KERNEL_LEN-1 samples are dropped before splitting."""
    candidates = [n for n in family.annotated(worm) if n not in (family.target, family.base)]
    raw = {}
    for n in [family.target, family.base] + candidates:
        tr = family.trace(worm, n)
        if tr is not None:
            raw[n] = tr
    valid = np.ones(len(raw[family.target]), dtype=bool)
    for tr in raw.values():
        valid &= ~np.isnan(tr)
    raw = {n: tr[valid] for n, tr in raw.items()}
    if len(raw[family.target]) < KERNEL_LEN + 100:
        return None
    k0 = KERNEL_LEN - 1
    aib = raw[family.target][k0:]
    traces_full = {n: raw[n] for n in raw if n not in (family.target, family.base)}
    train_idx, test_idx = _eighths_split(len(aib))
    if not _split_ok(train_idx, test_idx):
        return None
    return traces_full, aib, raw[family.base], train_idx, test_idx


def _fit_kernel(objective):
    best, best_loss = None, np.inf
    for init in KERNEL_INIT:
        try:
            res = minimize(objective, init, method='L-BFGS-B', bounds=KERNEL_BOUNDS,
                           options={'maxiter': 200, 'ftol': 1e-10})
            if res.fun < best_loss:
                best, best_loss = res, res.fun
        except Exception:
            continue
    return best


def fit_single_neuron_conv(ava_full, aib, train_idx, test_idx):
    """AIB ~ conv(AVA, k(alpha1, alpha2)); kernel by L-BFGS-B on the training MSE."""
    k0 = KERNEL_LEN - 1

    def objective(params):
        conv = causal_convolve(ava_full, make_kernel(*params))[k0:]
        model = LinearRegression(fit_intercept=True).fit(conv[train_idx, None], aib[train_idx])
        return np.mean((aib[train_idx] - model.predict(conv[train_idx, None])) ** 2)

    best = _fit_kernel(objective)
    if best is None:
        return None
    alpha1, alpha2 = best.x
    conv = causal_convolve(ava_full, make_kernel(alpha1, alpha2))[k0:]
    model = LinearRegression(fit_intercept=True).fit(conv[train_idx, None], aib[train_idx])
    y_pred = model.predict(conv[:, None])
    amplitude = model.coef_[0]
    if alpha1 > alpha2:            # canonical order alpha1 < alpha2
        alpha1, alpha2, amplitude = alpha2, alpha1, -amplitude
    return {'alpha1': alpha1, 'alpha2': alpha2, 'amplitude': amplitude, 'intercept': model.intercept_,
            'y_pred': y_pred, 'r2_test': r2_score(aib[test_idx], y_pred[test_idx]),
            'corr_test': np.corrcoef(aib[test_idx], y_pred[test_idx])[0, 1]}


def fit_two_neuron_conv(ava_full, x_full, aib, train_idx, test_idx, ava_kernel, fit_x_kernel):
    """AIB ~ conv(AVA, ava_kernel) + conv(X, k_x); k_x = ava_kernel or fitted (L-BFGS-B)."""
    k0 = KERNEL_LEN - 1
    conv_ava = causal_convolve(ava_full, ava_kernel)[k0:]
    if fit_x_kernel:
        def objective(params):
            X = np.column_stack([conv_ava, causal_convolve(x_full, make_kernel(*params))[k0:]])
            model = LinearRegression(fit_intercept=True).fit(X[train_idx], aib[train_idx])
            return np.mean((aib[train_idx] - model.predict(X[train_idx])) ** 2)
        best = _fit_kernel(objective)
        if best is None:
            return None
        kernel_x = make_kernel(*best.x)
    else:
        kernel_x = ava_kernel
    X = np.column_stack([conv_ava, causal_convolve(x_full, kernel_x)[k0:]])
    _, _, fit = fit_ols(X, aib, train_idx, test_idx)
    return fit


def run_convolution_model(family, verbose=True):
    """Convolution-model comparison (freely moving): AVA-only, shared and independent kernels.

    The shared kernel is the median (alpha1, alpha2) of the per-worm AVA-only fits.
    Returns a dict with the keys of the original pkl (corr_data, plot_entries, ...).
    """
    import matplotlib
    tab10 = matplotlib.colormaps['tab10']
    say = print if verbose else (lambda *a, **k: None)

    prepared = {}
    ava_only, alphas = [], []
    for worm in family.worms:
        prep = _prepare_conv(family, worm)
        if prep is None:
            continue
        prepared[worm.dataset_name] = (worm, prep)
        traces_full, aib, ava_full, tr, te = prep
        fit = fit_single_neuron_conv(ava_full, aib, tr, te)
        if fit is None:
            continue
        alphas.append((fit['alpha1'], fit['alpha2']))
        ava_only.append({'worm_name': worm.dataset_name, 'stimulus': worm.stimulus, **fit})
    median_alpha1 = np.median([a[0] for a in alphas])
    median_alpha2 = np.median([a[1] for a in alphas])
    median_kernel = make_kernel(median_alpha1, median_alpha2)
    median_dt = np.median([np.nanmedian(np.diff(w.time)) for w in family.worms])
    say(f'[convolution] {len(ava_only)} worms; median alpha1 = {median_alpha1 / median_dt:.4f}/s, '
        f'alpha2 = {median_alpha2 / median_dt:.4f}/s; median AVA-only test r = '
        f'{np.median([r["corr_test"] for r in ava_only]):.3f}')

    shared, indep = defaultdict(list), defaultdict(list)
    for fit_x_kernel, store in ((False, shared), (True, indep)):
        for worm, (traces_full, aib, ava_full, tr, te) in prepared.values():
            for neuron, x_full in traces_full.items():
                fit = fit_two_neuron_conv(ava_full, x_full, aib, tr, te, median_kernel, fit_x_kernel)
                if fit is not None:
                    store[neuron].append({'worm_name': worm.dataset_name, 'stimulus': worm.stimulus, **fit})

    stats_shared = rank_neurons(shared, ODOR_STIMULI, FM_MIN_WORMS, get_neuron_id_label)
    stats_indep = rank_neurons(indep, ODOR_STIMULI, FM_MIN_WORMS, get_neuron_id_label)
    top = [s['neuron'] for s in stats_shared[:N_TOP_NEURONS]]
    plot_neurons = list(top)
    for n in list(family.highlight.values()) + [s['neuron'] for s in stats_indep[:N_TOP_NEURONS]]:
        if n not in plot_neurons and n in shared and len(shared[n]) >= FM_MIN_WORMS:
            plot_neurons.append(n)

    colors = {'a13': '#e74c3c', 'a77': '#2ecc71'}
    plot_colors = ['#555555'] + [
        colors[n] if n in colors else
        tab10((top.index(n) if n in top else len(top)) / max(N_TOP_NEURONS - 1, 1))
        for n in plot_neurons]
    corr_data = {}
    for group_label, stimuli in STIM_GROUPS:
        corr_data[group_label] = {'_ava_only_': {'shared': [r['corr_test'] for r in ava_only
                                                           if r['stimulus'] in stimuli]}}
        for n in plot_neurons:
            corr_data[group_label][n] = {
                'shared': [r['corr_test'] for r in shared.get(n, []) if r['stimulus'] in stimuli],
                'indep': [r['corr_test'] for r in indep.get(n, []) if r['stimulus'] in stimuli]}
    return {
        'corr_data': corr_data,
        'plot_entries': ['_ava_only_'] + plot_neurons,
        'plot_labels': [f'{get_neuron_id_label(family.base)} only'] +
                       [f'{get_neuron_id_label(n)} ({n})' for n in plot_neurons],
        'plot_colors': plot_colors,
        'STIM_GROUPS': STIM_GROUPS,
        'aib_label': get_neuron_id_label(family.target),
        'base_label': get_neuron_id_label(family.base),
        # not in the original pkl
        'median_alpha_per_frame': (median_alpha1, median_alpha2),
        'median_dt': median_dt,
        'rankings': {'shared': stats_shared, 'indep': stats_indep},
    }
