"""Loading the released data files.

Freely moving worms
    ``data/freely_moving/data_<name>.npy``, one dict per worm (see
    data/README.md for every key). Traces are already preprocessed (background
    removal, debleaching, outlier removal, interpolation, TMAC, removal of the
    first PC) and the behavior variables are already computed.

Immobilized worms
    ``data/immobilized/<strain>/data_<name>.npy``, one dict per worm, with
    per-run lists. ``traces`` are debleached and z-scored per run.

The worm objects expose the same attribute names as the classes the paper
figures were made with, so the analysis code in this package reads like the
original.
"""
import os

import numpy as np

from . import config
from .neuron_ids import guesses_map, is_raw_label

# ---------------------------------------------------------------------------
# Datasets used in the paper. The order matters for a few analyses (e.g. the
# frame interval used by the bearing analysis is taken from the first worm),
# so it is fixed here (it is the order of the lab's dataset spreadsheet).
# ---------------------------------------------------------------------------
FREELY_MOVING_WORMS = [
    '2023_08_21_14', '2023_08_28_3', '2023_09_15_4', '2023_09_18_4-6', '2023_09_18_8',
    '2023_09_21_6', '2023_11_02_1', '2023_12_08_5-6', '2023_12_08_8', '2023_12_11_2',
    '2023_12_11_6', '2024_07_23_7', '2023_11_08_1', '2023_11_09_8', '2023_11_13_1',
    '2023_11_13_7', '2023_11_15_1', '2023_11_15_3', '2023_11_15_5', '2023_11_21_10',
    '2023_12_05_1', '2023_12_05_3', '2023_12_11_12', '2023_12_12_11-13', '2023_12_12_4',
    '2023_12_12_6', '2023_12_12_9', '2023_12_14_1', '2024_03_10_1', '2024_03_10_6',
    '2024_03_10_9', '2024_05_02_11-12', '2024_05_02_8', '2024_05_08_11', '2024_05_08_8',
    '2024_05_02_15', '2024_05_13_6', '2024_07_16_2', '2024_07_16_4', '2024_07_19_1',
    '2024_07_19_4',
]
NEUROPAL_WORMS = ['2021_03_16_1', '2021_03_16_2', '2021_03_16_5', '2021_03_16_6',
                  '2021_03_16_7', '2021_03_16_10', '2021_04_16_1', '2021_04_16_5']
ADS1046_WORMS = ['DA004', 'DA005', 'DA006', 'DA007']

# Stimulus codes stored in the freely moving files
STIMULUS_LABELS = {'DA2': 'diacetyl', 'IAA1': 'isoamyl alcohol', 'None': 'no odor'}

# Behavior variables stored in the freely moving files
BEHAVIOR_VARIABLES = ['radial_distance', 'concentration', 'd_concentration',
                      'cm_trajectory', 'trajectory_angle', 'trajectory_curvature',
                      'cm_abs_speed', 'wormang', 'velang', 'headang', 'headang_abs',
                      'forward', 'reverse', 'speed', 'cm_speed',
                      'odor_angle_body', 'odor_angle_head', 'odor_angle_traj']

# Point-source diffusion model of the odor gradient (see docs)
CONC_DF = 1e-3   # diffusion constant (mm^2/s)
CONC_D = 10      # agar thickness factor
CONC_N0 = 1      # amount of odor (arbitrary units)


def diffusion_eq(r, t, ti, N0, d, D):
    """Point-source diffusion concentration at distance r (mm) and time t (s)."""
    return N0 / (4 * np.pi * d * D * (t + ti)) * np.exp(-r ** 2 / (4 * D * (t + ti)))


# ---------------------------------------------------------------------------
# Freely moving
# ---------------------------------------------------------------------------
class FreelyMovingWorm:
    """One freely moving recording.

    Key attributes (T frames, N tracked points):
        dataset_name              e.g. '2023_09_15_4'
        stimulus                  'DA2' (diacetyl), 'IAA1' (isoamyl alcohol) or 'None'
        time                      (T,) seconds
        neuron_names              (N,) raw labels: 'a<N>' atlas labels, digits = unmatched points
        activity                  (T, N) preprocessed activity (NaN where not tracked)
        traces, raw_traces        (2, T, N) preprocessed / raw two-channel fluorescence
        recorded_neuron_indices   columns of ID-matched neurons with GCaMP signal
        recorded_neuron_names     their labels (use these, not the indices, for identities)
        active_neuron_indices/_names  recorded and not explained by the reference channel
        corrected_points          (T, N, 3) neuron positions (mm; odor at the origin)
        positions                 (T, 2) worm position (mm; odor at the origin)
        reversal_start_indices, reversal_lengths, reversal_groups
                                  proofread reversals; reversals with the same group
                                  label form one pirouette
        forward, reverse, speed, headang, concentration, ...   behavior (see BEHAVIOR_VARIABLES)
        concentration_fn          fn(r, t) -> modelled odor concentration, None without odor
    """

    def __init__(self, data_path):
        self.data_path = data_path
        data = np.load(data_path, allow_pickle=True).item()
        for key, value in data.items():
            setattr(self, key, value)
        for key in BEHAVIOR_VARIABLES:
            if not hasattr(self, key):
                setattr(self, key, None)
        self.neuron_names = np.asarray(self.neuron_names)
        self.concentration_fn = None
        if self.stimulus != 'None' and getattr(self, 'odor_time', None) is not None:
            ti = -self.odor_time
            self.concentration_fn = lambda r, t: diffusion_eq(r, t, ti, CONC_N0, CONC_D, CONC_DF)

    @property
    def N(self):
        """Number of tracked points (column 0 is a placeholder point)."""
        return self.activity.shape[1] - 1

    def column(self, name):
        """Column index of the neuron with raw label ``name`` (e.g. 'a5'), or None."""
        idx = np.where(self.neuron_names == name)[0]
        return int(idx[0]) if len(idx) else None

    def __repr__(self):
        return f'FreelyMovingWorm({self.dataset_name}, stimulus={self.stimulus})'


def freely_moving_path(name, data_dir=None):
    data_dir = data_dir or config.FREELY_MOVING_DIR
    return os.path.join(data_dir, f'data_{name}.npy')


def load_freely_moving(names=None, stimuli=None, data_dir=None, verbose=True):
    """Load freely moving worms (all 41 paper worms, in the fixed order, by default).

    stimuli: optional iterable of stimulus codes to keep ('DA2', 'IAA1', 'None').
    """
    names = FREELY_MOVING_WORMS if names is None else names
    worms = []
    for name in names:
        worm = FreelyMovingWorm(config.require(freely_moving_path(name, data_dir), 'freely moving data'))
        if stimuli is not None and worm.stimulus not in stimuli:
            continue
        worms.append(worm)
    if verbose:
        print(f'Loaded {len(worms)} freely moving worms')
    return worms


def iter_freely_moving(names=None, stimuli=None, data_dir=None):
    """Like load_freely_moving but yields one worm at a time (lower memory)."""
    names = FREELY_MOVING_WORMS if names is None else names
    for name in names:
        worm = FreelyMovingWorm(config.require(freely_moving_path(name, data_dir), 'freely moving data'))
        if stimuli is not None and worm.stimulus not in stimuli:
            continue
        yield worm


# ---------------------------------------------------------------------------
# Immobilized
# ---------------------------------------------------------------------------
class ImmobilizedWorm:
    """One immobilized (microfluidic) recording; per-run quantities are lists.

    Key attributes:
        dataset_name, strain ('NeuroPAL' or 'ADS1046'), run_names, n_runs
        times[r]                  (T_r,) seconds
        traces[r]                 (T_r, N) debleached, z-scored per run
        raw_traces[r]             (T_r, N) raw fluorescence
        neuron_names              (N,) upper-cased names.
                                  NeuroPAL: identities with L/R ('AVAL'); 'BAD_*' = excluded
                                  after proofreading; digits = unidentified.
                                  ADS1046 (after renaming, the default): neuron IDs from
                                  neuron_ids.csv ('AVA'); raw labels are in raw_label_names
                                  ('A5' present, '5' absent, 'BAD5' excluded).
        proofread_flags           NeuroPAL: per column, -1 = rejected, 0 = not checked, 1 = good
        stimulus_array[r]         (T_r,) odor on/off
        stimulus_starts[r], stimulus_ends[r]   pulse times (s)
        forward[r]                (T_r,) fictive forward (True) / reverse state from AVA
        AVA_traces[r]             (T_r,) AVA activity used for the fictive behavior
        transition_indices[r], transition_types[r]   proofread AVA transitions
    """

    def __init__(self, data_path, rename=True):
        self.data_path = data_path
        data = np.load(data_path, allow_pickle=True).item()
        for key, value in data.items():
            setattr(self, key, value)
        self.n_runs = len(self.run_names)
        # names are upper-cased, as in the analysis code used for the paper
        self.neuron_names = np.array([str(n).upper() for n in self.neuron_names])
        self.N = self.traces[0].shape[1]
        self.stimulus = None
        for run_stimulus_names in self.stimulus_names:
            for stimulus_name in run_stimulus_names:
                if self.stimulus is None:
                    self.stimulus = stimulus_name
                elif stimulus_name != self.stimulus:
                    self.stimulus = 'mixed'
        self.stimulus_starts_indices, self.stimulus_ends_indices = self._get_stimulus_indices()
        self.raw_label_names = None
        if self.strain == 'ADS1046' and rename:
            rename_to_canonical(self)

    def _get_stimulus_indices(self):
        starts, ends = [], []
        for i in range(self.n_runs):
            starts.append([np.where(self.times[i] >= s)[0][0] for s in self.stimulus_starts[i]])
            ends.append([np.where(self.times[i] >= e)[0][0] for e in self.stimulus_ends[i]])
        return starts, ends

    def __repr__(self):
        return f'ImmobilizedWorm({self.dataset_name}, {self.strain}, {self.n_runs} runs)'


def rename_to_canonical(worm, guesses=None):
    """ADS1046: replace atlas labels by neuron IDs in memory ('A5' -> 'AVA').

    Unguessed labels become their number as a string ('A16' -> '16'); absent
    ('16') and excluded ('BAD16') columns keep their name. The original names
    are kept in ``worm.raw_label_names``.
    """
    guesses = guesses_map() if guesses is None else guesses
    raw = np.asarray(worm.neuron_names)
    new = raw.astype(object).copy()
    for i, name in enumerate(raw):
        if is_raw_label(name):
            label = int(name[1:])
            new[i] = guesses.get(label, str(label))
    present = [n for o, n in zip(raw, new) if is_raw_label(o)]
    dup = {n for n in present if present.count(n) > 1}
    if dup:
        raise ValueError(f'{worm.dataset_name}: duplicate neuron IDs after renaming: {dup}')
    worm.raw_label_names = raw
    worm.neuron_names = np.array([str(n) for n in new])
    return worm


def immobilized_path(name, strain, data_dir=None):
    data_dir = data_dir or config.IMMOBILIZED_DIR
    return os.path.join(data_dir, strain, f'data_{name}.npy')


def load_immobilized(strain='NeuroPAL', names=None, rename=True, data_dir=None, verbose=True):
    """Load the immobilized worms of one strain ('NeuroPAL' or 'ADS1046')."""
    if names is None:
        names = {'NeuroPAL': NEUROPAL_WORMS, 'ADS1046': ADS1046_WORMS}[strain]
    worms = [ImmobilizedWorm(config.require(immobilized_path(n, strain, data_dir), f'{strain} data'),
                             rename=rename) for n in names]
    if verbose:
        print(f'Loaded {len(worms)} {strain} immobilized worms')
    return worms


def load_neuropal_worms(names=None, **kw):
    return load_immobilized('NeuroPAL', names=names, **kw)


def load_ads1046_worms(names=None, rename=True, **kw):
    return load_immobilized('ADS1046', names=names, rename=rename, **kw)


# ---------------------------------------------------------------------------
# AVA-only immobilized recordings (fictive locomotion, fig. 3)
# ---------------------------------------------------------------------------
def load_ava_recordings(data_dir=None):
    """AVA recordings used for the fictive-behavior transition analysis.

    Returns (processed, extrema):
        processed: dict with 'traces', 'times', 'stimuli', 'dataset_names'
                   (z-scored AVA activity, L/R averaged, one entry per recording)
        extrema:   dict with 'all_extrema', 'all_extremum_types' ('p' = AVA rise =
                   forward->reverse, 't' = AVA fall = reverse->forward),
                   'all_forward_manual' (bool per frame), 'dataset_names', 'parameters'
                   (manually proofread transitions)
    """
    data_dir = data_dir or config.AVA_MICROFLUIDICS_DIR
    processed = np.load(config.require(os.path.join(data_dir, 'AVA_processed_data.npy'), 'AVA data'),
                        allow_pickle=True).item()
    extrema = np.load(config.require(os.path.join(data_dir, 'AVA_manual_extrema.npy'), 'AVA extrema'),
                      allow_pickle=True).item()
    return processed, extrema
