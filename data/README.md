# Data

The data are distributed separately from the code (as a zip archive on
[data repository — link to be added]). Unzip the archive here, so that this
folder contains:

```
data/
  freely_moving/            data_<worm>.npy      41 freely moving worms
  immobilized/NeuroPAL/     data_<worm>.npy       8 immobilized NeuroPAL worms
  immobilized/ADS1046/      data_<worm>.npy       4 immobilized ADS1046 worms
  immobilized_AVA/          AVA_processed_data.npy, AVA_manual_extrema.npy
  connectome/               ConnOrdered_040903.mat, NeuronTypeOrdered_040903.mat,
                            witvliet_2020_7.csv, witvliet_2020_8.csv
```

To keep the data somewhere else, set the environment variable
`WORM_ANALYSIS_DATA=/path/to/data` instead.

Every `.npy` file holds one Python dict; load it with
`np.load(path, allow_pickle=True).item()`, or use the loaders in
`worm_analysis.data`.

## Neuron names

* Freely moving and ADS1046 neurons are stored under **atlas labels** `a<N>`
  (ADS1046: `A<N>`). Every worm was registered to the same atlas, so `a5` is the
  same cell in every worm, but the number is arbitrary. Our neuron identities for
  each label are in [`worm_analysis/neuron_ids.csv`](../worm_analysis/neuron_ids.csv)
  (`a5` → AVA); labels without an identity map to their own number. Names that are
  plain numbers are tracked points that were not matched to the atlas.
* **Do not use column indices as labels.** Column `i` of a trace array is the
  neuron `neuron_names[i]`.
* NeuroPAL immobilized neurons are named directly by their identity (with L/R).

## Freely moving (`freely_moving/data_<worm>.npy`)

T frames (~5 Hz), N tracked points. Column 0 of every point array is a
placeholder point.

| key | shape | description |
|---|---|---|
| `dataset_name` | str | recording name `<date>_<number>` |
| `stimulus` | str | `'DA2'` diacetyl, `'IAA1'` isoamyl alcohol, `'None'` no odor |
| `odor_time` | float | time (s) at which the odor was placed, relative to the start of the recording (negative) |
| `time`, `T`, `D` | (T,), int, int | time (s); number of frames; z planes |
| `neuron_names` | (N,) str | raw labels (see above) |
| `point_trim_index` | int | N (the internal arrays were padded; cut here) |
| `raw_traces` | (2, T, N) | raw fluorescence: [0] reference (red) channel, [1] GCaMP channel |
| `background` | (2, T, N) | background fluorescence profile of the imaging field at each point's position (the raw traces are divided by it) |
| `bleach_params` | (2, N, 3) | bleaching curve a·exp(b·t) + c used to debleach each channel and point (a, b, c) |
| `traces` | (2, T, N) | after background removal, debleaching, outlier removal and interpolation (see [preprocessing/](../preprocessing/README.md)) |
| `activity` | (T, N) | neural activity: TMAC estimate from the two channels, first principal component removed (NaN where not tracked) |
| `recorded_neuron_indices`, `recorded_neuron_names` | | atlas-matched neurons with GCaMP signal above background (columns, labels) |
| `active_neuron_indices`, `active_neuron_names` | | recorded neurons whose activity is not explained by the reference channel |
| `analysis_params` | dict | preprocessing parameters |
| `corrected_points` | (T, N, 3) | neuron positions (mm; x, y relative to the odor source, or to the starting position without odor) |
| `positions` | (T, 2) | worm position (mm), same frame |
| `center_neuron`, `head_ref_neurons`, `body_ref_neurons`, `sidedness` | | columns used to compute body/head angles; side the worm lies on |
| `reversal_start_indices`, `reversal_lengths` | lists | manually proofread reversals: start frame and length in frames (end exclusive) |
| `reversal_groups` | list of str | reversals with the same label belong to the same pirouette |
| `forward`, `reverse` | (T,) bool | locomotion state |
| `speed` | (T,) | signed speed (mm/s; negative when moving against the body orientation) |
| `cm_speed`, `cm_abs_speed` | (T,) | speed of the smoothed trajectory (signed / unsigned) |
| `cm_trajectory`, `trajectory_angle`, `trajectory_curvature` | | smoothed trajectory, its direction (rad) and curvature |
| `wormang`, `velang` | (T,) | body orientation and velocity direction (rad) |
| `headang`, `headang_abs` | (T,) | head angle relative to the body (rad, mean removed), and the head direction in the plate frame |
| `radial_distance` | (T,) | distance to the odor source (mm) |
| `concentration`, `d_concentration` | (T,) | modelled odor concentration at the worm and its time derivative (odor worms only) |
| `odor_angle_body`, `odor_angle_head`, `odor_angle_traj` | (T,) | angle (rad, 0–π) between the odor direction and the body / head / trajectory direction (odor worms only) |

The odor concentration is modelled as diffusion from a point source,
C(r, t) = N0 / (4π d D (t + ti)) · exp(−r² / (4 D (t + ti))), with ti = −odor_time,
D = 10⁻³ mm²/s, d = 10, N0 = 1 (arbitrary units); `FreelyMovingWorm.concentration_fn`
evaluates it.

## Immobilized (`immobilized/<strain>/data_<worm>.npy`)

Each worm was recorded in 3 runs of ~4.5 min with six 10 s pulses of 10⁻⁵
diacetyl (onsets 30, 70, …, 230 s). Per-run quantities are lists ordered like
`run_names`.

| key | description |
|---|---|
| `dataset_name`, `strain` | name; `'NeuroPAL'` or `'ADS1046'` |
| `run_names` | run identifiers |
| `times[r]` | (T_r,) time (s) |
| `raw_traces[r]` | (T_r, N) raw fluorescence |
| `traces[r]` | (T_r, N) debleached (division by a fitted exponential) and z-scored per run (mean/std excluding the first and last 10 s); see [preprocessing/](../preprocessing/README.md) |
| `bleach_params[r]` | (N, 3) bleaching curve a·exp(b·t) + c used for each column (overall scale arbitrary, removed by the z-scoring) |
| `neuron_names` | (N,) NeuroPAL: identities with L/R; `bad_*` = rejected in proofreading; numbers = unidentified. ADS1046: `A<N>` atlas label, `<N>` empty column, `bad<N>` rejected; column N is atlas label N |
| `proofread_flags` | NeuroPAL: −1 rejected, 0 not checked, 1 confirmed; ADS1046: None |
| `stimulus_names[r]`, `stimulus_starts[r]`, `stimulus_ends[r]` | pulses (s) |
| `stimulus_array[r]` | (T_r,) odor on/off |
| `AVA_inds`, `AVA_names`, `AVA_proofread_flags` | AVA columns used for the fictive behavior |
| `AVA_traces[r]` | AVA activity (mean of the accepted AVA columns) |
| `transition_indices[r]`, `transition_types[r]` | manually proofread AVA transitions (`'p'` rise = forward→reverse, `'t'` fall = reverse→forward) |
| `forward[r]` | (T_r,) fictive forward (True) / reverse state |
| `forward_indices[r]`, `backward_indices[r]` | transitions into forward / reverse |
| `analysis_params`, `point_trim_index` | preprocessing parameters; number of columns kept |

## AVA recordings (`immobilized_AVA/`)

Recordings of AVA alone, used for the fictive-locomotion transition rates.

* `AVA_processed_data.npy`: `traces` (z-scored AVA activity, AVAL/AVAR averaged
  after excluding sides rejected in proofreading), `times`, `stimuli`
  (`'10^-5 diacetyl'`, …, `'none'`), `dataset_names`.
* `AVA_manual_extrema.npy`: manually proofread AVA transitions — `all_extrema`
  (frame indices), `all_extremum_types` (`'p'`/`'t'`), `all_forward_manual`
  (fictive forward state per frame), `dataset_names` (same order), `parameters`
  of the automatic detection used before proofreading.

## Connectome (`connectome/`)

Published connectomes, redistributed for convenience — please cite the original
work:

* `ConnOrdered_040903.mat`, `NeuronTypeOrdered_040903.mat`: Varshney et al.
  (2011), *PLoS Comput Biol* 7:e1001066 (WormAtlas).
* `witvliet_2020_7.csv`, `witvliet_2020_8.csv`: adult datasets 7 and 8 of
  Witvliet et al. (2021), *Nature* 596:257–261.
