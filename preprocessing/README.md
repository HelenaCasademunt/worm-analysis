# Preprocessing: raw traces → traces

The data files contain both the raw fluorescence (`raw_traces`) and the
preprocessed traces that every analysis uses (`traces`, and `activity` for
freely moving worms). The code here makes the second from the first, so you
can change the preprocessing and rerun the analyses on the result.

With the default settings it reproduces the released traces.

## Steps

**Freely moving** (two channels: red reference, green GCaMP), per worm:

| step | setting (default) | option to change it |
|---|---|---|
| divide by the background fluorescence at each point's position (`background`) | on | `--no-background` |
| debleach: divide each trace by a bleaching curve a·exp(b·t) + c | on | `--no-debleach`, `--refit-bleaching` |
| remove outliers: samples > 1.5 SD from the mean of the ±50 surrounding samples become NaN | on | `--no-outliers` |
| interpolate linearly over NaNs; pad the stretch before a neuron's first and after its last tracked sample (see below) | on | `--no-interpolate`, `--fix-edge-padding` |
| Savitzky–Golay filter | off | `--filter-window 11` |
| activity: TMAC motion correction of green using red ([Creamer et al. 2022](https://github.com/Nondairy-Creamer/tmac)) | on | `--no-tmac` (uses green / red) |
| z-score each neuron and remove the first principal component of the activity | on | `--no-remove-first-pc` |

The first five steps give `traces`, and the last two give `activity`.

**Immobilized** (one channel), per run:

| step | setting (default) | option to change it |
|---|---|---|
| debleach | on | `--no-debleach`, `--refit-bleaching` |
| remove outliers | off | `--outliers` |
| interpolate over NaNs | off | `--interpolate` |
| Savitzky–Golay filter | off | `--filter-window N` |
| z-score, with the mean and SD computed without the first and last 10 s | on | `--zscore-buffer S` |

## Running

```bash
# reprocess, e.g. without TMAC, into a new data folder
python preprocessing/preprocess_freely_moving.py --out data_no_tmac --no-tmac --jobs 4
python preprocessing/preprocess_immobilized.py  --out data_no_tmac      # optional, same folder

# run the analyses on it, with separate results
WORM_ANALYSIS_DATA=data_no_tmac WORM_ANALYSIS_RESULTS=results_no_tmac python scripts/run_all.py
```

The output folder is a complete data folder:
- The reprocessed files have new `traces`, `activity`, `bleach_params` and `analysis_params`.
- Every other field, and every other data subfolder, is copied unchanged.

The released `data/` folder is never overwritten.

`python preprocessing/preprocess_freely_moving.py --help` lists all options.

TMAC takes about 20 s per worm, and needs PyTorch and the `tmac` package:

```bash
pip install -e ".[preprocessing]"
```

## Checking that the defaults reproduce the released traces

```bash
python preprocessing/check_release.py --jobs 4
```

This recomputes every worm with the default settings and prints, per worm:
- whether the NaN pattern is the same;
- the largest absolute difference;
- the lowest correlation between a recomputed and a released neuron trace.

Nothing is written.

## Bleaching curves

Refitting the bleaching curves does not give exactly the released traces. For
some slowly bleaching neurons the curve is almost a straight line, and the fit
of a·exp(b·t) + c is poorly conditioned. `scipy.optimize.curve_fit` then ends at
slightly different curves on different computers and library versions.

The data files therefore store the curves used for the released traces
(`bleach_params`), and the scripts use them by default. `--refit-bleaching`
fits new curves instead; `check_release.py --refit-bleaching` shows how much
that changes on your machine. Refitting still changes only a few neurons per
worm, but the first-PC removal can pass the change on to the `activity` of
the other neurons in that worm.

## Edge padding

Many neurons are first tracked a few frames after the recording starts, or
last tracked a few frames before it ends (up to ~90 frames). The released
traces were meant to pad these stretches with each neuron's own first / last
value, but the padding values of the first column, the placeholder point,
were reused for every neuron, and these are 0. So in the released `traces` these stretches are 0, and TMAC
and the first-PC removal turn them into ordinary-looking values in `activity`.

This is kept as the default so that the released data are reproduced. The
stretches are short, and the correlation analyses leave out the first and
last 100 frames anyway.

`--fix-edge-padding` gives the corrected behavior:
- each neuron is padded with its own first / last value while TMAC runs;
- the padded stretches are then set to NaN in `traces` and `activity`.

## What is not recomputed

- `recorded_neuron_*` and `active_neuron_*` are kept from the released files.
- So are the behavior variables, the immobilized AVA traces and the fictive-behavior annotations.

Everything upstream of `raw_traces` is not included here: tracking, neuron identification and signal extraction. The tracking software is published separately.

## Files

| file | contents |
|---|---|
| `traces.py` | the preprocessing functions; `preprocess_freely_moving`, `preprocess_immobilized_run`; default settings |
| `preprocess_freely_moving.py`, `preprocess_immobilized.py` | command-line scripts |
| `check_release.py` | comparison with the released traces |
| `common.py` | input / output folders |
