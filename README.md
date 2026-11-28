# worm-analysis

Analysis code for

> Casademunt H. et al., *Brain-wide representations of olfactory behavior in* C. elegans

Whole-brain calcium imaging of *C. elegans* navigating odor gradients (41
freely moving worms) and of immobilized worms receiving odor pulses in a
microfluidic chip (8 NeuroPAL worms, 4 ADS1046 worms, plus AVA-only
recordings). This repository computes every quantity shown in the paper's
figures (correlations, statistics, model fits, event detection) from the
released data, and contains the preprocessing that turns the released raw
fluorescence traces into the traces the analyses use, so that it can be rerun
with other settings. It does not contain the plotting code, nor the tracking
and signal extraction that produced the raw traces from the videos. The
neuron tracking used software adapted from
[targettrack](https://github.com/rahi-lab/targettrack) (Park et al., *Automated
neuron tracking inside moving and deforming C. elegans using deep learning and
targeted augmentation*, Nature Methods 2024,
[doi:10.1038/s41592-023-02096-3](https://doi.org/10.1038/s41592-023-02096-3)).

## Installation

```bash
git clone https://github.com/HelenaCasademunt/worm-analysis
cd worm-analysis
pip install -e .        # numpy, scipy, pandas, scikit-learn, joblib
```

The code was run with Python 3.11, numpy 2.2, scipy 1.15, scikit-learn 1.6 and
pandas 2.2.

## Data

The data will be released upon publication, as a zip archive to unzip
into `data/`. [data/README.md](data/README.md) describes the folder layout and
every field of the files. To keep the data elsewhere, set
`WORM_ANALYSIS_DATA=/path/to/data`. Results are written to `results/`; change
this with `WORM_ANALYSIS_RESULTS=/path/to/results`.

## Running the analyses

```bash
python scripts/run_all.py              # everything, ~12 min (--skip-slow: ~2 min)
python scripts/fig2_behavior.py        # or one figure at a time
```

Each script prints the numbers reported in the paper and saves the
underlying values (CSV / NPZ / PKL) to `results/<script>/`. The scripts are
short; the analysis code lives in the `worm_analysis` package.

| Script | Figure | Analyses | Module |
|---|---|---|---|
| `compute_correlations.py` | 4, 5, 7 | per-worm Pearson correlation matrices (neuron–neuron, neuron–behavior, neuron–AVA, neuron–odor); cached for the scripts below | `correlations` |
| `fig1_dataset_statistics.py` | 1 | dataset sizes, odor exposure times, recording lengths, concentration ranges | `behavior` |
| `fig2_behavior.py` | 2 | turns and pirouettes; bearing change around reversals, pirouettes and forward runs; forward/backward durations and distances; double-exponential fit of forward-run durations; heading histograms | `behavior` |
| `fig3_fictive_behavior.py` | 3 | odor-evoked vs spontaneous fictive transitions (AVA), bootstrap rates and Wilcoxon tests; forward/reverse durations, immobilized vs freely moving | `ava_transitions` |
| `fig4_5_correlations.py` | 4, 5 | average correlation matrices and clustering; distances between worms' correlation matrices; speed vs AVA correlations per neuron; PCA | `correlations` |
| `fig6_sensory.py` | 6 | odor-pulse responses of AWA and AWC (immobilized); adaptive-threshold (C_ADT) model of AWA in freely moving worms | `sensory` |
| `fig7_olfaction_circuit.py` | 7 | AWA correlation with other neurons by stimulus; correlations with speed, AVA, AIY, AIB; significance on the connectome | `olfaction_circuit` |
| `fig8_aib_models.py` | 8 | linear models of AIB from AVA plus other neurons (within-worm and transfer across worms), freely moving and immobilized; convolution model (`--convolution`) | `aib_model` |
| `supp_ADS1046_correlations.py` | Supplementary | correlation analyses repeated with the ADS1046 immobilized worms | `correlations` |
| `supp_ADS1046_pulse_responses.py` | Supplementary | odor-pulse responses in ADS1046 vs NeuroPAL worms | `sensory` |

## Preprocessing

The data files contain the raw fluorescence and the preprocessed traces.
[preprocessing/](preprocessing/README.md) recomputes the preprocessed traces
from the raw ones, by default exactly as released. Each step can be switched
off or changed, and the result written to a new data folder for the analyses
to run on:

```bash
python preprocessing/preprocess_freely_moving.py --out data_no_tmac --no-tmac
WORM_ANALYSIS_DATA=data_no_tmac WORM_ANALYSIS_RESULTS=results_no_tmac python scripts/run_all.py
```

TMAC needs `pip install -e ".[preprocessing]"` (PyTorch and
[tmac](https://github.com/Nondairy-Creamer/tmac)).

## Neuron names

Freely moving neurons are stored under atlas labels (`a5`, `a13`, …).
[`worm_analysis/neuron_ids.csv`](worm_analysis/neuron_ids.csv) holds the
identity assigned to each label (`a5` → AVA);
`worm_analysis.neuron_id_from_index('a5')` looks it up. See
[data/README.md](data/README.md#neuron-names).

## Using the data directly

```python
import worm_analysis as wa

worms = wa.load_freely_moving()                  # 41 FreelyMovingWorm objects
worm = worms[2]
worm.activity, worm.time, worm.neuron_names, worm.speed
wa.neuron_id_from_index(worm.recorded_neuron_names[0])

imm = wa.load_immobilized('NeuroPAL')            # ImmobilizedWorm objects, per-run lists
imm[0].traces[0], imm[0].times[0], imm[0].stimulus_array[0]
```

## Repository layout

```
worm_analysis/     analysis package (data loading, one module per analysis)
scripts/           one script per figure
preprocessing/     raw traces -> preprocessed traces, with adjustable settings
data/              place the unzipped data here (see data/README.md)
```

## License

Code: MIT (see `LICENSE`). Data: see the data repository record.
