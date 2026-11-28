"""Locations of the data and of the analysis outputs.

By default everything is relative to the repository:

    <repo>/data/      the unzipped data archive (see data/README.md)
    <repo>/results/   cached intermediate results and the numbers printed by the scripts

Either location can be moved with an environment variable:

    WORM_ANALYSIS_DATA=/path/to/data
    WORM_ANALYSIS_RESULTS=/path/to/results
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.abspath(os.environ.get('WORM_ANALYSIS_DATA', os.path.join(REPO_DIR, 'data')))
RESULTS_DIR = os.path.abspath(os.environ.get('WORM_ANALYSIS_RESULTS', os.path.join(REPO_DIR, 'results')))

FREELY_MOVING_DIR = os.path.join(DATA_DIR, 'freely_moving')
IMMOBILIZED_DIR = os.path.join(DATA_DIR, 'immobilized')          # NeuroPAL/ and ADS1046/ subfolders
AVA_MICROFLUIDICS_DIR = os.path.join(DATA_DIR, 'immobilized_AVA')  # AVA-only recordings (fig. 3)
CONNECTOME_DIR = os.path.join(DATA_DIR, 'connectome')


def results_path(*parts, make_dir=True):
    """Path inside RESULTS_DIR; creates the parent directory."""
    path = os.path.join(RESULTS_DIR, *parts)
    if make_dir:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def require(path, what='data file'):
    """Raise a helpful error if a data file is missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{what} not found: {path}\n'
            f'Unzip the data archive into {DATA_DIR} (see data/README.md), '
            f'or set WORM_ANALYSIS_DATA to the folder that contains it.')
    return path
