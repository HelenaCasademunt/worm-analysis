"""Reading the data folder and writing a reprocessed copy of it."""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from worm_analysis import config  # noqa: E402

DEFAULT_OUT = os.path.join(REPO, 'data_preprocessed')
SUBFOLDERS = ['freely_moving', 'immobilized/NeuroPAL', 'immobilized/ADS1046', 'immobilized_AVA', 'connectome']


def prepare_output(out_dir, regenerated):
    """Create ``out_dir`` as a complete data folder.

    The subfolders in ``regenerated`` are written by the caller; every other
    data subfolder is copied from the input data folder unless it already
    exists in ``out_dir`` (so the analyses can run on ``out_dir`` directly).
    """
    if os.path.abspath(out_dir) == os.path.abspath(config.DATA_DIR):
        raise SystemExit('The output folder must differ from the input data folder '
                         f'({config.DATA_DIR}); the released data are not overwritten.')
    for sub in SUBFOLDERS:
        src, dst = os.path.join(config.DATA_DIR, sub), os.path.join(out_dir, sub)
        if sub in regenerated:
            os.makedirs(dst, exist_ok=True)
        elif os.path.isdir(src) and not os.path.exists(dst):
            print(f'copying {sub}/ unchanged')
            shutil.copytree(src, dst)
