"""Mapping between raw atlas labels and neuron identities.

Neurons in the freely moving recordings (and in the ADS1046 immobilized
recordings) are stored under *atlas labels* ``a<N>`` (``a5``, ``a13``, ...).
Every worm was matched to the same reference atlas, so ``a5`` is the same cell
in every worm, but the number itself is arbitrary. ``neuron_ids.csv`` holds our
best-guess identity for every label (``a5 -> AVA``). Labels without a guess map
to their own number (e.g. 16 -> 16).

Do not confuse the label number with a column index: column ``i`` of
``worm.activity`` is the neuron called ``worm.neuron_names[i]``.
"""
import functools
import os

import numpy as np
import pandas as pd

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'neuron_ids.csv')


@functools.lru_cache(maxsize=None)
def _table(path=TABLE_PATH):
    df = pd.read_csv(path, dtype={'label_number': int, 'neuron_id': str})
    table = {}
    for number, nid in zip(df['label_number'], df['neuron_id']):
        # unguessed labels hold their own number; the analysis code always
        # received those as integers (as read from the spreadsheet)
        table[int(number)] = int(nid) if str(nid).isdigit() else str(nid)
    return table


def neuron_id_from_index(index, table_path=TABLE_PATH):
    """Neuron ID for an atlas label.

    ``'a5'`` or ``5`` -> ``'AVA'``. Strings that do not start with ``a`` are
    returned unchanged. Labels missing from the table return ``'a<N>'``;
    unguessed labels return their number as an ``int``.
    """
    if isinstance(index, str):
        if index.startswith('a'):
            index = int(index[1:])
        else:
            return index
    return _table(table_path).get(int(index), 'a' + str(int(index)))


def get_neuron_id_label(neuron_name):
    """``'a13' -> 'AWA'``; falls back to the input name when there is no guess."""
    try:
        neuron_idx = int(neuron_name.split('a')[1])
        neuron_id = neuron_id_from_index(neuron_idx)
        if neuron_id == '?' or neuron_id is None:
            return neuron_name
        return str(neuron_id)
    except (ValueError, IndexError):
        return neuron_name


def guesses_map():
    """label number (int) -> neuron ID string (unguessed labels: their number as a string)."""
    return {k: str(v) for k, v in _table().items()}


def is_raw_label(name):
    """True for present ADS1046 atlas columns (``'A5'`` after upper-casing)."""
    return isinstance(name, str) and len(name) > 1 and name[0].upper() == 'A' and name[1:].isdigit()


def canonical_is_guessed(name):
    """False for names that are just numbers (unguessed labels kept as e.g. ``'16'``)."""
    return isinstance(name, str) and not name.isdigit()


def ids_for_names(names):
    """Vectorised ``neuron_id_from_index`` returning strings."""
    return np.array([str(neuron_id_from_index(n)) for n in names], dtype=object)
