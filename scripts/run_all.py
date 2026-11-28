"""Run every analysis script in order (about 12 minutes in total).

Usage:  python scripts/run_all.py [--skip-slow]

--skip-slow leaves out the freely moving AIB linear model and the convolution
model (about 10 minutes together). The printed output of every script is also
written to results/<script>.log.
"""
import contextlib
import io
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from worm_analysis import config  # noqa: E402

SCRIPTS = [
    ('compute_correlations.py', []),        # per-worm correlations, used by figs. 4, 5, 7
    ('fig1_dataset_statistics.py', []),
    ('fig2_behavior.py', []),
    ('fig3_fictive_behavior.py', []),
    ('fig4_5_correlations.py', []),
    ('fig6_sensory.py', []),
    ('fig7_olfaction_circuit.py', []),
    ('fig8_aib_models.py', ['--datasets', 'neuropal', 'ads1046']),
    ('fig8_aib_models.py', ['--datasets', 'fm', '--convolution']),
    ('supp_ADS1046_correlations.py', []),
    ('supp_ADS1046_pulse_responses.py', []),
]
SLOW = {('fig8_aib_models.py', ('--datasets', 'fm', '--convolution'))}


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    # output contains symbols (e.g. Greek letters) that some consoles cannot encode
    for stream in (sys.__stdout__, sys.__stderr__):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')
    skip_slow = '--skip-slow' in sys.argv
    for script, args in SCRIPTS:
        if skip_slow and (script, tuple(args)) in SLOW:
            continue
        name = os.path.splitext(script)[0] + ('_' + '_'.join(a.strip('-') for a in args) if args else '')
        print(f'\n{"=" * 70}\n{script} {" ".join(args)}\n{"=" * 70}', flush=True)
        t0 = time.time()
        with open(config.results_path(f'{name}.log'), 'w', encoding='utf-8') as log, \
                contextlib.redirect_stdout(_Tee(sys.__stdout__, log)):
            sys.argv = [script] + args
            runpy.run_path(os.path.join(HERE, script), run_name='__main__')
        print(f'[{script}: {time.time() - t0:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
