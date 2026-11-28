"""Figure 2: navigation behavior of freely moving worms.

Prints the statistics shown in / quoted with figure 2 and saves the per-event
tables behind every panel to results/fig2_behavior/:

  reversal_bearings.csv    bearing before/after each reversal (Δθ histograms by
                           turn type, θ_i vs θ_f scatter plots, quadrant table)
  pirouette_bearings.csv   bearing before/after each pirouette / single turn
  forward_runs.csv         bearing at start/end of forward runs, run length (mm)
  segments.csv             forward / backward segment durations and distances
  pirouette_lengths.csv    number of reversals per pirouette
  heading_histograms.csv   circular histograms of heading
  summary.txt              everything printed below

Usage: python scripts/fig2_behavior.py
"""
import contextlib
import io
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from worm_analysis import behavior as bh  # noqa: E402
from worm_analysis.config import results_path  # noqa: E402
from worm_analysis.data import iter_freely_moving  # noqa: E402

OUT = 'fig2_behavior'
COND = {'DA2': 'odor', 'IAA1': 'odor', 'None': 'none'}


def stars(p, four=False):
    if four and p < 1e-4:
        return '****'
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def collect():
    """One pass over all worms; returns the event tables."""
    tables = {k: [] for k in ('rev', 'pir', 'fwd', 'seg', 'plen', 'turns', 'worms')}
    headings = {}
    window = None
    for worm in iter_freely_moving():
        if window is None:          # bearing window from the first worm of the list
            window = bh.avg_window_frames(worm)
        dt = np.mean(np.diff(worm.time))
        tables['worms'].append(dict(worm=worm.dataset_name, stimulus=worm.stimulus, dt=dt,
                                    speed_p95=bh.speed_p95(worm)))
        turn_types = bh.get_turn_types(worm)
        tables['turns'].append(dict(zip(('worm', 'single', 'pirouette_reversals', 'pirouettes'),
                                        (worm.dataset_name, *bh.turn_counts(turn_types)))))
        tables['plen'].append(bh.events_table([dict(length=n) for n in bh.pirouette_lengths(turn_types)], worm))
        tables['seg'].append(bh.events_table(bh.segments(worm), worm, dt=dt))
        if worm.stimulus != 'None':
            tables['fwd'].append(bh.events_table(bh.forward_run_bearings(worm, window), worm))
        for k, v in bh.heading_samples(worm).items():
            headings.setdefault((k, worm.stimulus), []).append(v)
        if worm.stimulus == 'None':
            bh.set_no_odor_bearing(worm)
        tables['rev'].append(bh.events_table(bh.reversal_bearings(worm, window), worm))
        tables['pir'].append(bh.events_table(bh.pirouette_bearings(worm, window), worm))
    out = {k: pd.concat(v, ignore_index=True) if k != 'worms' and k != 'turns' else pd.DataFrame(v)
           for k, v in tables.items()}
    out['headings'] = {k: np.concatenate(v) for k, v in headings.items()}
    out['window'] = window
    return out


def report(t):
    """Print the statistics; returns them in a dict (also used by the validation script)."""
    R = {}
    rev, pir, fwd, seg = t['rev'], t['pir'], t['fwd'], t['seg']
    for df in (rev, pir, fwd, seg, t['plen']):
        df['condition'] = df['stimulus'].map(COND)
    worms = t['worms']
    print(f"{len(worms)} worms: " + ', '.join(f'{s}={n}' for s, n in worms.stimulus.value_counts().items()))
    print(f"Bearing averaging window: {t['window']} frames")

    # --- reversal / pirouette counts -----------------------------------------
    turns = t['turns']
    print(f"\n== Turn counts (all worms) ==\nSingle turns: {turns.single.sum()}\n"
          f"Pirouette reversals: {turns.pirouette_reversals.sum()} (in {turns.pirouettes.sum()} pirouettes)")
    plen = t['plen']
    print('\n== Pirouette lengths ==')
    for name, sel in [('DA', plen.stimulus == 'DA2'), ('IAA', plen.stimulus == 'IAA1'),
                      ('Odor, DA+IAA', plen.condition == 'odor'), ('No odor', plen.condition == 'none')]:
        print(f'Number of pirouettes ({name}): {sel.sum()}')

    # --- bearing change histograms --------------------------------------------
    print(f"\n== Mean bearing change Δθ = after - before ==\n{'Type':<20} {'Condition':<10} {'n':>6} {'Mean (deg)':>10}")
    rev['diff'] = rev['after'] - rev['before']
    pir['diff'] = pir['after'] - pir['before']
    rows = []
    for rtype in ['first', 'middle', 'last', 'single']:
        for cond, label in (('odor', 'odor'), ('none', 'no odor')):
            d = rev[(rev.type == rtype) & (rev.condition == cond)]['diff']
            rows.append((f'{rtype.capitalize()} reversal', label, d))
    known = rev.type.isin(['first', 'middle', 'last', 'single'])
    for cond, label in (('odor', 'odor'), ('none', 'no odor')):
        rows.append(('All reversals', label, rev[known & (rev.condition == cond)]['diff']))
    is_pir = pir.type == 'pirouette'
    for cond, label in (('odor', 'odor'), ('none', 'no odor')):
        rows.append(('Pirouette', label, pir[is_pir & (pir.condition == cond)]['diff']))
    for stim, label in (('DA2', 'DA'), ('IAA1', 'IAA')):
        rows.append(('Pirouette', label, pir[is_pir & (pir.stimulus == stim)]['diff']))
    R['mean_table'] = [(name, cond, len(d), np.nanmean(d)) for name, cond, d in rows]
    for name, cond, n, m in R['mean_table']:
        print(f'{name:<20} {cond:<10} {n:>6} {m:>10.1f}')

    # --- bearing change vs number of turns (DA + IAA) -------------------------
    odor_pir = pir[is_pir & (pir.condition == 'odor')]
    in_pir = rev[(rev.condition == 'odor') & (rev.group_size > 1) & ~rev.group_at_edge]
    print('\n== Δθ vs number of turns in the pirouette (DA + IAA) ==')
    for title, sizes, change in [('Δθ per pirouette', odor_pir['size'].values, odor_pir['diff'].values),
                                 ('Δθ per turn', in_pir['group_size'].values, in_pir['diff'].values)]:
        print(f'{title}: ' + ', '.join(f'size {s}: n={np.sum(sizes == s)}' for s in range(2, 6))
              + f', size >=6: n={np.sum(sizes >= 6)}')
        groups = [change[sizes == s] for s in range(2, 6)]
        R[title] = (sizes, change)
        for i, j in combinations(range(4), 2):
            if len(groups[i]) == 0 or len(groups[j]) == 0:
                continue
            _, p = mannwhitneyu(groups[i], groups[j], alternative='two-sided')
            R[title, i + 2, j + 2] = p
            print(f'  size {i + 2} vs size {j + 2}: p = {p:.3e} {stars(p) if p < 0.05 else ""}')

    # --- quadrant statistics ------------------------------------------------
    def categories(r, p, f):
        cats = {k.capitalize(): (r[r.type == k].before.values, r[r.type == k].after.values)
                for k in ('single', 'first', 'middle', 'last')}
        p = p[p.type == 'pirouette']
        cats['Pirouette'] = (p.before.values, p.after.values)
        cats['Forward'] = (f.before.values, f.after.values)
        return cats

    quad = []
    for label, stims in (('DA2 + IAA1', ('DA2', 'IAA1')), ('DA2', ('DA2',)), ('IAA1', ('IAA1',))):
        cats = categories(rev[rev.stimulus.isin(stims)], pir[pir.stimulus.isin(stims)], fwd[fwd.stimulus.isin(stims)])
        df = pd.DataFrame([dict(group=label, Type=k, **bh.quadrant_stats(*v)) for k, v in cats.items()])
        quad.append(df)
        R['quadrant', label] = df
        print(f'\n== Quadrant transitions: {label} ==')
        print(df.drop(columns='group').to_string(index=False, float_format='{:.2f}'.format))
    pd.concat(quad).to_csv(results_path(OUT, 'quadrant_stats.csv'), index=False)

    # --- scatter plot counts ----------------------------------------------------
    odor_rev = rev[rev.condition == 'odor']
    print(f'\n== θ_i vs θ_f scatter (DA + IAA) ==\nTotal reversals: {len(odor_rev)}')
    for k in ('first', 'middle', 'last', 'single'):
        print(f'  {k.capitalize()}: n={np.sum(odor_rev.type == k)}')
    print(f'Total pirouettes: {len(odor_pir)}; turn-count categories: '
          + str(odor_pir['size'].map(bh.turn_count_category).value_counts().to_dict()))

    # --- forward runs -----------------------------------------------------------
    print(f"\n== Forward runs ==\nDA: {np.sum(fwd.stimulus == 'DA2')} forward runs, "
          f"IAA: {np.sum(fwd.stimulus == 'IAA1')} forward runs, combined: {len(fwd)}")
    toward, away = fwd[fwd.before < 90].distance, fwd[fwd.before >= 90].distance
    stat, p = mannwhitneyu(toward, away, alternative='two-sided')
    R['forward_distance_mwu'] = (stat, p)
    print(f'Forward-run distance: θ_i < 90°: n={len(toward)}, mean={np.nanmean(toward):.3f} mm; '
          f'θ_i ≥ 90°: n={len(away)}, mean={np.nanmean(away):.3f} mm; '
          f'Mann-Whitney U={stat:.0f}, p={p:.2e} ({stars(p, four=True)})')

    # --- heading distributions ----------------------------------------------------
    edges = bh.heading_bin_edges()
    h = t['headings']

    def pooled(key, stims):
        return np.concatenate([h[key, s] for s in stims if (key, s) in h])

    variants = {
        'traj_to_odor DA': pooled('traj_to_odor', ['DA2']), 'traj_to_odor IAA': pooled('traj_to_odor', ['IAA1']),
        'traj_vs_start DA': pooled('traj_vs_start', ['DA2']), 'traj_vs_start IAA': pooled('traj_vs_start', ['IAA1']),
        'traj no odor': pooled('traj', ['None']),
        'head_vs_start DA': pooled('head_vs_start', ['DA2']), 'head_vs_start IAA': pooled('head_vs_start', ['IAA1']),
        'head_vs_start odor': np.concatenate([pooled('head_vs_start', ['DA2']), pooled('head_vs_start', ['IAA1'])]),
        'head no odor': pooled('head', ['None']),
    }
    rows = []
    centers_deg = np.round(np.degrees(edges + np.pi / len(edges)), 1)
    for name, x in variants.items():
        counts, radius = bh.circular_hist_counts(x, edges)
        R['heading', name] = (counts, x.size)
        rows += [dict(variant=name, bin_center_deg=c, count=n, fraction=n / x.size, radius=r, n_samples=x.size)
                 for c, n, r in zip(centers_deg, counts, radius)]
    heading = pd.DataFrame(rows)
    heading.to_csv(results_path(OUT, 'heading_histograms.csv'), index=False)
    print(f"\n== Heading histograms ==\nDA: {len(variants['traj_to_odor DA'])} samples, "
          f"IAA: {len(variants['traj_to_odor IAA'])} samples, no odor: {len(variants['traj no odor'])} samples")
    print(heading.pivot(index='variant', columns='bin_center_deg', values='fraction')
          .to_string(float_format='{:.3f}'.format))

    # --- forward / backward segments ------------------------------------------
    worms_idx = worms.set_index('worm')
    p95_max = worms.speed_p95.max()
    seg['raw_s'] = seg.frames * seg.dt
    seg['normalized_s'] = seg.frames * (seg.dt * seg.worm.map(worms_idx.speed_p95) / p95_max)
    seg['class'] = np.where(seg.pirouette, 'pir', 'nonpir')
    for col, label in (('normalized_s', 'speed-normalized'), ('raw_s', 'raw')):
        print(f'\n== Segment counts and contributing animals ({label}) ==')
        g = seg.groupby(['direction', 'condition', 'class'])
        print(pd.DataFrame({'segments': g.size(), 'animals': g.worm.nunique(),
                            'mean': g[col].mean(), 'std': g[col].std(ddof=0)})
              .to_string(float_format='{:.1f}'.format))
    for col, unit, data in (('raw_s', 's', seg), ('distance', 'mm', seg[seg.in_bounds])):
        print(f'\n== Pirouette vs non-pirouette segments: {col} ({unit}), mean ± SEM, Mann-Whitney U ==')
        for direction in ('forward', 'backward'):
            for cond in ('odor', 'none'):
                sub = data[(data.direction == direction) & (data.condition == cond)]
                a, b = sub[~sub.pirouette][col].values, sub[sub.pirouette][col].values
                _, p = mannwhitneyu(a, b, alternative='two-sided')
                R['segments', col, direction, cond] = (a, b, p)
                sem = lambda x: np.std(x) / np.sqrt(len(x))
                print(f'  {direction:<8} {cond:<5} non-pirouette {np.mean(a):.2f} ± {sem(a):.2f} (n={len(a)}), '
                      f'pirouette {np.mean(b):.2f} ± {sem(b):.2f} (n={len(b)}): p = {p:.3e} ({stars(p, four=True)})')

    # --- double-exponential fit of forward durations (odor worms) --------------
    fwd_odor = seg[(seg.direction == 'forward') & (seg.condition == 'odor')]
    print('\n== Double-exponential fit of forward-run durations (odor worms) ==')
    fits = []
    for col, label in (('normalized_s', 'speed-normalized'), ('raw_s', 'no speed norm')):
        f = bh.fit_double_exponential(fwd_odor[col].values)
        R['fit', col] = f
        fits.append(dict(version=label, **{k: f[k] for k in ('a1', 'tau1', 'a2', 'tau2', 'r2_log', 'n_used', 'bin_width')}))
        print(f"{label}: {len(fwd_odor)} runs, {f['n_used']} used (<= {bh.FIT_MAX_LENGTH} s), bin width "
              f"{f['bin_width']:.3f} s: τ1 = {f['tau1']:.2f} s, τ2 = {f['tau2']:.2f} s, R² (log) = {f['r2_log']:.4f}")
    pd.DataFrame(fits).to_csv(results_path(OUT, 'forward_duration_fit.csv'), index=False)

    # --- save tables -----------------------------------------------------------
    rev.to_csv(results_path(OUT, 'reversal_bearings.csv'), index=False)
    pir.to_csv(results_path(OUT, 'pirouette_bearings.csv'), index=False)
    fwd.to_csv(results_path(OUT, 'forward_runs.csv'), index=False)
    seg.to_csv(results_path(OUT, 'segments.csv'), index=False)
    plen.to_csv(results_path(OUT, 'pirouette_lengths.csv'), index=False)
    return R


def main():
    if hasattr(sys.stdout, 'reconfigure'):        # Greek letters on consoles without UTF-8
        sys.stdout.reconfigure(errors='replace')
    tables = collect()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        results = report(tables)
    print(buf.getvalue())
    with open(results_path(OUT, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(buf.getvalue())
    print(f'Results saved to {os.path.dirname(results_path(OUT, "x"))}')
    return tables, results


if __name__ == '__main__':
    main()
