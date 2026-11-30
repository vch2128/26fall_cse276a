#!/usr/bin/env python3
"""Plot a HW5 run (the CSV written by control.py): planned lanes, the localizer's (EKF) trajectory,
the area it swept, and coverage over time. For the report.

    python3 landmark_nav/landmark_nav/plot_run.py traj_log/hw5_1130_201500.csv     # saves ..._plot.png
"""
import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planner                                            # noqa: E402


def read(fn):
    with open(fn) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != 'state'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--map', default=planner.default_map())
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with open(args.map) as f:
        world = planner.World(yaml.safe_load(f))
    log = read(args.log)
    lanes = read(args.log.replace('.csv', '_path.csv'))
    xy = np.column_stack([log['x'], log['y']])
    grid, frac = planner.coverage(world, xy)

    # coverage vs time, every ~5 s
    ts = np.arange(0, log['t'][-1] + 5, 5.0)
    cov = [planner.coverage(world, xy[:max(2, np.searchsorted(log['t'], t))])[1] * 100 for t in ts]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={'width_ratios': [1, 1]})
    ax = axes[0]
    planner.draw_map(ax, world, grid)
    ax.plot(lanes['x'], lanes['y'], '--', color='gray', lw=1, label='planned lanes')
    ax.plot(log['x'], log['y'], color='#d0521b', lw=1.5, label='EKF trajectory')
    ax.set_title(f'{log["t"][-1]:.0f} s, {frac * 100:.1f} % of the arena covered', fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8, frameon=False)

    ax = axes[1]
    ax.plot(ts, cov, '-o', ms=3, color='#2a7a2a')
    ax.axhline(planner.max_coverage(world) * 100, ls='--', color='gray',
               label=f'max with the virtual boundary ({planner.max_coverage(world) * 100:.1f} %)')
    ax.set_xlabel('t (s)')
    ax.set_ylabel('area covered (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Coverage over time', fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')

    fig.tight_layout()
    out = args.log.replace('.csv', '_plot.png')
    fig.savefig(out, dpi=150)
    print(f'{frac * 100:.1f} % covered in {log["t"][-1]:.0f} s; saved {out}')


if __name__ == '__main__':
    main()
