#!/usr/bin/env python3
"""HW5 coverage planner, version 1 (backup): dense lanes + a fill pass from the coverage map.

Same lanes as planner.py, but every lane is cut into way points one lane-spacing apart, so the
way points form a grid over the area:

    o-o-o-o-o-o-┐
    ┌-o-o-o-o-o-┘      o = way point
    └-o-o-o-o-o-┐
        ...

1. Drive all lanes. A missed way point is skipped (passed), not chased.
2. After the last lane, build the coverage map from the trajectory (2 cm cells). Every gap the
   robot can reach, on a way point or not, gets new way points (plan_gaps), nearest gap first.
   The box the robot centre may use is a rectangle (convex), so the straight moves stay inside.

Same interface as planner.py (World, plan_coverage, coverage, ...), plus plan_gaps().
Run on a laptop to see a demo with a made-up drift:
    python3 landmark_nav/landmark_nav/planner1.py            # saves plan1.png
No ROS imports.
"""
import argparse
import math

import numpy as np
import yaml

try:
    from landmark_nav.planner import World, length, coverage, max_coverage, draw_map, default_map
except ImportError:                                   # laptop, from this folder
    from planner import World, length, coverage, max_coverage, draw_map, default_map


def plan_coverage(world, step=None):
    """Start, then every lane as a row of way points `step` apart (default: the lane spacing)."""
    x0, x1 = world.R, world.W - world.R
    y0, y1 = world.R, world.H - world.R
    n = int(math.ceil((y1 - y0) / (2 * (world.radius - world.margin)))) + 1   # spacing <= 2 (r - m)
    ys = np.linspace(y0, y1, n)
    if step is None:
        step = ys[1] - ys[0] if n > 1 else 2 * (world.radius - world.margin)
    xs = np.linspace(x0, x1, int(math.ceil((x1 - x0) / step)) + 1)
    path = [world.start]
    for k, y in enumerate(ys):
        for x in (xs if k % 2 == 0 else xs[::-1]):
            p = np.array([x, y])
            if np.linalg.norm(p - path[-1]) > 0.01:                        # start may already be there
                path.append(p)
    return path


def _grid(world, cell):
    gx = np.arange(cell / 2, world.W, cell)
    gy = np.arange(cell / 2, world.H, cell)
    return np.meshgrid(gx, gy)


def reachable(world, cell=0.02):
    """Cells the robot can sweep at all: within radius of the box its centre may use."""
    X, Y = _grid(world, cell)
    dx = np.maximum(np.maximum(world.R - X, X - (world.W - world.R)), 0.0)
    dy = np.maximum(np.maximum(world.R - Y, Y - (world.H - world.R)), 0.0)
    return dx ** 2 + dy ** 2 <= world.radius ** 2


def plan_gaps(world, trail, pos, cell=0.02, min_cells=4):
    """Fill pass from the coverage map: way points that sweep every gap the trajectory left.

    A gap = connected uncovered cells that the robot can reach (gaps of fewer than min_cells
    cells are ignored). Repeat: go to the nearest gap cell (clamped into the box the robot centre
    may use), mark what the robot sweeps on the way as covered, until no gap is left. Every step
    covers at least that cell, so the loop always ends."""
    from scipy import ndimage
    X, Y = _grid(world, cell)
    covered, _ = coverage(world, trail, cell)
    todo = reachable(world, cell) & ~covered
    lab, n = ndimage.label(todo)
    if n:
        size = ndimage.sum(todo, lab, np.arange(1, n + 1))
        todo &= np.isin(lab, 1 + np.flatnonzero(size >= min_cells))
    lo = np.array([world.R, world.R])
    hi = np.array([world.W - world.R, world.H - world.R])
    cur, fill = np.clip(np.asarray(pos[:2], float), lo, hi), []
    r2 = world.radius ** 2
    while todo.any():
        iy, ix = np.nonzero(todo)
        k = np.argmin((X[iy, ix] - cur[0]) ** 2 + (Y[iy, ix] - cur[1]) ** 2)
        q = np.clip([X[iy[k], ix[k]], Y[iy[k], ix[k]]], lo, hi)
        for t in np.linspace(0, 1, max(2, int(np.linalg.norm(q - cur) / cell) + 1)):
            p = cur + (q - cur) * t
            todo &= (X - p[0]) ** 2 + (Y - p[1]) ** 2 > r2
        fill.append(q)
        cur = q
    return fill


def main():
    ap = argparse.ArgumentParser(description='HW5 coverage plan v1 (dense way points + fill pass)')
    ap.add_argument('--map', default=default_map())
    ap.add_argument('--out', default='plan1.png')
    args = ap.parse_args()
    with open(args.map) as f:
        world = World(yaml.safe_load(f))
    path = plan_coverage(world)
    print(f'{len(path) - 1} way points, {length(path):.1f} m')

    # demo: a made-up run that drifts 12 cm off one lane for a while (more than margin)
    pts = [path[0]]
    for a, b in zip(path, path[1:]):
        pts += [a + (b - a) * t for t in np.linspace(0, 1, 10)[1:]]
    trail = np.array(pts)
    lane_y = np.unique(np.round(np.array(path[1:])[:, 1], 6))
    y_bad = lane_y[len(lane_y) // 2]
    bad = (np.abs(trail[:, 1] - y_bad) < 1e-6) & (trail[:, 0] > 0.3 * world.W) & (trail[:, 0] < 0.7 * world.W)
    trail[bad, 1] += 0.12

    fill = plan_gaps(world, trail, trail[-1])
    _, before = coverage(world, trail)
    grid, after = coverage(world, np.vstack([trail, trail[-1:], fill]) if fill else trail)
    print(f'demo: fill pass {len(fill)} way point(s); '
          f'coverage {before * 100:.1f} % -> {after * 100:.1f} % (max {max_coverage(world) * 100:.1f} %)')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6.4))
    draw_map(ax, world, grid)
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], 'o', color='gray', ms=2, label='way points')
    ax.plot(trail[:, 0], trail[:, 1], '-', color='#1f6fb4', lw=1, label='trajectory (demo)')
    if fill:
        g = reachable(world) & ~coverage(world, trail)[0]
        X, Y = _grid(world, 0.02)
        ax.plot(X[g], Y[g], 's', color='#c0392b', ms=1.5, label='gap (before fill)')
        f_ = np.vstack([trail[-1:], fill])
        ax.plot(f_[:, 0], f_[:, 1], '--', color='#e67e22', lw=1.5, label='fill pass')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    ax.set_title(f'{len(path) - 1} way points; coverage {before * 100:.1f} % -> {after * 100:.1f} %',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
