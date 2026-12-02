#!/usr/bin/env python3
"""HW5 coverage planner: back-and-forth ("lawnmower" / boustrophedon) lanes.

The robot cleans a strip 2 * radius wide. The lanes run along x and stay R = clearance + wall_margin
from the walls (the virtual boundary; clearance = robot centre -> farthest point of its body). They
are at most 2 * (radius - margin) apart, so neighbouring strips overlap by 2 * margin: even if the
robot is up to `margin` off its lane, no gap is left between two lanes. Even if it is up to
`wall_margin` off toward a wall, its body does not touch the wall:

    -> -> -> -> -> ┐
    ┌ <- <- <- <- <┘
    └> -> -> -> -> ┐
         ...

control.py drives these way points. Run this file on a laptop to see the plan and its coverage:
    python3 landmark_nav/landmark_nav/planner.py            # saves plan.png
No ROS imports.
"""
import argparse
import math
import os

import numpy as np
import yaml


class World:
    def __init__(self, cfg):
        self.W = float(cfg['world']['width'])
        self.H = float(cfg['world']['height'])
        self.radius = float(cfg['robot']['radius'])
        self.margin = float(cfg['robot']['margin'])                       # allowed tracking error (lane overlap)
        self.clearance = float(cfg['robot'].get('clearance', self.radius))  # centre -> farthest body point
        # allowed error TOWARD a wall: the body keeps this much space from the walls (default: margin)
        self.wall_margin = float(cfg['robot'].get('wall_margin', self.margin))
        self.R = self.clearance + self.wall_margin                          # lanes stay this far from walls
        s = cfg['start']
        self.start = np.array([float(s['x']), float(s['y'])])
        self.start_th = math.radians(float(s.get('theta_deg', 0.0)))
        self.landmarks = {str(k): (float(v['x']), float(v['y']), float(v.get('yaw_deg', 0.0)))
                          for k, v in (cfg.get('landmarks') or {}).items()}

    def wall_dist(self, p):
        """Distance from point p to the nearest wall."""
        return min(p[0], self.W - p[0], p[1], self.H - p[1])


def plan_coverage(world):
    """Waypoints: start, then the two ends of every lane, alternating direction."""
    x0, x1 = world.R, world.W - world.R
    y0, y1 = world.R, world.H - world.R
    n = int(math.ceil((y1 - y0) / (2 * (world.radius - world.margin)))) + 1   # spacing <= 2 (r - m)
    path = [world.start]
    for k, y in enumerate(np.linspace(y0, y1, n)):
        a, b = (x0, x1) if k % 2 == 0 else (x1, x0)
        for x in (a, b):
            p = np.array([x, y])
            if np.linalg.norm(p - path[-1]) > 0.01:                        # start may already be there
                path.append(p)
    return path


def length(path):
    return float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(path, path[1:])))


def coverage(world, xy, cell=0.02):
    """Cells of the arena swept by the robot (a disk of `radius`) moving along xy.
    Returns (covered grid, fraction of the arena covered)."""
    gx = np.arange(cell / 2, world.W, cell)
    gy = np.arange(cell / 2, world.H, cell)
    X, Y = np.meshgrid(gx, gy)
    covered = np.zeros(X.shape, bool)
    xy = np.asarray(xy, float)
    pts = [xy[0]]
    for a, b in zip(xy, xy[1:]):                                          # points every `cell` m
        k = max(1, int(np.linalg.norm(b - a) / cell))
        pts += [a + (b - a) * t for t in np.arange(1, k + 1) / k]
    r2 = world.radius ** 2
    for p in pts:
        covered |= (X - p[0]) ** 2 + (Y - p[1]) ** 2 <= r2
    return covered, float(covered.mean())


def max_coverage(world):
    """Best possible: the robot centre stays >= R from the walls, so a band of R - radius is never swept."""
    e = world.R - world.radius
    return (world.W - 2 * e) * (world.H - 2 * e) / (world.W * world.H)


def draw_map(ax, world, covered=None):
    """Arena, virtual boundary, tags, start, and (optionally) the covered cells."""
    from matplotlib.patches import Rectangle
    if covered is not None:
        ax.imshow(covered, origin='lower', extent=(0, world.W, 0, world.H), cmap='Greens',
                  vmin=0, vmax=2.5, interpolation='nearest')
    ax.add_patch(Rectangle((0, 0), world.W, world.H, fill=False, lw=2, color='black'))
    ax.add_patch(Rectangle((world.R, world.R), world.W - 2 * world.R, world.H - 2 * world.R,
                           fill=False, ls='--', lw=0.8, color='gray'))
    for name, (x, y, yaw) in world.landmarks.items():
        n = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        t = np.array([-n[1], n[0]]) * 0.08
        p = np.array([x, y])
        ax.plot(*zip(p - t, p + t), color='black', lw=6, solid_capstyle='butt')
        ax.text(*(p - n * 0.12), name, ha='center', va='center', fontsize=7)
    ax.plot(*world.start, 'o', ms=8, color='#2a7a2a', zorder=5)
    ax.set_xlim(-0.25, world.W + 0.25)
    ax.set_ylim(-0.25, world.H + 0.25)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')


def default_map():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.join(here, '..', 'config', 'map_hw5.yaml')]
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(get_package_share_directory('landmark_nav'), 'config', 'map_hw5.yaml'))
    except Exception:
        pass
    return next((os.path.normpath(c) for c in candidates if os.path.isfile(c)), candidates[0])


def main():
    ap = argparse.ArgumentParser(description='HW5 coverage plan')
    ap.add_argument('--map', default=default_map())
    ap.add_argument('--out', default='plan.png')
    args = ap.parse_args()
    with open(args.map) as f:
        world = World(yaml.safe_load(f))
    path = plan_coverage(world)
    grid, frac = coverage(world, path)
    lanes = (len(path) - 1) // 2
    print(f'lanes stay {world.R * 100:.0f} cm from the walls (clearance {world.clearance * 100:.0f} + '
          f'wall_margin {world.wall_margin * 100:.0f} cm)')
    if world.wall_dist(world.start) < world.R - 0.005:
        print(f'WARNING: the start pose is only {world.wall_dist(world.start) * 100:.0f} cm from a wall '
              f'(lanes: {world.R * 100:.0f} cm); move start in the map')
    print(f'{lanes} lanes, {len(path) - 1} legs, {length(path):.1f} m; '
          f'coverage {frac * 100:.1f} % of the arena (max possible {max_coverage(world) * 100:.1f} %)')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6.4))
    draw_map(ax, world, grid)
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], '-o', color='#1f6fb4', lw=1.5, ms=3)
    ax.set_title(f'Coverage plan: {lanes} lanes, {length(path):.1f} m, {frac * 100:.1f} % covered',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
