#!/usr/bin/env python3
"""Laptop simulator for HW5: runs the REAL localizer_node.py (+ ekf.py) and control.py
(+ planner.py) against a simulated robot and camera. No ROS needed: rclpy / messages are small
stubs and the clock is simulated. The robot moves like the calibration tables say, with random
per-run errors (TRUTH, guesses); the camera sees the tags of the map within its field of view.

    python3 sim.py                  # one run, saves sim.png
    python3 sim.py --runs 10        # statistics only
"""
import argparse
import json
import math
import os
import sys
import types

import numpy as np
import yaml

VERBOSE = False                                            # -v: print control's console output

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(REPO, 'landmark_nav'), os.path.join(REPO, 'robot_control')]

TRUTH = {
    'drive_err': 0.03,          # std of the true / table distance ratio (per run)
    'turn_err': 0.06,           # std of the true / table angle ratio, per direction (per run)
    'curve': 0.06,              # std of the heading drift while driving straight (rad per m, per run)
    'fps': 8.0,                 # detector output rate
    'latency': 0.15,            # s photo -> landmark_obs
    'cam_offset': 0.08,         # m camera ahead of the robot centre
    'half_fov': math.radians(31),
    'min_range': 0.25, 'max_range': 3.0,
    'max_view': math.radians(65),   # tag seen only within this angle of its normal
    'sr_per_m': 0.02, 'sb': math.radians(1.0),
    'start_err_xy': 0.03, 'start_err_th': math.radians(3),
}
LOCALIZER = {                   # what hw5_launch.py gives the localizer
    'sigma_th_per_rad': 0.15,
    'cam_offset': 0.08,
}


# ===================================================================== ROS stubs + simulated clock
class Clock:
    t = 0.0


def install_stubs(params, quiet=True):
    class Value:
        def __init__(self, v):
            self.value = v

    class Time:
        def __init__(self):
            self.nanoseconds = int(Clock.t * 1e9)

        def to_msg(self):
            return None

    class Logger:
        def info(self, m, **k):
            if not quiet:
                print('[info]', m)

        def warn(self, m, **k):
            if not quiet:
                print('[warn]', m)

    class Pub:
        def __init__(self):
            self.last = None

        def publish(self, m):
            self.last = m

    class Node:
        def __init__(self, name):
            self.subs, self.timers, self.pubs = {}, [], {}

        def declare_parameter(self, k, v):
            return Value(params.get(k, v))

        def create_subscription(self, typ, topic, cb, q):
            self.subs[topic] = cb

        def create_publisher(self, typ, topic, q):
            self.pubs[topic] = Pub()
            return self.pubs[topic]

        def create_timer(self, period, cb):
            self.timers.append((period, cb))

        def get_logger(self):
            return Logger()

        def get_clock(self):
            return types.SimpleNamespace(now=Time)

        def destroy_node(self):
            pass

    def msg_class(*fields):
        class M:
            def __init__(self, **k):
                for f in fields:
                    setattr(self, f, None)
                self.__dict__.update(k)
        return M

    class Pose:
        def __init__(self):
            ns = types.SimpleNamespace
            self.header = ns(stamp=None, frame_id='')
            self.pose = ns(pose=ns(position=ns(x=0.0, y=0.0, z=0.0),
                                   orientation=ns(x=0.0, y=0.0, z=0.0, w=1.0)), covariance=None)

    mods = {
        'rclpy': types.SimpleNamespace(init=lambda *a: None, ok=lambda: True, shutdown=lambda: None),
        'rclpy.node': types.SimpleNamespace(Node=Node),
        'geometry_msgs': types.ModuleType('geometry_msgs'),
        'geometry_msgs.msg': types.SimpleNamespace(PoseWithCovarianceStamped=Pose),
        'std_msgs': types.ModuleType('std_msgs'),
        'std_msgs.msg': types.SimpleNamespace(Float32MultiArray=msg_class('data'), Int32=msg_class('data'),
                                              String=msg_class('data')),
    }
    for k, v in mods.items():
        sys.modules[k] = v


# ===================================================================== simulation
def visible(world, tags, cam, th, T, rng):
    obs = []
    for lid, (tx, ty, facing) in tags.items():
        d = np.array([tx, ty]) - cam
        r = float(np.linalg.norm(d))
        if not T['min_range'] < r < T['max_range']:
            continue
        b = math.atan2(math.sin(math.atan2(d[1], d[0]) - th), math.cos(math.atan2(d[1], d[0]) - th))
        if abs(b) > T['half_fov']:
            continue
        view = math.atan2(-d[1], -d[0]) - facing
        if abs(math.atan2(math.sin(view), math.cos(view))) > T['max_view']:
            continue
        sr, sb = T['sr_per_m'] * r, T['sb']
        obs.append({'id': lid, 'r': round(r + rng.normal(0, sr), 4), 'b': round(b + rng.normal(0, sb), 5),
                    'sr': round(sr, 4), 'sb': round(sb, 5)})
    return obs


def run(map_file, ctl_set, loc_set, T, seed, t_max=600.0):
    import control
    import localizer_node
    import planner
    import robot_control.motion as mo

    rng = np.random.default_rng(seed)
    localizer_node.time = types.SimpleNamespace(monotonic=lambda: Clock.t)   # simulated clock
    Clock.t = 0.0
    params = dict(LOCALIZER, map_file=map_file)
    params.update(loc_set)
    sys.modules['rclpy.node'].Node.declare_parameter = \
        lambda self, k, v: types.SimpleNamespace(value=params.get(k, v))
    loc = localizer_node.Localizer()
    world, path = control.load_map(map_file)
    with open(map_file) as f:
        tags = {str(k): (float(v['x']), float(v['y']), math.radians(float(v.get('yaw_deg', 0.0))))
                for k, v in (yaml.safe_load(f).get('landmarks') or {}).items()}
    cfg = dict(control.DEFAULTS, **ctl_set)
    ctl = control.PivotController(path, cfg, mo, world,
                                      say=(lambda m: print(f'[{Clock.t:6.2f}] {m}')) if VERBOSE else None)
    String = sys.modules['std_msgs.msg'].String
    F32 = sys.modules['std_msgs.msg'].Float32MultiArray

    def est():
        m = loc.pub.last
        q, cov = m.pose.pose.orientation, m.pose.covariance
        return ((m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)),
                tuple(math.sqrt(max(0.0, cov[i])) for i in (0, 7, 35)))

    # true robot: moves like the tables say, with this run's errors
    true = np.array([world.start[0], world.start[1], world.start_th])
    true += [rng.normal(0, T['start_err_xy']), rng.normal(0, T['start_err_xy']), rng.normal(0, T['start_err_th'])]
    k_drive = 1 + rng.normal(0, T['drive_err'])
    k_turn = {1: 1 + rng.normal(0, T['turn_err']), -1: 1 + rng.normal(0, T['turn_err'])}
    curve = rng.normal(0, T['curve'])
    seg, seg_done = None, 0.0                              # (kind, sign, start), amount done

    dt, ctl_dt = 0.01, 1.0 / cfg['rate']
    next_ctl = next_frame = 0.0
    pending, log = [], []
    loc.on_timer()
    L = R = 0.0
    while Clock.t < t_max and not ctl.done:
        Clock.t = round(Clock.t + dt, 6)
        if Clock.t >= next_ctl - 1e-9:                     # 20 Hz: localizer predict, then controller
            next_ctl += ctl_dt
            loc.on_timer()
            ctl.n_updates = loc.n_updates                  # = the landmark_updates topic ('verify')
            pose, sigma = est()
            L, R = ctl.tick(Clock.t, pose, sigma)
            loc.on_cmd(F32(data=[L, R]))
            kind = localizer_node.classify(L, R)
            if (kind and (kind[0], kind[1])) != (seg and (seg[0], seg[1])):
                seg, seg_done = ((kind[0], kind[1], Clock.t) if kind else None), 0.0
            log.append((Clock.t, *true, *pose, *sigma, L, R, ctl.state))
        if seg:                                            # true motion this physics step
            kind, sign, t0 = seg
            if kind == 'drive':
                total = localizer_node.table_inverse(Clock.t - t0, mo.DRIVE_TABLE) * k_drive
                ds, seg_done = total - seg_done, total
                true[0] += ds * math.cos(true[2])
                true[1] += ds * math.sin(true[2])
                true[2] += curve * ds
            else:
                table = mo.CCW_TABLE if sign > 0 else mo.CW_TABLE
                total = localizer_node.table_inverse(Clock.t - t0, table) * k_turn[sign]
                da, seg_done = total - seg_done, total
                true[2] += sign * math.radians(da)
        if Clock.t >= next_frame - 1e-9:                   # camera
            next_frame += 1.0 / T['fps']
            cam = true[:2] + T['cam_offset'] * np.array([math.cos(true[2]), math.sin(true[2])])
            pending.append((Clock.t + T['latency'], Clock.t, visible(world, tags, cam, true[2], T, rng)))
        while pending and pending[0][0] <= Clock.t:
            _, stamp, obs = pending.pop(0)
            loc.on_obs(String(data=json.dumps({'stamp': stamp, 'obs': obs})))
    loc.destroy_node()

    arr = np.array([r[:10] for r in log], dtype=float)
    states = [r[12] for r in log]
    true_xy, est_xy = arr[:, 1:3], arr[:, 4:6]
    grid, frac = planner.coverage(world, true_xy[::5])
    return {'log': arr, 'states': states, 'path': np.array(path), 'world': world, 'grid': grid,
            'time': Clock.t, 'done': ctl.done, 'coverage': frac,
            'est_err': float(np.max(np.linalg.norm(true_xy - est_xy, axis=1))),
            'wall_gap': float(min(world.wall_dist(q) for q in true_xy) - world.clearance),   # body edge -> wall
            'boundary': ctl.n_boundary, 'updates': loc.n_updates}


def plot(res, fn):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import planner
    fig, ax = plt.subplots(figsize=(6, 6.4))
    planner.draw_map(ax, res['world'], res['grid'])
    log = res['log']
    ax.plot(res['path'][:, 0], res['path'][:, 1], '--', color='gray', lw=1, label='planned lanes')
    ax.plot(log[:, 1], log[:, 2], color='#1f6fb4', lw=1.5, label='true')
    ax.plot(log[:, 4], log[:, 5], color='#d0521b', lw=0.8, label='estimated (localizer)')
    ax.set_title(f'simulated run: {res["time"]:.0f} s, {res["coverage"] * 100:.1f} % covered', fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fn, dpi=130)
    plt.close(fig)


def kv(items):
    out = {}
    for s in items or []:
        k, v = s.split('=', 1)
        try:
            out[k] = eval(v, {'math': math})
        except Exception:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default=os.path.join(HERE, '..', 'config', 'map_hw5.yaml'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--set', action='append', help='control setting, e.g. realign_tol_deg=20')
    ap.add_argument('--loc', action='append', help='localizer parameter, e.g. meas_scale=2.0')
    ap.add_argument('--truth', action='append', help='simulated world, e.g. fps=5')
    ap.add_argument('-v', '--verbose', action='store_true', help="print control's console output")
    args = ap.parse_args()
    global VERBOSE
    VERBOSE = args.verbose
    install_stubs({})
    T = dict(TRUTH, **kv(args.truth))
    map_file = os.path.abspath(args.map)
    rs = [run(map_file, kv(args.set), kv(args.loc), T, args.seed + i) for i in range(args.runs)]
    for r in rs:
        print(f'{"done" if r["done"] else "NOT done"} in {r["time"]:.0f} s, coverage {r["coverage"] * 100:.1f} %, '
              f'max localizer error {r["est_err"] * 100:.1f} cm, min body-wall gap {r["wall_gap"] * 100:.1f} cm, '
              f'virtual-wall stops {r["boundary"]}, tag updates {r["updates"]}')
    if args.runs == 1:
        fn = os.path.join(os.getcwd(), 'sim.png')
        plot(rs[0], fn)
        print(f'saved {fn}')


if __name__ == '__main__':
    main()
