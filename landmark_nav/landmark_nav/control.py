#!/usr/bin/env python3
"""HW5 controller ("roomba"): covers the arena with back-and-forth lanes (planner.py).

    detector_node   camera -> landmark_obs                              (AprilTags)
    localizer_node  motor_commands + landmark_obs -> robot_pose (EKF in the known map)
    control         robot_pose -> motor_commands                        (this file)

Behaviours, subsumption style (a higher one overrides the ones below it):
    1. stay inside   virtual walls: if the estimated robot body comes within wall_buffer of a wall
                     while driving out, stop and turn back toward the lane; if that turn is too
                     small to make, turn to face away from the wall and back off until the robot is
                     on the lane area again (the robot cannot sense real walls)
    2. relocalize    after every turn, stand still until a tag is fused ('verify'), then re-aim
    3. cover         drive the lanes: straight legs at DRIVE_CMD, timed turns in place at the ends,
                     a short re-aim turn if the heading drifts too far

Run (motor_control, camera, then hw5_launch.py for the detector + localizer):
    ros2 run landmark_nav control
Writes <log_dir>/hw5_<time>.csv and ..._path.csv  ->  python3 plot_run.py <csv>
"""
import csv
import math
import os
import time

import numpy as np

try:
    from landmark_nav import planner
except ImportError:                                   # sim.py / laptop, from this folder
    import planner

DEFAULTS = {
    'rate': 20.0,                 # Hz (motor_control stops after 0.15 s without a command)
    'start_wait': 1.0,            # s standing still at the start (first fix)
    'aim_tol_deg': 12.0,          # turn before a leg if the heading error is larger (smaller turns
                                  #   are poorly modelled by the turn tables: they are extrapolated)
    'max_turns_in_row': 3,        # after this many turns without driving `turn_reset_dist` in between,
    'turn_reset_dist': 0.10,      #   drive anyway (stops back-and-forth turning if the turn tables are off)
    'lookahead': 0.3,             # m: steer to the lane point this far ahead (keeps the robot on its lane)
    'realign_tol_deg': 6.0,      # while driving: re-aim if the error grows past this ...
    'realign_min_dist': 0.1,     # m ... and the waypoint is still this far
    'near': 0.03,                 # m waypoint reached (also when it is passed)
    'verify_max': 2.0,            # s after a turn: wait at most this long for a tag (then drive on)
    'wall_buffer': 0.02,          # m: stop when the estimated body is this close to a wall. Must be
                                  #   smaller than wall_margin (the lanes are wall_margin from the walls)
    'backoff_max': 0.15,          # m: drive at most this far away from a wall when backing off
    'print_dist': 0.3,            # m between 'driving: ...' progress lines
}


def fmt_pose(pose):
    x, y, th = pose[:3]
    return f'est=({x:.3f}, {y:.3f}, {math.degrees(th):+.1f}deg)'


def fmt_sigma(sigma):
    sx, sy, sth = sigma
    return f'sigma=({sx:.3f}, {sy:.3f}, {math.degrees(sth):.1f}deg)'


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class PivotController:
    """No ROS: tick(t, pose, sigma) -> (L, R). `mo` is robot_control.motion (calibration + helpers)."""

    def __init__(self, path, cfg, mo, world, say=None):
        self.path = np.array(path, dtype=float)
        self.world = world
        self.n_boundary = 0                                # stay-inside interventions
        self.c = cfg
        self.mo = mo
        self.i = 1                                         # waypoint we are driving to
        self.state, self.t_state = 'settle', None
        self.t_motion = 0.0                                # start of the current drive / turn (ramp)
        self.spin_sign, self.spin_end = 0, 0.0
        self.last_xy = None
        self.turns_in_row = 0
        self.since_turn = 0.0                              # m driven since the last turn
        self.n_updates = 0                                 # localizer's landmark_updates (fed by main / sim)
        self.n_at_verify = 0
        self.say = say or (lambda msg: None)               # console output (main: print; sim: silent)
        self.pose, self.sigma = None, None                 # latest, for the messages
        self.announced = 0                                 # last waypoint printed as '--> waypoint'
        self.since_print = 0.0
        self.n_verify, self.n_verify_fused = 0, 0          # statistics for the final line
        self.t_still = 0.0                                 # s not driving (settle, spin, verify)
        self.backoff = False                               # stay-inside: turning / driving away from a wall
        self.backoff_from = None
        wm = world.wall_margin
        if not 0.0 <= cfg['wall_buffer'] < wm:              # stop line must lie between the lanes and the walls
            buf = max(0.0, 0.5 * wm)
            self.say(f'wall_buffer {cfg["wall_buffer"]:.3f} m is not below wall_margin {wm:.3f} m -> using {buf:.3f} m')
            self.c = cfg = dict(cfg, wall_buffer=buf)

    # ---------------------------------------------------------------- helpers
    def _set(self, state, t):
        self.state, self.t_state = state, t

    def _ramp(self, t):
        """motion.send's ramp. Counted from one tick BEFORE the motion starts, so the first command
        is already non-zero and the localizer times the motion exactly as long as it was planned."""
        r = self.mo.RAMP_SECONDS
        return 1.0 if r <= 0 else min(1.0, (t - self.t_motion + 1.0 / self.c['rate']) / r)

    def _advance(self, p):
        """Skip waypoints that are reached or passed. False when the last one is done."""
        while self.i < len(self.path):
            wp, prev = self.path[self.i], self.path[self.i - 1]
            d = float(np.linalg.norm(wp - p))
            if d < self.c['near'] or np.dot(wp - p, wp - prev) < 0.0:
                how = 'reached' if d < self.c['near'] else 'passed'
                self.say(f'  waypoint {self.i} {how} ({d * 100:.1f} cm away): {fmt_pose(self.pose)}')
                self.i += 1
            else:
                return True
        return False

    def _target(self, p):
        """Point to steer to: `lookahead` m ahead on the current leg (never past its end), so a robot
        that drifted off the lane is pulled back onto the lane, not just pointed at its end."""
        a, b = self.path[self.i - 1], self.path[self.i]
        n = float(np.linalg.norm(b - a))
        if n < 1e-6:
            return b
        u = (b - a) / n
        s = float(np.dot(p - a, u)) + self.c['lookahead']
        return b if s >= n else a + u * s

    def _heading_err(self, pose):
        q = self._target(np.asarray(pose[:2]))
        return wrap(math.atan2(q[1] - pose[1], q[0] - pose[0]) - pose[2])

    def _start_spin(self, t, err):
        """Timed turn in place by err, then 'verify'. False if below MIN_TURN_DEG or too many turns."""
        deg = abs(math.degrees(err))
        if deg < self.mo.MIN_TURN_DEG or self.turns_in_row >= self.c['max_turns_in_row']:
            return False
        self.turns_in_row += 1
        self.since_turn = 0.0
        self.spin_sign = 1 if err > 0 else -1
        table = self.mo.CCW_TABLE if self.spin_sign > 0 else self.mo.CW_TABLE
        self.spin_end = t + self.mo.table_time(deg, table)
        self.t_motion = t
        self._set('spin', t)
        return True

    def _start_leg(self, t, pose):
        """At a waypoint (or after a turn): turn first if needed, else drive."""
        p = np.asarray(pose[:2])
        if not self._advance(p):
            self._set('done', t)
            return
        if self.i != self.announced:
            self.announced = self.i
            wx, wy = self.path[self.i]
            self.say(f'--> waypoint {self.i}/{len(self.path) - 1} ({wx:.2f}, {wy:.2f}): '
                     f'{np.linalg.norm(self.path[self.i] - p):.2f} m, {fmt_pose(pose)}')
        err = self._heading_err(pose)
        if abs(err) > math.radians(self.c['aim_tol_deg']):
            if self._start_spin(t, err):
                self.say(f'  aim turn {math.degrees(err):+.1f}deg')
                return
            if self.turns_in_row >= self.c['max_turns_in_row']:
                self.say(f'  {self.turns_in_row} turns in a row -> driving with heading error '
                         f'{math.degrees(err):+.1f}deg')
        if self._leaving(pose):                            # never drive on toward a wall
            self._stay_inside(t, pose)
            return
        if self.state != 'drive':
            self.since_print = 0.0
            self.t_motion = t
        self._set('drive', t)

    def _leaving(self, pose):
        """Virtual walls: the estimated body (clearance) is within wall_buffer of a wall and the robot
        is heading toward that wall."""
        x, y, th = pose[:3]
        r, W, H = self.world.clearance + self.c['wall_buffer'], self.world.W, self.world.H
        c, s = math.cos(th), math.sin(th)
        return (x < r and c < 0) or (x > W - r and c > 0) or (y < r and s < 0) or (y > H - r and s > 0)

    def _inward_err(self, pose):
        """Heading error to the nearest point of the lane area (the box R from the walls)."""
        w, p = self.world, np.asarray(pose[:2])
        q = np.clip(p, [w.R, w.R], [w.W - w.R, w.H - w.R])
        if np.linalg.norm(q - p) < 1e-6:
            return 0.0
        return wrap(math.atan2(q[1] - p[1], q[0] - p[0]) - pose[2])

    def _back_inside(self, pose):
        """Backing off is done: on the lane area again (1 cm slack), or backoff_max driven."""
        p = np.asarray(pose[:2])
        return (self.world.wall_dist(p) >= self.world.R - 0.01
                or np.linalg.norm(p - self.backoff_from) >= self.c['backoff_max'])

    def _stay_inside(self, t, pose):
        """Behaviour 1: stop; turn toward the lane if that heading points away from the wall, else
        (or if that turn is too small to make) face away from the wall and back off."""
        self.turns_in_row = 0
        self.n_boundary += 1
        err = self._heading_err(pose)
        after = (pose[0], pose[1], pose[2] + err)          # heading once turned toward the lane
        if not self._leaving(after) and self._start_spin(t, err):
            self.say(f'  boundary: {fmt_pose(pose)} at a virtual wall -> turn {math.degrees(err):+.1f}deg')
            return
        self.backoff, self.backoff_from = True, np.asarray(pose[:2], float)
        err = self._inward_err(pose)
        self.say(f'  boundary: {fmt_pose(pose)} at a virtual wall -> back off (turn {math.degrees(err):+.1f}deg)')
        if not self._start_spin(t, err):                   # already facing away: just drive off
            self.t_motion = t
            self._set('backoff', t)

    def _drove(self, step):
        self.since_turn += step
        if self.since_turn > self.c['turn_reset_dist']:
            self.turns_in_row = 0

    # ---------------------------------------------------------------- main
    def tick(self, t, pose, sigma):
        c, mo = self.c, self.mo
        p = np.asarray(pose[:2])
        self.pose, self.sigma = pose, sigma
        if self.t_state is None:
            self.t_state = t
            self.t_last = t
        if self.state not in ('drive', 'backoff'):
            self.t_still += t - self.t_last
        self.t_last = t
        if self.last_xy is not None and self.state in ('drive', 'backoff'):
            step = float(np.linalg.norm(p - self.last_xy))
            self._drove(step)
            self.since_print += step
            if self.since_print >= c['print_dist'] and self.i < len(self.path):
                self.since_print = 0.0
                self.say(f'  driving: {fmt_pose(pose)}  {np.linalg.norm(self.path[self.i] - p):.2f} m to go, '
                         f'{fmt_sigma(sigma)}')
        self.last_xy = p

        if self.state == 'settle' and t - self.t_state >= c['start_wait']:
            self._start_leg(t, pose)
        elif self.state == 'spin' and t >= self.spin_end:
            self.n_at_verify = self.n_updates
            self.n_verify += 1
            self._set('verify', t)
        elif self.state == 'verify':
            fused = self.n_updates > self.n_at_verify
            if (fused or t - self.t_state >= c['verify_max']) and self.backoff:
                if self._back_inside(pose):                # e.g. the tag fix moved the estimate inside
                    self.backoff = False
                    self._start_leg(t, pose)
                elif abs(self._inward_err(pose)) > math.radians(45) and self._start_spin(t, self._inward_err(pose)):
                    pass                                   # still facing the wall: turn away again
                elif not self._leaving(pose):
                    self.t_motion = t
                    self._set('backoff', t)
                else:                                      # cannot turn away now: stand, try again
                    self.turns_in_row = 0
                    self.n_at_verify, self.t_state = self.n_updates, t
            elif fused or t - self.t_state >= c['verify_max']:
                if fused:
                    self.n_verify_fused += 1
                    self.say(f'  verify: tag fused after {t - self.t_state:.1f} s, {fmt_pose(pose)}, '
                             f'heading error {math.degrees(self._heading_err(pose)):+.1f}deg')
                else:
                    self.say(f'  verify: no tag in {c["verify_max"]:.1f} s -> heading from the turn table '
                             f'({fmt_sigma(sigma)})')
                self._start_leg(t, pose)                   # re-checks the heading with the corrected estimate
        elif self.state == 'backoff':
            if self._leaving(pose):                        # heading back toward the wall: turn away first
                self.turns_in_row = 0
                if not self._start_spin(t, self._inward_err(pose)):
                    self.n_at_verify = self.n_updates
                    self._set('verify', t)                 # stand still (never drive toward the wall)
            elif self._back_inside(pose):
                self.backoff = False
                self.say(f'  back off done: {fmt_pose(pose)}')
                self._start_leg(t, pose)
        elif self.state == 'drive':
            i_before = self.i
            if not self._advance(p):
                self._set('done', t)
            elif self.i != i_before:                       # lane end: turn if needed, else drive on
                self._start_leg(t, pose)
            elif self._leaving(pose):                      # behaviour 1 (stay inside) overrides cover
                self._stay_inside(t, pose)
            else:
                err = self._heading_err(pose)
                d = float(np.linalg.norm(self.path[self.i] - p))
                if (abs(err) > math.radians(c['realign_tol_deg']) and d > c['realign_min_dist']
                        and self._start_spin(t, err)):
                    self.say(f'  realign turn {math.degrees(err):+.1f}deg ({d:.2f} m to go), {fmt_pose(pose)}')

        if self.state in ('drive', 'backoff'):
            k = self._ramp(t)
            return mo.DRIVE_CMD * k, mo.DRIVE_CMD * k
        if self.state == 'spin':
            L, R = mo.spin_commands(self.spin_sign, mo.BASE_TURN)
            k = self._ramp(t)
            return L * k, R * k
        return 0.0, 0.0

    @property
    def done(self):
        return self.state == 'done'


def load_map(map_file):
    """World and the coverage path (list of (x, y))."""
    import yaml
    with open(map_file) as f:
        world = planner.World(yaml.safe_load(f))
    path = [tuple(map(float, q)) for q in planner.plan_coverage(world)]
    return world, path


# ===================================================================== ROS node
def main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from std_msgs.msg import Float32MultiArray, Int32

    import robot_control.motion as mo

    rclpy.init()
    node = rclpy.create_node('control')
    p = node.declare_parameter
    map_file = os.path.expanduser(p('map_file', planner.default_map()).value)
    log_dir = os.path.expanduser(p('log_dir', '~/ros2_ws/src/26fall_cse276a/traj_log').value)
    cfg = {k: p(k, v).value for k, v in DEFAULTS.items()}
    log = node.get_logger()

    def say(msg):
        print(msg, flush=True)                             # flush: ros2 run buffers stdout otherwise

    world, path = load_map(map_file)
    ctl = PivotController(path, cfg, mo, world, say=say)
    say(f'coverage path from {map_file}: {(len(path) - 1) // 2} lanes, {planner.length(path):.1f} m')

    pub = node.create_publisher(Float32MultiArray, 'motor_commands', 10)
    state = {'pose': None, 'sigma': None, 'updates': None}

    def on_pose(msg):
        q, cov = msg.pose.pose.orientation, msg.pose.covariance
        state['pose'] = (msg.pose.pose.position.x, msg.pose.pose.position.y, 2.0 * math.atan2(q.z, q.w))
        state['sigma'] = tuple(math.sqrt(max(0.0, cov[i])) for i in (0, 7, 35))

    node.create_subscription(PoseWithCovarianceStamped, 'robot_pose', on_pose, 10)

    def on_updates(msg):                                   # tag updates used by the localizer (verify)
        ctl.n_updates = state['updates'] = msg.data

    node.create_subscription(Int32, 'landmark_updates', on_updates, 10)

    def send(L, R):
        msg = Float32MultiArray()
        msg.data = [float(L), float(R)]
        pub.publish(msg)

    os.makedirs(log_dir, exist_ok=True)
    name = os.path.join(log_dir, f'hw5_{time.strftime("%m%d_%H%M%S")}.csv')
    with open(name.replace('.csv', '_path.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['x', 'y'])
        w.writerows(path)
    log_f = open(name, 'w', newline='')
    out = csv.writer(log_f)
    out.writerow(['t', 'x', 'y', 'theta', 'sx', 'sy', 'stheta', 'L', 'R', 'state'])

    # the start pose in map_hw5.yaml must be the localizer's start pose (same map_file)
    while rclpy.ok() and (state['pose'] is None or state['updates'] is None):
        log.info('waiting for robot_pose and landmark_updates (is the localizer running with map_file?)',
                 throttle_duration_sec=2.0)
        rclpy.spin_once(node, timeout_sec=0.1)
    x0, y0, _ = state['pose']
    if math.hypot(x0 - world.start[0], y0 - world.start[1]) > 0.2:
        log.warn(f'robot_pose starts at ({x0:.2f}, {y0:.2f}), not at the map start: '
                 'is the localizer running with -p map_file:=... ?')
    say(f'start: {fmt_pose(state["pose"])}  {fmt_sigma(state["sigma"])}')

    trail = []                                             # estimated positions, for the coverage
    t0 = time.monotonic()
    period = 1.0 / cfg['rate']
    try:
        while rclpy.ok() and not ctl.done:
            t_next = time.monotonic() + period
            t = time.monotonic() - t0
            L, R = ctl.tick(t, state['pose'], state['sigma'])
            send(L, R)
            trail.append(state['pose'][:2])
            out.writerow([f'{t:.3f}', *(f'{v:.4f}' for v in state['pose']), *(f'{v:.4f}' for v in state['sigma']),
                          f'{L:.3f}', f'{R:.3f}', ctl.state])
            while time.monotonic() < t_next:
                rclpy.spin_once(node, timeout_sec=max(0.0, t_next - time.monotonic()))
        if ctl.done:
            t_end = time.monotonic() - t0
            _, frac = planner.coverage(world, trail[::5])
            say(f'== done at t = {t_end:.1f} s: {fmt_pose(state["pose"])}  {fmt_sigma(state["sigma"])}')
            say(f'   coverage (from the estimate) {frac * 100:.1f} % of the arena '
                f'(plan: max {planner.max_coverage(world) * 100:.1f} %); {ctl.n_verify} turn check(s) '
                f'({ctl.n_verify_fused} with a tag), {ctl.n_boundary} virtual-wall stop(s), '
                f'not driving {ctl.t_still:.1f} s')
            say(f'   log: {name}')
    except KeyboardInterrupt:
        say(f'== stopped (Ctrl-C) at waypoint {ctl.i}/{len(path) - 1}: {fmt_pose(state["pose"])}')
    finally:
        log_f.close()
        end = time.monotonic() + 1.0
        while time.monotonic() < end:                      # leave the robot stopped
            try:
                send(0.0, 0.0)
            except Exception:
                break
            time.sleep(0.05)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
