#!/usr/bin/env python3
"""AprilTag landmark detector: several tag families and sizes.

Subscribes:  camera/image_raw (sensor_msgs/Image), camera/camera_info
Publishes:   landmark_obs (std_msgs/String, JSON):
    {"stamp": 1729800000.12,
     "obs": [{"id": "tag3", "r": 1.23, "b": 0.10, "sr": 0.03, "sb": 0.017}, ...]}
    id     = the tag's name in the map yaml ("tag<ID>" for default-family tags not in the map)
    r      = horizontal distance camera -> tag center (m)
    b      = bearing, radians, + = tag is to the LEFT of the camera axis
    sr, sb = 1-sigma uncertainty of r and b

Family and size come from the map yaml (landmarks_file):
    tag_size: 0.173            # default size    (else the `tag_size` parameter)
    tag_family: 36h11          # default family  (else the `tag_family` parameter)
    landmarks:
      tag8: {x: .., y: .., yaw_deg: ..}                                     # default family / size
      big4: {x: .., y: .., yaw_deg: .., family: 41h12, id: 4, size: 0.109}  # other family / size
The id is the number in the name (tag8 -> 8) unless `id:` is given (needed when two families
use the same number).

Size = side of the square through the four detected corners:
    36h11, 25h9, 16h5:  the outer edge of the BLACK square (8 of the 10 cells of 36h11)
    41h12:              the WHITE square inside the black ring = 5 of the 9 cells of the tag
                        (whole printed tag 19.6 cm -> 19.6 * 5 / 9 = 10.9 cm)
OpenCV ArUco detects 16h5, 25h9, 36h10, 36h11; 41h12 is not in OpenCV and uses pupil_apriltags
(pip install pupil-apriltags). The tag position comes from cv2.solvePnP on the four corners of
the undistorted image.

Run (the launch file does this):
    ros2 run landmark_nav detector --ros-args -p tag_size:=0.173
"""
import json
import math
import re

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

APRILTAG3 = {'41h12': 'tagStandard41h12'}       # families OpenCV does not have -> pupil_apriltags


def norm_family(f):
    """'tag36h11', 'tagStandard41h12', '36h11' -> '36h11' / '41h12'."""
    f = str(f).lower()
    for pre in ('tag', 'standard'):
        f = f[len(pre):] if f.startswith(pre) else f
    return f


def make_detector(family, prm):
    """Function gray -> [(id, 4x2 corners TL TR BR BL)] for one family."""
    if family in APRILTAG3:
        from pupil_apriltags import Detector
        at = Detector(families=APRILTAG3[family])
        # pupil_apriltags corners go BL BR TR TL (counter-clockwise) -> reverse to TL TR BR BL
        return lambda gray: [(int(d.tag_id), d.corners[::-1]) for d in at.detect(gray)]
    name = f'DICT_APRILTAG_{family}'
    if not hasattr(cv2.aruco, name):
        raise ValueError(f'unknown tag family {family!r}')
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    if hasattr(cv2.aruco, 'ArucoDetector'):                       # OpenCV >= 4.7
        aruco = cv2.aruco.ArucoDetector(d, prm).detectMarkers
    else:                                                         # older OpenCV
        aruco = lambda img: cv2.aruco.detectMarkers(img, d, parameters=prm)   # noqa: E731

    def detect(gray):
        corners, ids, _ = aruco(gray)
        return [] if ids is None else [(int(i), c.reshape(4, 2)) for c, i in zip(corners, ids.flatten())]
    return detect


class LandmarkDetector(Node):
    def __init__(self):
        super().__init__('landmark_detector')
        p = self.declare_parameter
        self.tag_size = p('tag_size', 0.165).value                # m (default family)
        self.family = norm_family(p('tag_family', '36h11').value)
        self.border = p('border_px', 5).value                    # drop tags this close to the image edge
        self.sr_per_m = p('sigma_r_per_m', 0.02).value           # range noise grows with distance
        self.sb = p('sigma_b', math.radians(1.0)).value
        lm_file = p('landmarks_file', '').value

        self.tags = {}                                           # (family, id) -> (name, size)
        if lm_file:
            cfg = yaml.safe_load(open(lm_file)) or {}
            self.tag_size = float(cfg.get('tag_size', self.tag_size))
            self.family = norm_family(cfg.get('tag_family', self.family))
            for name, v in (cfg.get('landmarks') or {}).items():
                v = v or {}
                tid = v.get('id')
                if tid is None:
                    m = re.fullmatch(r'\D*(\d+)', str(name))
                    if not m:
                        self.get_logger().warn(f'{name}: no number in the name and no id: -> ignored')
                        continue
                    tid = m.group(1)
                fam = norm_family(v.get('family', self.family))
                self.tags[(fam, int(tid))] = (str(name), float(v.get('size', self.tag_size)))

        prm = (cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, 'DetectorParameters')
               else cv2.aruco.DetectorParameters_create())
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners -> better range
        fams = sorted({self.family} | {f for f, _ in self.tags})
        self.detectors = [(f, make_detector(f, prm)) for f in fams]
        self.get_logger().info(
            f'tag detector: families {fams}, default {self.family} {self.tag_size} m; map tags: ' +
            ', '.join(f'{n} ({f} id {i}, {s} m)' for (f, i), (n, s) in self.tags.items()))

        self.K = None
        self.maps = None                                         # undistortion maps, built once
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info, 10)
        # depth 1: if detection is slower than the camera, we always process the newest frame
        self.create_subscription(Image, 'camera/image_raw', self.on_image, 1)
        self.pub = self.create_publisher(String, 'landmark_obs', 10)

    # ------------------------------------------------------------------ camera
    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            D = np.array(msg.d, dtype=np.float64)
            # our lens distortion is strong (k1 = -0.32): undistort the whole image, keeping K
            self.maps = cv2.initUndistortRectifyMap(self.K, D, None, self.K,
                                                    (msg.width, msg.height), cv2.CV_16SC2)
            self.get_logger().info(f'camera K =\n{self.K}\nD = {D}')

    @staticmethod
    def to_gray(msg):
        if msg.encoding in ('mono8', '8UC1'):
            return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        img = img[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        code = cv2.COLOR_RGB2GRAY if msg.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(img, code)

    # --------------------------------------------------------------- detection
    def detect(self, gray):
        """[(name, size, 4x2 corners TL TR BR BL)] in the undistorted image. Tags of the default
        family that are not in the map are called tag<ID> (the localizer ignores them)."""
        out = []
        for fam, det in self.detectors:
            for i, c in det(gray):
                if (fam, i) in self.tags:
                    name, size = self.tags[(fam, i)]
                elif fam == self.family:
                    name, size = f'tag{i}', self.tag_size
                else:
                    continue
                out.append((name, size, np.asarray(c, dtype=np.float64).reshape(4, 2)))
        return out

    def on_image(self, msg):
        if self.K is None:
            return
        gray = cv2.remap(self.to_gray(msg), *self.maps, cv2.INTER_LINEAR)
        H, W = gray.shape
        b = self.border
        obs = []
        for name, size, c in self.detect(gray):
            if c[:, 0].min() < b or c[:, 1].min() < b or c[:, 0].max() > W - b or c[:, 1].max() > H - b:
                continue                                         # cut off -> pose would be wrong
            h = size / 2                                         # tag corners in the tag frame (IPPE_SQUARE order)
            obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
            ok, _, tvec = cv2.solvePnP(obj, c, self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            X, _, Z = tvec.flatten()                             # camera frame: x right, y down, z forward
            r = math.hypot(X, Z)
            bearing = math.atan2(-X, Z)                          # + = left (matches the robot's CCW-positive frame)
            obs.append({'id': name, 'r': round(r, 4), 'b': round(bearing, 5),
                        'sr': round(self.sr_per_m * r, 4), 'sb': round(self.sb, 5)})

        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        out = String()
        out.data = json.dumps({'stamp': stamp, 'obs': obs})
        self.pub.publish(out)
        if obs:
            self.get_logger().info(
                ' | '.join(f"{o['id']}: r={o['r']:.2f} b={math.degrees(o['b']):+.1f}deg" for o in obs),
                throttle_duration_sec=1.0)


def main():
    rclpy.init()
    node = LandmarkDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()