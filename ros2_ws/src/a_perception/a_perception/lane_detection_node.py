"""lane_detection_node - LKA perception, steps 1-5 (checked on 90 real CarMaker frames, 12 Dec).

  1. LKA-OD model (unchanged)           -> lane mask (0 / 1 solid / 2 dashed)
  2. lane_lines.py                      -> lane line centre-lines in pixels (follow sharp curves)
  3-5. lane_geometry.py                 -> road metres (camera model), own lane (nearest line
                                           left + right), lane centre, CTE and heading error

Subscribes : /camera/camera_frame_raw   sensor_msgs/Image (rgb8, from carmaker_bridge_node)
Publishes  : /perception/lane_detection a_msgs/LaneDetection
                 lateral_offset_m  = CTE at the camera: lane-centre Y (> 0: centre LEFT of car)
                 heading_error_rad = lane-centre direction vs car axis (> 0: lane points LEFT)
                 confidence 1.0 both own-lane lines, 0.5 one line; lane_detected false otherwise
             /perception/lane_mask      sensor_msgs/Image (mono8: 0 background, 1 solid, 2 dashed)
             /perception/lane_overlay   sensor_msgs/Image (bgr8: mask, lines, own lane, values)
Values are raw per frame (no smoothing yet), so what you see is what was measured.

Camera parameters (must match CarMaker CARS00): FoV 60 deg, 640x640, height cam_height_m,
pitch cam_pitch_deg (7.0 measured from the images: lane lines parallel from 6 to 20 m).

The LKA-OD model is NOT changed: it is loaded read-only from the LKA-OD repo (LaneDet).
The camera sends RGB; the model expects BGR (OpenCV order), so the image is converted.

Parameters (start-up only, topics-only rule):
  show_window   true  -> live window with the overlay (press nothing, close with Ctrl+C)
  save_every_s  0.0   -> if > 0, save frame + mask every N seconds to ~/a_ws/test_out/samples
  save_max      100   -> stop saving after this many samples
"""
import array
import os
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from a_msgs.msg import LaneDetection
from a_perception.lane_geometry import Camera, draw_state, lane_state
from a_perception.lane_lines import (DEFAULT_HOOD_X, DEFAULT_HOOD_Y, draw_lines,
                                     extract_lines)


class LaneDetectionNode(Node):

    def __init__(self):
        super().__init__('lane_detection_node', start_parameter_services=False)
        for k, v in {'repo_path': os.environ.get('LKA_OD_PATH', os.path.expanduser('~/LKA-OD')),
                     'weights': 'runs/multi/bdd_laptop/weights/best.pt',
                     'imgsz': 640, 'conf': 0.25,
                     'image_topic': '/camera/camera_frame_raw',
                     'show_window': True, 'save_every_s': 0.0, 'save_max': 100,
                     'hood_x': DEFAULT_HOOD_X, 'hood_y': DEFAULT_HOOD_Y,
                     'top_frac': 0.40,
                     'cam_fov_deg': 70.42, 'cam_pitch_deg': 7.5, 'cam_height_m': 1.30,
                     'lane_width_m': 3.5, 'x_near_m': 15.0, 'x_far_m': 30.0}.items():
            self.declare_parameter(k, v)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        repo = Path(g('repo_path'))
        weights = Path(g('weights'))
        if not weights.is_absolute():
            weights = repo / weights
        if not weights.exists():
            raise FileNotFoundError(f'Weights not found: {weights}')
        sys.path.insert(0, str(repo / 'tools'))
        sys.path.insert(0, str(repo))
        from run_lanedet import LaneDet  # noqa: E402

        self.get_logger().info(f'Loading LKA-OD model (unchanged): {weights}')
        self.net = LaneDet(str(weights), imgsz=int(g('imgsz')), conf=float(g('conf')))
        self.net(np.zeros((64, 64, 3), dtype=np.uint8))  # warm-up
        self.get_logger().info('Model ready.')

        self.hood_x = list(g('hood_x'))
        self.hood_y = list(g('hood_y'))
        self.top_frac = float(g('top_frac'))
        self.cam_params = (float(g('cam_fov_deg')), float(g('cam_pitch_deg')),
                           float(g('cam_height_m')))
        self.cam = None                                  # built on the first image (size)
        self.lane_width = float(g('lane_width_m')) or None
        self.x_near, self.x_far = float(g('x_near_m')), float(g('x_far_m'))
        self.last_width = None
        self.last_state = None
        self.show = bool(g('show_window'))
        self.save_every = float(g('save_every_s'))
        self.save_max = int(g('save_max'))
        self.saved = 0
        self.last_save = 0.0
        self.sample_dir = Path.home() / 'a_ws/test_out/samples' / time.strftime('%Y%m%d_%H%M%S')
        if self.save_every > 0:
            self.sample_dir.mkdir(parents=True, exist_ok=True)
            self.get_logger().info(f'Saving samples to {self.sample_dir}')

        self.pub_lane = self.create_publisher(LaneDetection, '/perception/lane_detection', 10)
        self.pub_mask = self.create_publisher(Image, '/perception/lane_mask', qos_profile_sensor_data)
        self.pub_overlay = self.create_publisher(Image, '/perception/lane_overlay',
                                                 qos_profile_sensor_data)
        self.create_subscription(Image, g('image_topic'), self.on_image, qos_profile_sensor_data)

        self.n, self.ms, self.lane_px = 0, 0.0, 0.0
        self.n_lines, self.n_own, self.n_valid = 0, 0, 0
        self.last_report = time.time()
        self.create_timer(2.0, self.report)

    @staticmethod
    def to_bgr(msg):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        img = buf.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else img.copy()

    @staticmethod
    def make_msg(header, img, encoding):
        m = Image()
        m.header = header
        m.height, m.width = img.shape[:2]
        m.encoding = encoding
        m.step = m.width * (3 if img.ndim == 3 else 1)
        m.data = array.array('B', np.ascontiguousarray(img).tobytes())
        return m

    def on_image(self, msg):
        t0 = time.time()
        frame = self.to_bgr(msg)
        _, mask = self.net(frame)
        mask = mask.astype(np.uint8)
        self.ms += (time.time() - t0) * 1000.0
        self.n += 1
        self.lane_px += 100.0 * float((mask > 0).mean())

        # step 2: lane line curves
        lines = extract_lines(mask, self.hood_x, self.hood_y, top_frac=self.top_frac)
        w = mask.shape[1]
        self.n_lines += len(lines)
        if any(ln['cls'] == 2 for ln in lines) and \
                any(ln['cls'] == 1 and ln['centre'][0] > w / 2 for ln in lines):
            self.n_own += 1          # dashed line + a solid line on the right: both found

        overlay = frame.copy()
        for value, colour in ((1, (255, 0, 0)), (2, (0, 165, 255))):   # solid blue, dashed orange
            sel = mask == value
            overlay[sel] = (0.4 * overlay[sel] + 0.6 * np.array(colour)).astype(np.uint8)
        overlay = draw_lines(overlay, lines, self.hood_x, self.hood_y, top_frac=self.top_frac)

        # steps 3-5: metres, own lane, CTE and heading error
        if self.cam is None:
            fov, pitch, cam_h = self.cam_params
            self.cam = Camera(mask.shape[1], mask.shape[0], fov, pitch, cam_h)
        st, left, right = lane_state(lines, self.cam, self.last_width, lane_width=self.lane_width,
                                     x_near=self.x_near, x_far=self.x_far)
        out = LaneDetection()
        out.header = msg.header                          # camera timestamp
        if st is not None:
            if st['conf'] >= 1.0:
                self.last_width = st['width_m']
            out.lane_detected = True
            out.lateral_offset_m = st['cte_m']
            out.heading_error_rad = st['heading_rad']
            out.confidence = st['conf']
            self.n_valid += 1
        else:
            out.lane_detected = False
            out.confidence = 0.0
        self.pub_lane.publish(out)
        self.last_state = st
        overlay = draw_state(overlay, self.cam, st, left, right)

        self.pub_mask.publish(self.make_msg(msg.header, mask, 'mono8'))
        self.pub_overlay.publish(self.make_msg(msg.header, overlay, 'bgr8'))

        now = time.time()
        if self.save_every > 0 and self.saved < self.save_max and now - self.last_save >= self.save_every:
            i = self.saved
            cv2.imwrite(str(self.sample_dir / f'{i:03d}_frame.png'), frame)
            cv2.imwrite(str(self.sample_dir / f'{i:03d}_mask.png'), mask)          # values 0/1/2
            cv2.imwrite(str(self.sample_dir / f'{i:03d}_overlay.jpg'), overlay)
            self.saved += 1
            self.last_save = now

        if self.show:
            cv2.imshow('LKA perception: own lane (cyan L, magenta R), centre (white), CTE/HE',
                       overlay)
            cv2.waitKey(1)

    def report(self):
        now = time.time()
        if self.n == 0:
            self.get_logger().info('Waiting for camera images...')
        else:
            self.get_logger().info(
                f'{self.n / (now - self.last_report):.1f} FPS  {self.ms / self.n:.0f} ms/frame  '
                f'lane pixels {self.lane_px / self.n:.2f} %  | lines/frame '
                f'{self.n_lines / self.n:.1f}  | lane valid {100 * self.n_valid / self.n:.0f} %'
                + (f"  CTE {self.last_state['cte_m']:+.2f} m  HE "
                   f"{math.degrees(self.last_state['heading_rad']):+.1f} deg  curv "
                   f"{self.last_state['curv_1pm']:+.4f} 1/m  width {self.last_state['width_m']:.2f} m"
                   if self.last_state else '  NO LANE')
                + (f'  | saved {self.saved}' if self.save_every > 0 else ''))
        self.n, self.ms, self.lane_px = 0, 0.0, 0.0
        self.n_lines, self.n_own, self.n_valid = 0, 0, 0
        self.last_report = now


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
