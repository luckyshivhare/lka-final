#!/usr/bin/env python3
"""video_source.py - a video file OR a USB webcam as the camera (replaces the CarMaker bridge).

Publishes /camera/camera_frame_raw (sensor_msgs/Image, rgb8, 640 x 640), exactly like
carmaker_bridge_node, so lane_detection_node, lka_viewer and lane_filter run unchanged.

The video is NOT stretched: it is scaled to 640 wide and put in the middle of a black
640 x 640 picture (letterbox), so lane shapes keep their real proportions.

Note: this only checks the MODEL MASK and the LANE LINES (steps 1-3) on real pictures.
CTE / HE in metres are NOT meaningful here: the camera height, pitch and focal length of
this video are unknown (needs camera calibration + mount on the car).

Run (from ros2_ws):  source install/setup.bash
      python3 tools/video_source.py <video file | camera number> [fps] [loop]
      video file : e.g. test_out/real_test1.mp4
      camera     : 0 = /dev/video0 (USB webcam, e.g. Logitech C922; needs native Linux, not WSL)
      fps        : frames per second to publish (default 15, like the CarMaker camera)
      loop       : video only, 1 = start again at the end (default 1)
"""
import array
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

SIZE = 640


def letterbox(bgr):
    h, w = bgr.shape[:2]
    s = SIZE / max(h, w)
    small = cv2.resize(bgr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((SIZE, SIZE, 3), np.uint8)
    y0 = (SIZE - small.shape[0]) // 2
    x0 = (SIZE - small.shape[1]) // 2
    out[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return out


class VideoSource(Node):

    def __init__(self, path, fps, loop):
        super().__init__('video_source', start_parameter_services=False)
        self.live = path.isdigit()
        if self.live:                                          # USB webcam
            self.cap = cv2.VideoCapture(int(path), cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)              # always the newest picture
        else:
            self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f'cannot open video / camera: {path}')
        self.path, self.loop = path, loop and not self.live
        self.vfps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.step = 1 if self.live else max(1, int(round(self.vfps / fps)))   # file: skip to keep real time
        self.n = 0 if self.live else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pub = self.create_publisher(Image, '/camera/camera_frame_raw', qos_profile_sensor_data)
        self.sent, self.idx = 0, 0
        self.create_timer(1.0 / fps, self.tick)
        self.create_timer(2.0, self.report)
        self.get_logger().info(f'{path}: {self.n} frames at {self.vfps:.0f} fps -> publishing {fps:.0f} fps '
                               f'(every {self.step}. frame), 640x640 letterbox, loop={loop}')

    def tick(self):
        frame = None
        for _ in range(self.step):
            ok, f = self.cap.read()
            self.idx += 1
            if not ok and self.live:
                self.get_logger().warn('no picture from the camera')
                return
            if not ok:
                if not self.loop:
                    self.get_logger().info('end of video')
                    raise SystemExit
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.idx = 0
                ok, f = self.cap.read()
            frame = f
        rgb = cv2.cvtColor(letterbox(frame), cv2.COLOR_BGR2RGB)
        m = Image()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'camera'
        m.height, m.width = SIZE, SIZE
        m.encoding = 'rgb8'
        m.step = SIZE * 3
        m.data = array.array('B', rgb.tobytes())
        self.pub.publish(m)
        self.sent += 1

    def report(self):
        where = f'camera {self.path}' if self.live else f'video frame {self.idx}/{self.n}'
        self.get_logger().info(f'{self.sent / 2.0:.1f} FPS published, {where}')
        self.sent = 0


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: video_source.py <video file | camera number> [fps] [loop]')
    fps = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
    loop = (sys.argv[3] != '0') if len(sys.argv) > 3 else True
    rclpy.init()
    node = VideoSource(sys.argv[1], fps, loop)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
