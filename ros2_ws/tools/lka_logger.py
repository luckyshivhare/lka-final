#!/usr/bin/env python3
"""lka_logger.py - records OUR perception output and CarMaker vehicle data (read-only) for checking.

Writes two CSV files in ~/a_ws/test_out/logs/<date_time>/ :
  lane.csv : one row per /perception/lane_detection message
             wall_t, stamp, lane_detected, cte_m, he_rad, confidence
  cm.csv   : CarMaker values polled ~50 Hz (read-only, nothing is written to CarMaker)
             wall_t, then one column per quantity
Both use the same PC clock (wall_t), so they can be matched afterwards.

Default CarMaker quantities (all checked with cm_probe.py on 14 Dec):
  Time, Car.Fr1.tx, Car.Fr1.ty, Car.Yaw, Car.v, Car.YawRate, Car.Pitch, Car.Roll
Extra ones can be added:  python3 lka_logger.py NAME1 NAME2 ...
Also saves every lane mask (/perception/lane_mask) as masks/<camera stamp>.png, so the
perception can be re-run offline on exactly these frames and compared with the truth.

Run (bridge + lane_detection_node running, CarMaker simulating):
    source ~/a_ws/install/setup.bash && python3 ~/a_ws/tools/lka_logger.py
Stop: Ctrl+C (prints how many rows were written).
"""
import csv
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from pycarmaker import CarMaker, Quantity
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from a_msgs.msg import LaneDetection

CM_IP, CM_PORT, CM_HZ = '172.20.48.1', 16660, 50.0
DEFAULT_Q = ['Time', 'Car.Fr1.tx', 'Car.Fr1.ty', 'Car.Yaw', 'Car.v', 'Car.YawRate',
             'Car.Pitch', 'Car.Roll']


class LkaLogger(Node):

    def __init__(self, qnames):
        super().__init__('lka_logger', start_parameter_services=False)
        self.dir = Path.home() / 'a_ws/test_out/logs' / time.strftime('%Y%m%d_%H%M%S')
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lane_f = open(self.dir / 'lane.csv', 'w', newline='')
        self.lane_w = csv.writer(self.lane_f)
        self.lane_w.writerow(['wall_t', 'stamp', 'lane_detected', 'cte_m', 'he_rad', 'confidence'])
        self.n_lane = 0

        # CarMaker (read-only)
        self.cm = CarMaker(CM_IP, CM_PORT)
        self.cm.connect()
        self.qs = [Quantity(n, Quantity.FLOAT) for n in qnames]
        for q in self.qs:
            self.cm.subscribe(q)
        self.cm_f = open(self.dir / 'cm.csv', 'w', newline='')
        self.cm_w = csv.writer(self.cm_f)
        self.cm_w.writerow(['wall_t'] + qnames)
        self.n_cm, self.n_cm_bad = 0, 0
        self.run = True
        self.th = threading.Thread(target=self.poll_cm, daemon=True)
        self.th.start()

        self.create_subscription(LaneDetection, '/perception/lane_detection', self.on_lane, 50)
        (self.dir / 'masks').mkdir(exist_ok=True)
        self.n_mask = 0
        self.create_subscription(Image, '/perception/lane_mask', self.on_mask, qos_profile_sensor_data)
        self.create_timer(2.0, self.report)
        self.get_logger().info(f'Logging to {self.dir}')

    def poll_cm(self):
        period = 1.0 / CM_HZ
        while self.run:
            t0 = time.time()
            for q in self.qs:
                q.data = None
            try:
                self.cm.read()
            except Exception as e:                      # keep logging, count the failure
                self.get_logger().warn(f'CarMaker read failed: {e}')
            vals = [q.data for q in self.qs]
            if any(v is None for v in vals):
                self.n_cm_bad += 1
            else:
                self.cm_w.writerow([f'{t0:.4f}'] + [repr(v) for v in vals])
                self.n_cm += 1
            time.sleep(max(0.0, period - (time.time() - t0)))

    def on_lane(self, m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.lane_w.writerow([f'{time.time():.4f}', f'{st:.4f}', int(m.lane_detected),
                              f'{m.lateral_offset_m:.4f}', f'{m.heading_error_rad:.5f}',
                              f'{m.confidence:.2f}'])
        self.n_lane += 1

    def on_mask(self, m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width]
        cv2.imwrite(str(self.dir / 'masks' / f'{st:.4f}.png'), a)
        self.n_mask += 1

    def report(self):
        self.lane_f.flush()
        self.cm_f.flush()
        self.get_logger().info(f'lane rows {self.n_lane}   masks {self.n_mask}   carmaker rows {self.n_cm}'
                               f'   carmaker bad reads {self.n_cm_bad}')

    def close(self):
        self.run = False
        self.th.join(timeout=1.0)
        self.lane_f.close()
        self.cm_f.close()


def main():
    rclpy.init()
    node = LkaLogger(DEFAULT_Q + sys.argv[1:])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        print(f'Saved: {node.dir}  (lane rows {node.n_lane}, carmaker rows {node.n_cm})')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
