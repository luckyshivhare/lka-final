#!/usr/bin/env python3
"""lane_filter.py - smooths OUR CTE / HE with the car motion (Kalman filter), step P9.

Why: on curves the dashed line makes CTE / HE jump every dash (saw-tooth, +/-2 deg).
The car cannot move like that, so a filter that knows how the car moves removes it.

Model (same signs as our perception: CTE > 0 car right of centre, HE > 0 lane turns left):
    state  x = [CTE, HE, kappa]          kappa = lane curvature (1/m, > 0 left bend)
    CTE'   = v * sin(HE)                 (pointing left of the lane -> drifting right)
    HE'    = v * kappa - yaw_rate        (lane turns by v*kappa, the car by its yaw rate)
    kappa' = 0 (+ noise)
    measured: CTE, HE from /perception/lane_detection; v and yaw rate from CarMaker
    (read-only, pycarmaker; on the real car they will come from the vehicle).
Checked offline against CarMaker ground truth on 2 runs (15 Dec 12:19 and 12:48):
    curve R 68 m : HE rms 1.20 -> 0.37 deg, HE max 3.7 -> 0.9 deg, HE bias -0.15 deg
    straight     : HE rms 0.41 -> 0.25 deg, HE max 3.4 -> 1.0 deg
    CTE          : rms 0.13 -> 0.12 m (straight), 0.24 -> 0.14 m (curve)
If no lane is measured for more than HOLD_S, lane_detected = false (no guessing).

Publishes /perception/lane_filtered (a_msgs/LaneDetection), same fields as the raw topic.
Run:  source ~/a_ws/install/setup.bash && python3 ~/a_ws/tools/lane_filter.py
"""
import math
import threading
import time

import numpy as np

# tuned and checked on the truth runs (do not change without a new truth check)
Q_CTE, Q_HE, Q_K = 0.02, 0.01, 0.005        # process noise (per sqrt(s))
R_CTE, R_HE = 0.06, math.radians(1.2)       # measurement noise
GATE = 25.0                                 # reject a measurement this far off (chi-square)
HOLD_S = 0.3                                # max time without a lane measurement


class LaneKF:
    def __init__(self):
        self.x = None
        self.P = np.diag([1.0, 0.1, 0.01])
        self.t = None
        self.t_meas = None
        self.H = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        self.R = np.diag([R_CTE ** 2, R_HE ** 2])

    def step(self, t, v, r, z):
        """t time (s), v speed (m/s), r yaw rate (rad/s), z = (cte, he) or None.
        Returns (valid, cte, he, kappa)."""
        if self.x is None:
            if z is None:
                return False, 0.0, 0.0, 0.0
            self.x = np.array([z[0], z[1], 0.0])
            self.t = self.t_meas = t
            return True, z[0], z[1], 0.0
        dt = max(0.0, t - self.t)
        self.t = t
        c, h, k = self.x
        self.x = np.array([c + v * math.sin(h) * dt, h + (v * k - r) * dt, k])
        F = np.array([[1, v * math.cos(h) * dt, 0], [0, 1, v * dt], [0, 0, 1]])
        self.P = F @ self.P @ F.T + np.diag([Q_CTE ** 2 * dt, Q_HE ** 2 * dt, Q_K ** 2 * dt])
        if z is not None:
            y = np.array(z) - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            if y @ np.linalg.solve(S, y) < GATE:
                K = self.P @ self.H.T @ np.linalg.inv(S)
                self.x = self.x + K @ y
                self.P = (np.eye(3) - K @ self.H) @ self.P
                self.t_meas = t
        valid = (t - self.t_meas) <= HOLD_S
        if not valid and (t - self.t_meas) > 2.0:      # lost for long: start again next time
            self.x = None
            self.P = np.diag([1.0, 0.1, 0.01])
        return valid, float(self.x[0]) if self.x is not None else 0.0, \
            float(self.x[1]) if self.x is not None else 0.0, \
            float(self.x[2]) if self.x is not None else 0.0


def main():
    import rclpy
    from pycarmaker import CarMaker, Quantity
    from rclpy.node import Node

    from a_msgs.msg import LaneDetection

    class LaneFilter(Node):
        def __init__(self):
            super().__init__('lane_filter', start_parameter_services=False)
            self.kf = LaneKF()
            self.cm = CarMaker('172.20.48.1', 16660)
            self.cm.connect()
            self.qv, self.qr = Quantity('Car.v', Quantity.FLOAT), Quantity('Car.YawRate', Quantity.FLOAT)
            self.cm.subscribe(self.qv)
            self.cm.subscribe(self.qr)
            self.v, self.r = 0.0, 0.0
            self.run = True
            threading.Thread(target=self.poll, daemon=True).start()
            self.pub = self.create_publisher(LaneDetection, '/perception/lane_filtered', 10)
            self.create_subscription(LaneDetection, '/perception/lane_detection', self.on_lane, 50)
            self.n = 0
            self.create_timer(2.0, self.report)
            self.last = None
            self.get_logger().info('lane_filter: /perception/lane_detection -> /perception/lane_filtered')

        def poll(self):
            while self.run:
                try:
                    self.cm.read()
                    if self.qv.data is not None and self.qr.data is not None:
                        self.v, self.r = self.qv.data, self.qr.data
                except Exception as e:
                    self.get_logger().warn(f'CarMaker read failed: {e}')
                time.sleep(0.02)

        def on_lane(self, m):
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            z = (m.lateral_offset_m, m.heading_error_rad) if m.lane_detected else None
            valid, c, h, k = self.kf.step(t, self.v, self.r, z)
            o = LaneDetection()
            o.header = m.header
            o.lane_detected = bool(valid)
            o.lateral_offset_m = c if valid else 0.0
            o.heading_error_rad = h if valid else 0.0
            o.confidence = m.confidence if (valid and m.lane_detected) else (0.5 if valid else 0.0)
            self.pub.publish(o)
            self.n += 1
            self.last = (valid, c, h, k, m.lane_detected, m.lateral_offset_m, m.heading_error_rad)

        def report(self):
            if not self.last:
                self.get_logger().info('waiting for /perception/lane_detection ...')
                return
            valid, c, h, k, raw_ok, rc, rh = self.last
            self.get_logger().info(
                f'{self.n / 2.0:.1f} Hz | v {self.v:.1f} m/s r {self.r:+.3f} | RAW ' +
                (f'CTE {rc:+.3f} HE {math.degrees(rh):+.2f}' if raw_ok else 'NO LANE') + ' | FILTERED ' +
                (f'CTE {c:+.3f} HE {math.degrees(h):+.2f} curv {k:+.4f}' if valid else 'NO LANE'))
            self.n = 0

    rclpy.init()
    node = LaneFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.run = False
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
