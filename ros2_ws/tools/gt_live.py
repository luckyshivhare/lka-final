#!/usr/bin/env python3
"""gt_live.py - LIVE ground truth next to our output (view + topic, read-only to CarMaker).

What it does, every camera frame:
  * reads the car pose from CarMaker (pycarmaker, port 16660, read-only): Car.Fr1.tx/ty, Car.Yaw
  * computes the TRUE CTE and HE at the camera point (gt_truth.py: exact road geometry; only
    on the long straight and on the sharp curve R 68 m - elsewhere: "no truth here")
  * takes OUR values from /perception/lane_detection
  * shows both + the error in a window, prints them every second, and keeps running stats
  * publishes the truth on /groundtruth/lane_detection (a_msgs/LaneDetection,
    lane_detected = truth available) so it can be plotted / echoed like our output
  * saves everything to ~/a_ws/test_out/logs/gt_live_<time>.csv

Run (bridge + lane_detection_node running, CarMaker simulating):
    source ~/a_ws/install/setup.bash && python3 ~/a_ws/tools/gt_live.py
Close: Ctrl+C in the terminal (prints the final statistics).
"""
import collections
import csv
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from pycarmaker import CarMaker, Quantity
from rclpy.node import Node

from a_msgs.msg import LaneDetection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_truth import truth  # noqa: E402

CM_IP, CM_PORT, CM_HZ = '172.20.48.1', 16660, 50.0
WIN = 'Ground truth vs OUR output (live)'
TOPIC = sys.argv[1] if len(sys.argv) > 1 else '/perception/lane_detection'   # or /perception/lane_filtered


class Stats:
    def __init__(self):
        self.e = {'STRAIGHT': ([], []), 'ARC': ([], [])}

    def add(self, seg, ec, eh):
        self.e[seg][0].append(ec)
        self.e[seg][1].append(eh)

    def rows(self):
        out = []
        for seg, (c, h) in self.e.items():
            if not c:
                out.append(f'{seg:8s}  no frames yet')
                continue
            c, h = np.array(c), np.array(h)
            out.append(f'{seg:8s} n {len(c):4d} | CTE bias {c.mean():+.3f} rms {np.sqrt((c**2).mean()):.3f}'
                       f' max {abs(c).max():.3f} m | HE bias {h.mean():+.2f} rms {np.sqrt((h**2).mean()):.2f}'
                       f' max {abs(h).max():.2f} deg')
        return out


class GtLive(Node):

    def __init__(self):
        super().__init__('gt_live', start_parameter_services=False)
        self.cm = CarMaker(CM_IP, CM_PORT)
        self.cm.connect()
        self.qs = [Quantity(n, Quantity.FLOAT) for n in ('Car.Fr1.tx', 'Car.Fr1.ty', 'Car.Yaw')]
        for q in self.qs:
            self.cm.subscribe(q)
        self.hist = collections.deque(maxlen=200)       # (wall_t, seg, cte, he) ~4 s
        self.lock = threading.Lock()
        self.run = True
        threading.Thread(target=self.poll, daemon=True).start()

        self.pub = self.create_publisher(LaneDetection, '/groundtruth/lane_detection', 10)
        self.create_subscription(LaneDetection, TOPIC, self.on_lane, 50)
        self.create_timer(1.0, self.print_line)

        out = Path.home() / 'a_ws/test_out/logs'
        out.mkdir(parents=True, exist_ok=True)
        self.csv_path = out / f'gt_live_{time.strftime("%Y%m%d_%H%M%S")}.csv'
        self.f = open(self.csv_path, 'w', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(['stamp', 'segment', 'truth_cte_m', 'our_cte_m', 'cte_err_m',
                         'truth_he_deg', 'our_he_deg', 'he_err_deg', 'our_lane_detected'])
        self.stats = Stats()
        self.last = None
        self.plot = collections.deque(maxlen=340)        # ~20 s of frames
        self.get_logger().info(f'gt_live: comparing {TOPIC} with truth, saving to {self.csv_path}')

    def poll(self):
        while self.run:
            t0 = time.time()
            try:
                self.cm.read()
                x, y, yaw = (q.data for q in self.qs)
                if None not in (x, y, yaw):
                    seg, cte, he = truth(x, y, yaw)
                    with self.lock:
                        self.hist.append((t0, seg, cte, he))
            except Exception as e:
                self.get_logger().warn(f'CarMaker read failed: {e}')
            time.sleep(max(0.0, 1.0 / CM_HZ - (time.time() - t0)))

    def truth_at(self, t):
        with self.lock:
            if not self.hist:
                return None
            best = min(self.hist, key=lambda h: abs(h[0] - t))
        return best if abs(best[0] - t) < 0.1 else None

    def on_lane(self, m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        tr = self.truth_at(st)
        seg, tc, th = (tr[1], tr[2], tr[3]) if tr else (None, float('nan'), float('nan'))
        g = LaneDetection()
        g.header = m.header
        g.lane_detected = seg is not None
        g.lateral_offset_m = float(tc) if seg else 0.0
        g.heading_error_rad = float(th) if seg else 0.0
        g.confidence = 1.0 if seg else 0.0
        self.pub.publish(g)

        oc, oh = m.lateral_offset_m, math.degrees(m.heading_error_rad)
        ec = eh = float('nan')
        if seg and m.lane_detected:
            ec, eh = oc - tc, oh - math.degrees(th)
            self.stats.add(seg, ec, eh)
        if seg:
            self.w.writerow([f'{st:.4f}', seg, f'{tc:+.3f}', f'{oc:+.3f}', f'{ec:+.3f}',
                             f'{math.degrees(th):+.2f}', f'{oh:+.2f}', f'{eh:+.2f}', int(m.lane_detected)])
        self.last = (seg, tc, th, m.lane_detected, oc, oh, ec, eh)
        self.plot.append((seg is not None, tc, math.degrees(th) if seg else float('nan'),
                          m.lane_detected, oc, oh))
        self.draw()

    def draw(self):
        W, H = 1000, 720
        img = np.full((H, W, 3), 25, np.uint8)
        seg, tc, th, ok, oc, oh, ec, eh = self.last
        WHITE, PINK, GREY = (255, 255, 255), (255, 110, 255), (150, 150, 150)
        GREEN, RED, YEL = (60, 220, 60), (60, 60, 255), (0, 220, 255)
        F = cv2.FONT_HERSHEY_SIMPLEX

        def put(t, x, y, s=0.6, c=WHITE, w=1):
            cv2.putText(img, t, (x, y), F, s, c, w, cv2.LINE_AA)

        def side(v, pos, neg):
            return pos if v > 0 else neg

        # ---- title line
        put('Where is the car in its lane?   GROUND TRUTH vs OUR OUTPUT', 15, 30, 0.75, WHITE, 2)
        put(f'road part: {seg}' if seg else 'road part: no truth here (truth only on the long straight and the sharp curve)',
            15, 58, 0.6, YEL if seg else GREY, 1 if not seg else 2)

        # ---- three boxes: TRUTH | OURS | ERROR
        boxes = [(15, 'GROUND TRUTH', '(CarMaker)', WHITE), (345, 'OUR OUTPUT', '(filtered)' if 'filtered' in TOPIC else '(raw)', PINK),
                 (675, 'ERROR', '(ours - truth)', GREEN)]
        for x, t1, t2, col in boxes:
            cv2.rectangle(img, (x, 72), (x + 310, 262), col, 2)
            put(t1, x + 12, 100, 0.75, col, 2)
            put(t2, x + 12 + int(len(t1) * 15.5), 100, 0.5, GREY)
            put('CTE', x + 12, 150, 0.6, GREY)
            put('HE', x + 12, 215, 0.6, GREY)
        # truth
        if seg:
            put(f'{tc:+.3f} m', 80, 150, 0.95, WHITE, 2)
            put(f'car {abs(tc):.2f} m {side(tc, "RIGHT", "LEFT")} of centre', 80, 172, 0.45, GREY)
            put(f'{math.degrees(th):+.2f} deg', 80, 215, 0.95, WHITE, 2)
            put(f'lane turns {abs(math.degrees(th)):.1f} deg {side(th, "LEFT", "RIGHT")}', 80, 237, 0.45, GREY)
        else:
            put('not available here', 80, 180, 0.6, GREY)
        # ours
        if ok:
            put(f'{oc:+.3f} m', 410, 150, 0.95, PINK, 2)
            put(f'car {abs(oc):.2f} m {side(oc, "RIGHT", "LEFT")} of centre', 410, 172, 0.45, GREY)
            put(f'{oh:+.2f} deg', 410, 215, 0.95, PINK, 2)
            put(f'lane turns {abs(oh):.1f} deg {side(oh, "LEFT", "RIGHT")}', 410, 237, 0.45, GREY)
        else:
            put('NO LANE', 410, 180, 0.9, RED, 2)
        # error
        if seg and ok:
            cc = GREEN if abs(ec) < 0.15 else RED
            hc = GREEN if abs(eh) < 2.0 else RED
            put(f'{ec:+.3f} m', 740, 150, 0.95, cc, 2)
            put('OK (< 0.15 m)' if cc == GREEN else 'TOO BIG (> 0.15 m)', 740, 172, 0.45, cc)
            put(f'{eh:+.2f} deg', 740, 215, 0.95, hc, 2)
            put('OK (< 2 deg)' if hc == GREEN else 'TOO BIG (> 2 deg)', 740, 237, 0.45, hc)
        else:
            put('-', 740, 180, 0.9, GREY, 2)

        # ---- statistics since start
        put('Error statistics since start (ours - truth):', 15, 292, 0.55, WHITE, 1)
        for i, r in enumerate(self.stats.rows()):
            put(r, 15, 316 + i * 22, 0.5, (210, 210, 210))
        put('CTE > 0 = car RIGHT of lane centre    HE > 0 = lane turns LEFT    targets: |CTE err| < 0.15 m, |HE err| < 2 deg',
            15, 360, 0.45, GREY)

        # ---- two graphs, last ~20 s: white line = truth, pink dots = ours
        n = len(self.plot)
        for k, (y0, idx_t, idx_o, rng, unit, name) in enumerate(((392, 1, 4, 1.0, 'm', 'CTE'),
                                                                 (555, 2, 5, 10.0, 'deg', 'HE'))):
            x0, x1, h = 70, W - 15, 150
            mid = y0 + h // 2
            cv2.rectangle(img, (x0, y0), (x1, y0 + h), (90, 90, 90), 1)
            for frac, lab in ((0.0, f'+{rng:g}'), (0.5, '0'), (1.0, f'-{rng:g}')):
                yy = int(y0 + frac * h)
                cv2.line(img, (x0, yy), (x1, yy), (55, 55, 55), 1)
                put(lab, 22, yy + 5, 0.45, GREY)
            put(f'{name} ({unit})', 15, y0 - 6, 0.5, WHITE)
            put('---- TRUTH', x1 - 260, y0 - 6, 0.5, WHITE, 2)
            put('.... OURS', x1 - 120, y0 - 6, 0.5, PINK, 2)
            prev = None
            for i, p in enumerate(self.plot):
                x = int(x0 + (x1 - x0) * (i + 340 - n) / 340)
                if p[0] and np.isfinite(p[idx_t]):
                    y = int(mid - np.clip(p[idx_t] / rng, -1, 1) * h / 2)
                    if prev is not None:
                        cv2.line(img, prev, (x, y), WHITE, 2, cv2.LINE_AA)
                    prev = (x, y)
                else:
                    prev = None
                if p[3]:
                    y = int(mid - np.clip(p[idx_o] / rng, -1, 1) * h / 2)
                    cv2.circle(img, (x, y), 2, PINK, -1, cv2.LINE_AA)
        put('time ->  (last ~20 s)', W - 200, H - 10, 0.45, GREY)
        cv2.imshow(WIN, img)
        cv2.waitKey(1)

    def print_line(self):
        if not self.last:
            self.get_logger().info('waiting for /perception/lane_detection ...')
            return
        seg, tc, th, ok, oc, oh, ec, eh = self.last
        if seg and ok:
            self.get_logger().info(f'{seg:8s} TRUTH CTE {tc:+.3f} HE {math.degrees(th):+.2f} | OURS CTE {oc:+.3f}'
                                   f' HE {oh:+.2f} | ERR {ec:+.3f} m {eh:+.2f} deg')
        else:
            self.get_logger().info(f'{seg or "no truth here":13s} OURS ' +
                                   (f'CTE {oc:+.3f} HE {oh:+.2f}' if ok else 'NO LANE'))
        self.f.flush()

    def close(self):
        self.run = False
        self.f.close()
        print('\nFINAL statistics (ours - truth):')
        for r in self.stats.rows():
            print('  ' + r)
        print(f'saved: {self.csv_path}')


def main():
    rclpy.init()
    node = GtLive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
