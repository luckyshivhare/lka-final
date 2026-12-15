#!/usr/bin/env python3
"""lka_viewer.py - every LKA perception step in its own panel (view only, changes nothing).

  0 CAMERA           image from CarMaker (after bridge gamma)
  1 LANE MASK        LKA-OD model output: blue = solid, orange = dashed
  2 LANE COORDINATES line centre-line points (pixels) of every line found: dots
                     (green solid, yellow dashed, red = not trusted)
  3 LEFT / RIGHT     own lane: nearest line LEFT of the car (yellow) and RIGHT (green)
  4 POLYFIT          on the image: measured points (white dots) + fitted curve
                     Y = c0 + c1 X + c2 X^2 (0-15 m, used for CTE/HE); mean gap in cm; OK < 5 cm
  5 CENTRE LINE      white centre; at 5/8/12/18 m the gap left->centre | centre->right in
                     metres (must be equal); OK if they differ < 0.10 m
  6 CTE + HE         top view, same scale both ways (true angles): car (red box) and its direction (red line), own lane
                     lines, centre (white); pink arrow = CTE; text says it in words
  7 VALUES           the numbers and the fit coefficients

It does NOT run the model again: it takes /perception/lane_mask from lane_detection_node and
the camera image with the same timestamp, and redoes steps 2-6 with the same code
(a_perception.lane_lines / lane_geometry) and the same settings as the node.

Run (lane_detection_node must be running):
    source ~/a_ws/install/setup.bash && python3 ~/a_ws/tools/lka_viewer.py
Close: Ctrl+C in the terminal.
"""
import math
import sys
from collections import OrderedDict

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from a_perception.lane_geometry import Camera, lane_state, poly, to_image
from a_perception.lane_lines import DEFAULT_HOOD_X, DEFAULT_HOOD_Y, extract_lines

# same values as lane_detection_node defaults
FOV, PITCH, CAM_H, LANE_W, TOP_FRAC = 70.42, 7.5, 1.30, 3.5, 0.40
# VIDEO/CAMERA OVERRIDE: python3 lka_viewer.py FOV PITCH HEIGHT [LANE_W]  (LANE_W 0 = no width check)
if len(sys.argv) >= 4:
    FOV, PITCH, CAM_H = (float(a) for a in sys.argv[1:4])
    LANE_W = float(sys.argv[4]) if len(sys.argv) > 4 else LANE_W
X_NEAR, X_FAR = 15.0, 30.0
P = 300                      # panel size (px)
YEL, GRN, RED, WHT, GRY = (0, 255, 255), (0, 255, 0), (0, 0, 255), (255, 255, 255), (130, 130, 130)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def to_np(msg):
    ch = 1 if msg.encoding == 'mono8' else 3
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch == 3 else a.reshape(msg.height, msg.width)
    if msg.encoding == 'rgb8':
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    return a.copy()


def label(img, txt):
    img = cv2.resize(img, (P, P)) if img.shape[:2] != (P, P) else img
    cv2.rectangle(img, (0, 0), (P, 20), (0, 0, 0), -1)
    cv2.putText(img, txt, (5, 15), FONT, 0.45, WHT, 1, cv2.LINE_AA)
    return img


def mask_colour(mask):
    v = np.zeros(mask.shape + (3,), np.uint8)
    v[mask == 1] = (255, 120, 0)
    v[mask == 2] = (0, 165, 255)
    return v


def line_colour(ln):
    if not ln['ok']:
        return RED
    return GRN if ln['cls'] == 1 else YEL


class TopView:
    """Metres -> panel pixels. X forward = up, Y left = left, car at bottom centre."""

    def __init__(self, x_max, y_half, x_min=0.0):
        self.x_min = x_min
        self.sx, self.sy = P / (2 * y_half), (P - 22) / (x_max - x_min)
        self.img = np.full((P, P, 3), 35, np.uint8)
        step = 5 if x_max > 15 else 2
        for x in range(0, int(x_max) + 1, step):
            y = int(P - (x - x_min) * self.sy)
            cv2.line(self.img, (0, y), (P, y), (65, 65, 65), 1)
            cv2.putText(self.img, f'{x}m', (2, y - 2), FONT, 0.33, (150, 150, 150), 1)
        ystep = 5 if y_half > 4 else 1
        for yy in range(-int(y_half), int(y_half) + 1):
            if yy % ystep == 0:
                x = int(P / 2 - yy * self.sx)
                cv2.line(self.img, (x, 20), (x, P), (65, 65, 65), 1)

    def px(self, X, Y):
        return np.column_stack([P / 2 - np.asarray(Y, float) * self.sx,
                                P - (np.asarray(X, float) - self.x_min) * self.sy]).astype(np.int32)

    def poly(self, X, Y, col, th):
        cv2.polylines(self.img, [self.px(X, Y)], False, col, th, cv2.LINE_AA)

    def dots(self, X, Y, col):
        for p in self.px(X, Y):
            cv2.circle(self.img, (int(p[0]), int(p[1])), 1, col, -1)


def render(cam, frame, mask):
    lines = extract_lines(mask, DEFAULT_HOOD_X, DEFAULT_HOOD_Y, top_frac=TOP_FRAC)
    st, L, R = lane_state(lines, cam, lane_width=(LANE_W or None), x_near=X_NEAR, x_far=X_FAR)
    own = [(s, c, n) for s, c, n in ((L, YEL, 'LEFT'), (R, GRN, 'RIGHT')) if s]

    # 1 lane mask
    p1 = mask_colour(mask)

    # 2 lane coordinates (pixel points of every line)
    p2 = frame // 3
    for ln in lines:
        for x, y in ln['curve'].astype(int):
            cv2.circle(p2, (int(x), int(y)), 3, line_colour(ln), -1)

    # 3 left / right
    p3 = frame // 3
    for ln in lines:
        cv2.polylines(p3, [ln['curve'].astype(np.int32)], False, GRY, 2, cv2.LINE_AA)
    for s, col, name in own:
        cv2.polylines(p3, [s[3]['curve'].astype(np.int32)], False, col, 7, cv2.LINE_AA)
        x = int(s[3]['curve'][0][0])
        kind = 'dashed' if s[3]['cls'] == 2 else 'solid'
        cv2.putText(p3, f'{name} ({kind})', (int(np.clip(x - 90, 5, 400)), 620), FONT, 1.0, col, 2,
                    cv2.LINE_AA)

    # 4 POLYFIT on the image: measured points (small dots) + fitted curve (line) + fit error
    p4 = frame // 2
    fit_txt, fit_ok = [], True
    for s, col, name in own:
        G = s[3]['ground']
        pts = s[3]['curve']
        near = (G[:, 0] > 0) & (G[:, 0] <= X_NEAR)
        X = np.linspace(max(0.5, s[1][1]), min(X_NEAR, s[1][2]), 40)
        cv2.polylines(p4, [to_image(cam, X, poly(s[1][0], X)).astype(np.int32)], False, col, 6,
                      cv2.LINE_AA)
        for x, y in pts[near].astype(int):
            cv2.circle(p4, (int(x), int(y)), 3, WHT, -1)
        # fit error: sideways gap (cm) between fitted curve and measured point, same distance
        err = 100.0 * float(np.mean(np.abs(poly(s[1][0], G[near, 0]) - G[near, 1]))) \
            if near.any() else 99.0
        fit_ok &= err < 5.0
        fit_txt.append(f'{name[0]} {err:.1f}cm')
    v4 = ('OK' if fit_ok else 'CHECK') if own else 'NO LINES'
    p4 = label(p4, f'4 POLYFIT  gap {"  ".join(fit_txt)}  {v4}')
    cv2.rectangle(p4, (0, P - 22), (P, P), (0, 0, 0), -1)
    cv2.putText(p4, 'white dots = measured, colour = fit 0-15 m', (5, P - 7), FONT, 0.42, WHT, 1,
                cv2.LINE_AA)

    # 5 CENTRE LINE: at a few distances, gap left->centre and centre->right (metres)
    p5 = frame.copy()
    v5 = 'NO LANE'
    if st and st.get('centre_pts') is not None:
        C = st['centre_pts']
        cv2.polylines(p5, [to_image(cam, C[:, 0], C[:, 1]).astype(np.int32)], False, WHT, 4,
                      cv2.LINE_AA)
        gl = L[3]['ground'][np.argsort(L[3]['ground'][:, 0])]
        gr = R[3]['ground'][np.argsort(R[3]['ground'][:, 0])]
        worst, rows5 = 0.0, []
        for xd in (5.0, 8.0, 12.0, 18.0):
            if not (C[0, 0] <= xd <= C[-1, 0]):
                continue
            yl = float(np.interp(xd, gl[:, 0], gl[:, 1]))
            yr = float(np.interp(xd, gr[:, 0], gr[:, 1]))
            yc = float(np.interp(xd, C[:, 0], C[:, 1]))
            a, c, b = to_image(cam, np.array([xd] * 3), np.array([yl, yc, yr])).astype(int)
            cv2.line(p5, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 0, 255), 3)
            cv2.circle(p5, tuple(int(v) for v in c), 7, WHT, -1)
            rows5.append(f'{xd:4.0f} m:  L {yl - yc:.2f} | R {yc - yr:.2f} m')
            worst = max(worst, abs((yl - yc) - (yc - yr)))
        v5 = f'diff {worst:.2f} m  ' + ('OK' if worst < 0.1 else 'CHECK')
    else:
        rows5 = []
    p5 = label(p5, f'5 CENTRE  {v5}')
    if rows5:
        cv2.rectangle(p5, (0, P - 18 * len(rows5) - 26), (P, P), (0, 0, 0), -1)
        cv2.putText(p5, 'gap to left | to right (equal = centred)', (5, P - 18 * len(rows5) - 10),
                    FONT, 0.42, (255, 0, 255), 1, cv2.LINE_AA)
        for i, t in enumerate(rows5):
            cv2.putText(p5, t, (5, P - 18 * (len(rows5) - i) + 12), FONT, 0.45, WHT, 1, cv2.LINE_AA)

    # 6 CTE + HE: top view near the car, car drawn as a box
    tv6 = TopView(9.6, 6.0, x_min=-1.5)            # same scale both ways: angles are true
    car = tv6.px([-1.5, -1.5, 0.0, 0.0], [0.9, -0.9, -0.9, 0.9])
    tv6.poly([0, 9.6], [0, 0], RED, 2)                                 # car direction
    if st:
        X = np.linspace(0.0, 9.6, 30)
        for s, col, _ in own:
            tv6.poly(X, poly(s[1][0], X), col, 2)
        tv6.poly(X, poly(st['centre'], X), WHT, 2)
        a, b = tv6.px([0.15, 0.15], [0, st['cte_m']])
        cv2.arrowedLine(tv6.img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 0, 255), 3,
                        tipLength=0.25)
        cte, he = st['cte_m'], math.degrees(st['heading_rad'])
        t1 = f"car {abs(cte):.2f} m {'RIGHT' if cte > 0 else 'LEFT'} of centre"
        t2 = f"lane turns {abs(he):.1f} deg {'LEFT' if he > 0 else 'RIGHT'}"
        cv2.rectangle(tv6.img, (0, 22), (P, 70), (0, 0, 0), -1)
        cv2.putText(tv6.img, t1, (6, 42), FONT, 0.5, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(tv6.img, t2, (6, 63), FONT, 0.5, WHT, 2, cv2.LINE_AA)
    else:
        cv2.putText(tv6.img, 'NO LANE', (90, 150), FONT, 0.9, RED, 2)
    cv2.fillPoly(tv6.img, [car], (0, 0, 200))
    p6 = label(tv6.img, '6 CTE (pink) + HE  red = car direction')

    # 7 values
    p7 = np.zeros((P, P, 3), np.uint8)
    rows = [f'lines found: {len(lines)}  (red: {sum(not ln["ok"] for ln in lines)})',
            f'left: {"yes" if L else "NO"}   right: {"yes" if R else "NO"}']
    if st:
        rows += [f"CTE       {st['cte_m']:+.3f} m",
                 f"HE        {math.degrees(st['heading_rad']):+.2f} deg",
                 f"curvature {st['curv_1pm']:+.4f} 1/m",
                 f"width     {st['width_m']:.2f} m (road 3.5) " +
                 ('OK' if abs(st['width_m'] - LANE_W) < 0.3 else 'CHECK'), '',
                 'CTE > 0: car right of centre', 'HE  > 0: lane turns left', '',
                 'Y = c0 + c1 X + c2 X^2  (0-15 m)']
        for s, _, n in own:
            c = s[1][0]
            rows.append(f'{n[0]}: {c[0]:+.2f} {c[1]:+.3f} {c[2]:+.4f}')
    else:
        rows += ['', 'NO LANE: both own-lane lines', 'needed (or width check failed)']
    for i, t in enumerate(rows):
        cv2.putText(p7, t, (8, 40 + i * 19), FONT, 0.45, WHT, 1, cv2.LINE_AA)

    panels = [label(frame, '0 CAMERA'), label(p1, '1 LANE MASK (model)'),
              label(p2, '2 LANE COORDINATES (px points)'), label(p3, '3 EXTRACT LEFT / RIGHT'),
              p4, p5, p6, label(p7, '7 VALUES')]
    return np.vstack([np.hstack(panels[:4]), np.hstack(panels[4:])])


class LkaViewer(Node):

    def __init__(self):
        super().__init__('lka_viewer', start_parameter_services=False)
        self.frames = OrderedDict()                             # stamp -> camera image msg
        self.cam = None
        self.create_subscription(Image, '/camera/camera_frame_raw', self.on_cam,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/perception/lane_mask', self.on_mask,
                                 qos_profile_sensor_data)
        self.get_logger().info('LKA viewer: waiting for /perception/lane_mask ...')

    @staticmethod
    def key(msg):
        return (msg.header.stamp.sec, msg.header.stamp.nanosec)

    def on_cam(self, msg):
        self.frames[self.key(msg)] = msg
        while len(self.frames) > 30:
            self.frames.popitem(last=False)

    def on_mask(self, msg):
        cmsg = self.frames.get(self.key(msg))
        if cmsg is None:                                        # no camera image with this stamp
            return
        mask = to_np(msg)
        if self.cam is None:
            self.cam = Camera(mask.shape[1], mask.shape[0], FOV, PITCH, CAM_H)
        cv2.imshow('LKA perception - step by step', render(self.cam, to_np(cmsg), mask))
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = LkaViewer()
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
