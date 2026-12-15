"""lane_geometry.py - STEPS 3-5: lane line pixels -> road metres -> own lane -> CTE and heading.

Frame (ISO vehicle convention), origin on the road directly below the camera:
    X forward (m), Y left (m).
Camera: pinhole, FoV and image size from CarMaker, pitched down by `pitch_deg`, height `cam_h`.

Outputs per frame (dict) or None:
    cte_m       lane-centre Y at X = 0   (> 0: lane centre is LEFT of the car = car is right of centre)
    heading_rad angle of lane-centre direction at X = 0 (> 0: lane turns/points LEFT of car axis)
    curv_1pm    lane-centre curvature (> 0: left bend)
    width_m     lane width at x_ref
    conf        1.0 (both own-lane lines; one-line mode is off by default)
"""
import math

import numpy as np


class Camera:
    def __init__(self, width=640, height=640, fov_deg=60.0, pitch_deg=7.3, cam_h=1.3):
        self.w, self.h = width, height
        self.f = (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        self.cx, self.cy = width / 2.0, height / 2.0
        self.th = math.radians(pitch_deg)
        self.cam_h = cam_h

    def to_ground(self, pts):
        """Image points (N,2 x,y px) -> road points (N,2 X fwd, Y left) in metres.
        Points at/above the horizon are dropped."""
        xn = (pts[:, 0] - self.cx) / self.f
        yn = (pts[:, 1] - self.cy) / self.f
        s, c = math.sin(self.th), math.cos(self.th)
        dx = c - yn * s
        dy = -xn
        dz = -s - yn * c
        ok = dz < -1e-3
        t = self.cam_h / -dz[ok]
        return np.column_stack([t * dx[ok], t * dy[ok]])


def fit_line_m(P, x_max=30.0, deg=2):
    """Fit Y = c0 + c1 X + c2 X^2 to road points (X <= x_max). Returns coeffs [c0,c1,c2], Xmin, Xmax."""
    P = P[(P[:, 0] > 0) & (P[:, 0] <= x_max)]
    if len(P) < 4:
        return None
    span = P[:, 0].max() - P[:, 0].min()
    d = deg if span > 8.0 else 1
    c = np.polyfit(P[:, 0], P[:, 1], d)[::-1]
    c = np.concatenate([c, np.zeros(3 - len(c))])
    return c, float(P[:, 0].min()), float(P[:, 0].max())


def poly(c, x):
    return c[0] + c[1] * x + c[2] * x * x


def centre_points(gl, gr, x_max=30.0, n=60):
    """Lane centre straight from the measured points: at each distance X the middle of the
    left and right line (both interpolated in metres). Only where BOTH lines were seen.
    Checked on 90 frames: max 2.9 px from the pixel middle of the two lines (quadratic fit:
    13 px on curve entries, because a quadratic cannot follow straight -> bend)."""
    a = gl[np.argsort(gl[:, 0])]
    b = gr[np.argsort(gr[:, 0])]
    lo, hi = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0], x_max)
    if hi - lo < 1.0:
        return None
    X = np.linspace(lo, hi, n)
    return np.column_stack([X, (np.interp(X, a[:, 0], a[:, 1]) + np.interp(X, b[:, 0], b[:, 1])) / 2])


def lane_state(lines, cam, last_width=None, x_ref=6.0, lane_width=None, width_tol=0.6,
               w_min=2.5, w_max=5.0, x_near=15.0, x_far=30.0, one_line=False):
    """lines: output of lane_lines.extract_lines (only trusted lines are used).
    CTE and heading come from a fit of the NEAR part (X <= x_near): on curve entries a fit
    reaching far ahead bends the near slope (checked on 90 frames: heading std 0.73 deg with
    15 m, 1.61 deg with 30 m). Curvature comes from the longer fit (X <= x_far).
    lane_width: real lane width (m) if known; frames whose measured width differs by more
    than width_tol are rejected (e.g. hill crest, where the flat-road assumption fails).
    one_line: also give CTE/HE from a single line + lane width. Off by default: tested on
    90 frames against the two-line result, heading error was 1.5 deg mean / 10.6 deg max.
    Returns (state dict or None, left, right)."""
    fits = []
    for ln in lines:
        if not ln.get('ok', True):
            continue
        G = cam.to_ground(ln['curve'])
        near = fit_line_m(G, x_max=x_near)
        far = fit_line_m(G, x_max=x_far)
        if near is not None:
            fits.append((near, far, dict(ln, ground=G)))
    left = [(poly(n[0], x_ref), n, f, ln) for n, f, ln in fits if poly(n[0], x_ref) > 0]
    right = [(poly(n[0], x_ref), n, f, ln) for n, f, ln in fits if poly(n[0], x_ref) <= 0]
    L = min(left, key=lambda t: t[0]) if left else None          # nearest line on the left
    R = max(right, key=lambda t: t[0]) if right else None        # nearest line on the right
    expect = lane_width or last_width
    if L and R:
        width = L[0] - R[0]
        if not (w_min <= width <= w_max):
            return None, L, R
        if lane_width and abs(width - lane_width) > width_tol:
            return None, L, R
        c = (L[1][0] + R[1][0]) / 2.0
        cf = (L[2][0] + R[2][0]) / 2.0 if (L[2] and R[2]) else c
        x_end = min(L[2][2] if L[2] else L[1][2], R[2][2] if R[2] else R[1][2])
        curv = (L[2][0][2] + R[2][0][2]) if (L[2] and R[2]) else 2 * c[2]   # 2*mean(c2)
        conf = 1.0
        cpts = centre_points(L[3]['ground'], R[3]['ground'], x_max=x_far)
    elif (L or R) and one_line:
        width = expect or 3.6
        side = L if L else R
        c = side[1][0].copy()
        c[0] += -width / 2.0 if L else width / 2.0
        cf = side[2][0].copy() if side[2] else c.copy()
        cf[0] += -width / 2.0 if L else width / 2.0
        x_end = side[2][2] if side[2] else side[1][2]
        curv = 2 * side[2][0][2] if side[2] else 2 * c[2]
        conf = 0.5
        cpts = None
    else:
        return None, L, R
    return dict(cte_m=float(c[0]), heading_rad=float(math.atan(c[1])), curv_1pm=float(curv),
                width_m=float(width), conf=conf, centre=c, centre_draw=cf,
                x_end=float(x_end), centre_pts=cpts), L, R

def to_image(cam, X, Y):
    """Road points (X fwd, Y left, on the road) -> image pixels (for drawing)."""
    s, c = math.sin(cam.th), math.cos(cam.th)
    Z = -cam.cam_h
    xc = -Y
    yc = -X * s - Z * c
    zc = X * c - Z * s
    return np.column_stack([cam.cx + cam.f * xc / zc, cam.cy + cam.f * yc / zc])


def draw_state(img, cam, st, L, R, x_from=3.0, x_to=25.0):
    """Draw the lane centre (white) and the CTE/HE text. L, R unused (kept for the call)."""
    import cv2
    out = img.copy()
    if st:
        # drawn from the measured centre points (middle of both lines, only where both seen);
        # CTE/HE come from the near (15 m) fit at X = 0
        if st.get('centre_pts') is not None:
            C = st['centre_pts'][st['centre_pts'][:, 0] <= x_to]
            pts = to_image(cam, C[:, 0], C[:, 1])
        else:
            Xc = np.linspace(x_from, max(x_from + 1.0, min(x_to, st['x_end'])), 30)
            pts = to_image(cam, Xc, poly(st['centre_draw'], Xc))
        cv2.polylines(out, [pts.astype(np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA)
        txt = (f"CTE {st['cte_m']:+.2f} m   HE {math.degrees(st['heading_rad']):+.1f} deg   "
               f"w {st['width_m']:.2f} m  c{st['conf']:.1f}")
    else:
        txt = 'NO LANE (both own-lane lines needed)'
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out
