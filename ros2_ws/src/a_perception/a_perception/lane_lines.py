"""lane_lines.py - STEP 2: lane mask -> lane line centre-lines (image pixels).

Input : lane mask from the LKA-OD model (0 background, 1 solid, 2 dashed), any size.
Output: list of lines; each line = dict(cls, curve (N,2 x,y pixels, ordered near -> far),
        length (px), centre (x,y), ok (False if the line has a sharp kink), kink (rad)).

How (checked on 90 real CarMaker frames, 12 Dec):
  1. ignore the bonnet area and the far part of the image (top 40 %), where lines merge
  2. per class (solid / dashed): close small gaps, split into connected pieces
  3. each piece = one lane line; drop pieces that are too short or sit on the bonnet edge
  4. centre-line that FOLLOWS the piece: walk along the piece from one end to the other
     (shortest path inside the piece), average the pixels every few px, smooth lightly.
     No fixed curve shape is assumed, so sharp and S-shaped bends are followed exactly.
No metres, no CTE/HE here: those are later steps.
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

# Bonnet top (row per column) for 640x640, camera pos 3.0 0.0 1.3, rot 0 8 0 (12 Dec samples).
DEFAULT_HOOD_X = [0, 80, 160, 320, 480, 560, 639]
DEFAULT_HOOD_Y = [583, 538, 519, 504, 519, 533, 567]
_NB = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)]


def hood_top(w, h, hood_x, hood_y):
    """Bonnet top row for every column, scaled from the 640x640 measurement."""
    xs = np.asarray(hood_x, float) * (w / 640.0)
    ys = np.asarray(hood_y, float) * (h / 640.0)
    return np.interp(np.arange(w), xs, ys)


def centre_line(comp, step=6.0, smooth=2):
    """comp: boolean image of ONE piece. Returns ordered centre-line points (M,2) x,y."""
    ys, xs = np.nonzero(comp)
    n = len(xs)
    idx = -np.ones(comp.shape, np.int64)
    idx[ys, xs] = np.arange(n)
    H, W = comp.shape
    rows, cols, wts = [], [], []
    for dy, dx, wgt in _NB:                        # 8-connected grid graph inside the piece
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        j = np.full(n, -1)
        j[ok] = idx[y2[ok], x2[ok]]
        sel = j >= 0
        rows.append(np.arange(n)[sel]); cols.append(j[sel]); wts.append(np.full(sel.sum(), wgt))
    g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n, n)).tocsr()
    d0 = dijkstra(g, directed=False, indices=int(np.argmax(ys)))   # from the lowest pixel
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))          # one end of the piece
    d = dijkstra(g, directed=False, indices=a)                     # distance along the piece
    d = np.where(np.isfinite(d), d, -1)
    keep = d >= 0
    b = (d[keep] // step).astype(int)
    cnt = np.bincount(b)
    good = cnt > 0
    cx = np.bincount(b, xs[keep])[good] / cnt[good]
    cy = np.bincount(b, ys[keep])[good] / cnt[good]
    pts = np.column_stack([cx, cy])
    if len(pts) > 6:                                               # end bins are partial: drop
        pts = pts[1:-1]
    if smooth and len(pts) > 2 * smooth + 1:                       # light moving average
        k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        pad = np.pad(pts, ((smooth, smooth), (0, 0)), mode='edge')
        pts = np.column_stack([np.convolve(pad[:, 0], k, 'valid'),
                               np.convolve(pad[:, 1], k, 'valid')])
    if pts[0, 1] < pts[-1, 1]:                                     # order: near (bottom) first
        pts = pts[::-1]
    return pts


def _turns(pts):
    """Direction change (rad) between consecutive centre-line segments."""
    v = np.diff(pts, axis=0)
    a = np.arctan2(v[:, 1], v[:, 0])
    return np.abs(np.angle(np.exp(1j * np.diff(a))))


def _trim_hooks(pts, max_turn=0.6, max_drop=4):
    """Remove small hooks at the two ends (a sharp turn there comes from a blob or noise
    joined to the end of the line, not from the road)."""
    for _ in range(max_drop):
        if len(pts) < 5:
            break
        t = _turns(pts)
        if t[0] > max_turn:
            pts = pts[1:]
        elif t[-1] > max_turn:
            pts = pts[:-1]
        else:
            break
    return pts


def extract_lines(mask, hood_x=DEFAULT_HOOD_X, hood_y=DEFAULT_HOOD_Y, hood_margin=15,
                  top_frac=0.40, min_px=150, min_len=100, hood_near=45, close_px=11, edge_px=10,
                  max_kink=0.6):
    h, w = mask.shape
    top = hood_top(w, h, hood_x, hood_y)
    m = mask.copy()
    m[np.arange(h)[:, None] >= (top - hood_margin)[None, :]] = 0     # bonnet
    m[: int(h * top_frac)] = 0                                       # far part
    lines = []
    for cls in (1, 2):
        b = (m == cls).astype(np.uint8)
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
        n, lab, st, cen = cv2.connectedComponentsWithStats(b, 8)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < min_px:
                continue
            c = cen[k]
            if c[1] > top[int(c[0])] - hood_near:                    # bonnet-edge noise
                continue
            x0, y0, bw, bh = st[k, :4]
            comp = lab[y0:y0 + bh, x0:x0 + bw] == k
            pts = centre_line(comp) + [x0, y0]
            # ends cut by the image border, the bonnet or the far cut are distorted: drop them
            xi = np.clip(pts[:, 0].astype(int), 0, w - 1)
            inside = ((pts[:, 0] > edge_px) & (pts[:, 0] < w - 1 - edge_px)
                      & (pts[:, 1] < top[xi] - hood_margin - edge_px)
                      & (pts[:, 1] > h * top_frac + edge_px))
            pts = _trim_hooks(pts[inside])
            if len(pts) < 3:
                continue
            length = float(np.sum(np.hypot(*np.diff(pts, axis=0).T))) if len(pts) > 1 else 0.0
            if length < min_len:
                continue
            kink = float(_turns(pts).max()) if len(pts) > 2 else 0.0
            lines.append(dict(cls=cls, curve=pts, length=length, centre=c,
                              ok=kink < max_kink, kink=kink))
    return lines


def draw_lines(img, lines, hood_x=DEFAULT_HOOD_X, hood_y=DEFAULT_HOOD_Y, hood_margin=15,
               top_frac=0.40):
    """Draw centre-lines: green = solid, yellow = dashed, red = not trusted (sharp kink).
    Ignored areas are darkened."""
    out = img.copy()
    h, w = out.shape[:2]
    top = hood_top(w, h, hood_x, hood_y)
    ignore = np.arange(h)[:, None] >= (top - hood_margin)[None, :]
    ignore[: int(h * top_frac)] = True
    out[ignore] = (out[ignore] * 0.55).astype(np.uint8)
    for ln in lines:
        col = (0, 255, 0) if ln['cls'] == 1 else (0, 255, 255)
        if not ln.get('ok', True):
            col = (0, 0, 255)                     # red = line has a sharp kink: not trusted
        pts = np.round(ln['curve']).astype(np.int32)
        cv2.polylines(out, [pts], False, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.polylines(out, [pts], False, col, 2, cv2.LINE_AA)
    return out
