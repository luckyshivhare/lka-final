"""gt_truth.py - ground truth CTE / HE for the labhansh.rd5 road (read-only maths, no ROS).

Truth = CarMaker car pose (Car.Fr1.tx, Car.Fr1.ty, Car.Yaw) + exact road geometry.
Only two road parts have an exactly known shape, so truth exists only there:
  ARC      : road segment TurnRight R 66.166 m, angle 100.211 deg. Our lane (3.5 m) is on the
             outside, lane centre radius 66.166 + 1.75 = 67.916 m.
  STRAIGHT : road segment Straight 344.843 m, tangent to the arc.
The arc centre and the straight direction were measured from two independent truth runs
(14 Dec: centre 399.22 / -69.76, direction 82.533 deg; 15 Dec: 399.22 / -69.72, 82.524 deg).

Same point and signs as our perception:
  point  = on the road below the camera (Fr1 + CAM_X metres forward)
  CTE>0  = car RIGHT of lane centre (lane centre is to the left)
  HE>0   = lane direction points LEFT of the car direction
Car drives the loop counter-clockwise (straight first, then a LEFT turn on this arc).
"""
import math

CAM_X = 3.0                       # camera x in Fr1 (vehicle file Sensor.1.pos)
CX, CY = 399.22, -69.74           # arc centre (m, CarMaker world frame)
R_REF = 66.166                    # arc radius of the road reference line (road file)
R_LANE = R_REF + 1.75 + 0.165     # lane centre radius; +0.165 m calibrated 15 Dec: car placed by CarMaker exactly on lane centre (start t=0) on the straight read +0.165
PSI_S = math.radians(82.528)      # straight direction (car driving direction)
ARC_DEG = 100.211                 # arc length in degrees (road file)
STRAIGHT_LEN = 344.843            # straight length (road file)
MARGIN_M = 8.0                    # keep away from the joins (transition / smoothing)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def truth(fr1_x, fr1_y, yaw):
    """Returns (segment, cte_m, he_rad); segment is 'ARC', 'STRAIGHT' or None (no truth)."""
    px = fr1_x + CAM_X * math.cos(yaw)
    py = fr1_y + CAM_X * math.sin(yaw)
    # join point straight -> arc: radius direction is 90 deg right of the straight direction
    th_j = PSI_S - math.pi / 2
    jx, jy = CX + R_REF * math.cos(th_j), CY + R_REF * math.sin(th_j)
    ux, uy = math.cos(PSI_S), math.sin(PSI_S)
    along = (px - jx) * ux + (py - jy) * uy            # < 0 before the join (on the straight)
    dx, dy = px - CX, py - CY
    dist = math.hypot(dx, dy)
    ang = _wrap(math.atan2(dy, dx) - th_j)             # 0 at the join, grows along the arc
    if -STRAIGHT_LEN + MARGIN_M < along < -MARGIN_M:
        d = abs(ux * (CY - py) - uy * (CX - px))       # distance of the centre to the car's line
        cte = d - R_LANE
        he = _wrap(PSI_S - yaw)
        seg = 'STRAIGHT'
    elif along >= 0 and math.radians(MARGIN_M / R_LANE * 57.3) < ang < math.radians(ARC_DEG) - math.radians(MARGIN_M / R_LANE * 57.3):
        cte = dist - R_LANE
        he = _wrap(math.atan2(dy, dx) + math.pi / 2 - yaw)
        seg = 'ARC'
    else:
        return None, float('nan'), float('nan')
    if abs(cte) > 1.75:                                # not in our lane: no truth
        return None, float('nan'), float('nan')
    return seg, cte, he
