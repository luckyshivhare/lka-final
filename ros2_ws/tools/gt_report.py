#!/usr/bin/env python3
"""gt_report.py - compare OUR output with CarMaker ground truth for one logger run (offline).

Input : a folder made by tools/lka_logger.py (lane.csv + cm.csv)
Output: in that folder
  compare.csv  one row per frame: time, segment, truth CTE/HE, our CTE/HE, errors
  compare.png  graph: ours vs truth, and the errors
  text summary on screen: bias / RMS / 95 % / max per road part

Run:  python3 ~/a_ws/tools/gt_report.py            (newest log)
      python3 ~/a_ws/tools/gt_report.py <log folder>
"""
import csv
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_truth import truth  # noqa: E402


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        sorted(glob.glob(os.path.expanduser('~/a_ws/test_out/logs/*/')))[-1]
    C = np.genfromtxt(os.path.join(d, 'cm.csv'), delimiter=',', names=True)
    _, i = np.unique(C['Time'], return_index=True)
    C = C[np.sort(i)]
    L = np.genfromtxt(os.path.join(d, 'lane.csv'), delimiter=',', names=True)
    tw = C['wall_t']
    yaw = np.unwrap(C['CarYaw'])
    # truth at every CarMaker sample, then at each of our frames (camera time stamp)
    T = [truth(x, y, p) for x, y, p in zip(C['CarFr1tx'], C['CarFr1ty'], yaw)]
    seg = np.array([{'STRAIGHT': 2, 'ARC': 1}.get(s, 0) for s, _, _ in T], float)
    tc = np.array([c for _, c, _ in T])
    th = np.array([h for _, _, h in T])
    ts = L['stamp']
    TC = np.interp(ts, tw, np.nan_to_num(tc, nan=1e9))
    TH = np.interp(ts, tw, np.nan_to_num(th, nan=1e9))
    SG = np.interp(ts, tw, seg)
    ok_t = (np.abs(TC) < 50) & (SG == np.round(SG)) & (SG > 0)
    ours_ok = L['lane_detected'] > 0
    ec = L['cte_m'] - TC
    eh = np.degrees(L['he_rad'] - TH)

    with open(os.path.join(d, 'compare.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stamp', 'segment', 'truth_cte_m', 'our_cte_m', 'cte_err_m',
                    'truth_he_deg', 'our_he_deg', 'he_err_deg', 'our_lane_detected'])
        for k in range(len(ts)):
            if ok_t[k]:
                w.writerow([f'{ts[k]:.4f}', {1: 'ARC', 2: 'STRAIGHT'}[int(SG[k])],
                            f'{TC[k]:+.3f}', f'{L["cte_m"][k]:+.3f}', f'{ec[k]:+.3f}',
                            f'{math.degrees(TH[k]):+.2f}', f'{math.degrees(L["he_rad"][k]):+.2f}',
                            f'{eh[k]:+.2f}', int(ours_ok[k])])

    print(f'log: {d}\nframes {len(ts)}, with truth {ok_t.sum()}')
    print(f'{"part":9s} {"frames":>6s} {"valid":>6s} | {"CTE bias":>8s} {"rms":>6s} {"95%":>6s} {"max":>6s} m'
          f' | {"HE bias":>7s} {"rms":>5s} {"95%":>5s} {"max":>5s} deg')
    for sid, name in ((2, 'STRAIGHT'), (1, 'ARC R68'), (None, 'BOTH')):
        sel = ok_t & ((SG == sid) if sid else True)
        g = sel & ours_ok
        if g.sum() == 0:
            print(f'{name:9s} no frames')
            continue
        a, b = ec[g], eh[g]
        print(f'{name:9s} {sel.sum():6d} {100 * g.sum() / sel.sum():5.0f}% | {a.mean():+8.3f} '
              f'{np.sqrt((a ** 2).mean()):6.3f} {np.percentile(abs(a), 95):6.3f} {abs(a).max():6.3f}'
              f' | {b.mean():+7.2f} {np.sqrt((b ** 2).mean()):5.2f} {np.percentile(abs(b), 95):5.2f}'
              f' {abs(b).max():5.2f}')
    print('targets: CTE bias < 0.05, rms < 0.10, max < 0.15 m | HE bias < 0.5, rms < 1, max < 2 deg')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        t = ts - ts[0]
        fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        for a_ in ax:
            for sid, col in ((2, '#e8f0fa'), (1, '#fdf0e0')):
                m = ok_t & (SG == sid)
                if m.any():
                    a_.fill_between(t, 0, 1, where=m, color=col, transform=a_.get_xaxis_transform())
        ax[0].plot(t[ours_ok], L['cte_m'][ours_ok], '.', ms=2.5, color='#7a3ea8', label='OURS')
        ax[0].plot(t[ok_t], TC[ok_t], '.', ms=2.5, color='k', label='TRUTH')
        ax[0].set_ylabel('CTE (m)\n>0 car right of centre')
        ax[0].legend(fontsize=8)
        ax[1].plot(t[ours_ok], np.degrees(L['he_rad'][ours_ok]), '.', ms=2.5, color='#1f6fb2', label='OURS')
        ax[1].plot(t[ok_t], np.degrees(TH[ok_t]), '.', ms=2.5, color='k', label='TRUTH')
        ax[1].set_ylabel('HE (deg)\n>0 lane turns left')
        ax[1].set_ylim(-8, 8)
        ax[1].legend(fontsize=8)
        g = ok_t & ours_ok
        ax[2].plot(t[g], ec[g], '.', ms=2.5, color='#7a3ea8')
        ax[2].set_ylabel('CTE error (m)', color='#7a3ea8')
        ax[2].set_ylim(-0.6, 0.6)
        ax[2].axhline(0, color='grey', lw=0.6)
        a2 = ax[2].twinx()
        a2.plot(t[g], eh[g], '.', ms=2.5, color='#1f6fb2')
        a2.set_ylabel('HE error (deg)', color='#1f6fb2')
        a2.set_ylim(-5, 5)
        ax[2].set_xlabel('time (s)   blue band = straight, orange band = curve R 68 m (truth only there)')
        fig.suptitle(f'Ours vs CarMaker ground truth - {os.path.basename(os.path.normpath(d))}')
        fig.tight_layout()
        fig.savefig(os.path.join(d, 'compare.png'), dpi=110)
        print('saved compare.csv and compare.png in', d)
    except ImportError:
        print('matplotlib missing: saved compare.csv only')


if __name__ == '__main__':
    main()
