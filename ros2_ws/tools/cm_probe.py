#!/usr/bin/env python3
"""cm_probe.py - asks CarMaker (read-only) which quantity names exist and their value now.
Usage: python3 cm_probe.py [name ...]   (no names -> built-in candidate list)"""
import sys
from pycarmaker import CarMaker

IP, PORT = '172.20.48.1', 16660
CANDIDATES = [
    'Time', 'Vhcl.v', 'Car.v', 'Car.YawRate', 'Car.Yaw', 'Car.Pitch', 'Car.Roll',
    'Car.Fr1.tx', 'Car.Fr1.ty', 'Car.tx', 'Car.ty',
    'Car.Road.sRoad', 'Car.Road.tRoad', 'Car.Road.tx', 'Car.Road.ty',
    'Car.Road.Path.DevDist', 'Car.Road.Path.DevAng',
    'Car.Road.Lane.Act.Width', 'Car.Road.Lane.Act.LaneId', 'Car.Road.Lane.Act.tRoad',
    'Car.Road.Lane.OnLeft.Width', 'Car.Road.Lane.OnRight.Width',
]
names = sys.argv[1:] or CANDIDATES
cm = CarMaker(IP, PORT)
cm.connect()
for n in names:
    cm.send('QuantSubscribe {' + n + '}\r')
    r = cm.send('expr {$Qu(' + n + ')}\r').decode(errors='replace').strip()
    ok = r.startswith('O')
    print(f"{'YES' if ok else 'no ':4s} {n:32s} {r[1:].split()[0] if ok and len(r) > 1 else r[:60]!r}")
