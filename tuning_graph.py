"""Top-view graph of the flight paths of recent accuracy-test flights vs the target square.

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/tuning_graph.py            # the 3 tuning flights
  ~/crazyflie/aideck-env/bin/python ~/crazyflie/tuning_graph.py -n 4       # last 4 labelled flights
Saves flight_paths.png next to this script.
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compare_flights import metrics

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ['#4C78A8', '#2CA02C', '#E45756', '#B279A2', '#F58518']

ap = argparse.ArgumentParser()
ap.add_argument('-n', type=int, default=3)
args = ap.parse_args()

logs = [p for p in sorted(glob.glob(os.path.join(HERE, 'flight_log_*.csv')))
        if os.path.exists(p[:-4] + '.json')][-args.n:]
flights = []
for p in logs:
    info = json.load(open(p[:-4] + '.json'))
    rows = list(csv.DictReader(open(p)))
    x = np.array([float(r['x']) for r in rows]); y = np.array([float(r['y']) for r in rows])
    z = np.array([float(r['z']) for r in rows])
    errs = info.get('corner_errors_cm') or [np.nan]
    flights.append(dict(label=f'{info["label"]} (velKp {info["gains"]["velCtlPid.vxKp"]:g})',
                        x=x, y=y, air=z > 0.4, m=metrics(p, info.get('side', 0.5)),
                        corner=float(np.mean(errs))))

fig, ax = plt.subplots(figsize=(7, 7))
sq = np.array([(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5), (0, 0)]) * 100
ax.plot(-sq[:, 1], sq[:, 0], 'k--', lw=1.5, label='target square')
ax.plot(-sq[:4, 1], sq[:4, 0], 'ks', ms=7, mfc='none')
for f, c in zip(flights, COLORS):
    ax.plot(-f['y'][f['air']] * 100, f['x'][f['air']] * 100, color=c, lw=1.6,
            label=f"{f['label']}: corner error {f['corner']:.1f} cm")
ax.annotate('start', (0, 0), (8, -6), textcoords='offset points', fontsize=9)
ax.set_aspect('equal'); ax.grid(alpha=0.3)
ax.set_xlabel('left  <-  y (cm)'); ax.set_ylabel('x forward (cm)')
xt = ax.get_xticks(); ax.set_xticks(xt); ax.set_xticklabels([f'{-v:g}' for v in xt])
ax.set_title('Crazyflie flying a 0.5 m square at 0.5 m height\n(top view, from the drone\'s position estimate)')
ax.legend(fontsize=9, loc='center')
ax.spines[['top', 'right']].set_visible(False)

fig.tight_layout()
out = os.path.join(HERE, 'flight_paths.png')
fig.savefig(out, dpi=150)
print(f'Saved {out}')
