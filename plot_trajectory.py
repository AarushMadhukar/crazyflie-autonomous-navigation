"""Plot a trajectory flight: planned path vs what the drone flew (top view).

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_trajectory.py              # newest flight
  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_trajectory.py traj_circle_20261208_150000.csv
Saves a .png next to the .csv.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob(os.path.join(HERE, 'traj_*.csv')), key=os.path.getmtime)
path = path if os.path.isabs(path) else os.path.join(HERE, path)
rows = list(csv.DictReader(open(path)))
sp = np.array([[float(r['time']), float(r['x']), float(r['y'])] for r in rows if r['kind'] == 'setpoint'])
es = np.array([[float(r['time']), float(r['x']), float(r['y']), float(r['z'])] for r in rows if r['kind'] == 'estimate'])
fly = es[(es[:, 0] >= sp[0, 0]) & (es[:, 0] <= sp[-1, 0])]
air = es[es[:, 3] > 0.3]

fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(-air[:, 2] * 100, air[:, 1] * 100, color='#bbbbbb', lw=1, label='takeoff / landing')
ax.plot(-sp[:, 2] * 100, sp[:, 1] * 100, 'k--', lw=1.5, label='planned path')
ax.plot(-fly[:, 2] * 100, fly[:, 1] * 100, color='#4C78A8', lw=1.6, label='flown (drone estimate)')
ax.plot(0, 0, 'k+', ms=14, mew=2); ax.annotate('start', (0, 0), (8, -12), textcoords='offset points')
ax.set_aspect('equal'); ax.grid(alpha=0.3)
ax.set_xlabel('left  <-  y (cm)'); ax.set_ylabel('x forward (cm)')
xt = ax.get_xticks(); ax.set_xticks(xt); ax.set_xticklabels([f'{-v:g}' for v in xt])
name = os.path.basename(path).split('_')[1]
ax.set_title(f'Crazyflie {name} trajectory (top view)')
ax.legend(fontsize=9, loc='upper right')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
out = path[:-4] + '.png'
fig.savefig(out, dpi=150)
print(f'Saved {out}')
