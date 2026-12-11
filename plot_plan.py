"""Draw a planned path (and the flight, if flown) from plan_path.py.

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_plan.py               # newest plan
  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_plan.py plan_20261208_150000.json
Saves a .png next to the .json. Top view: forward is up, left is to the left.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob(os.path.join(HERE, 'plan_*.json')), key=os.path.getmtime)
path = path if os.path.isabs(path) else os.path.join(HERE, path)
r = json.load(open(path))
m = r['margin_cm']

fig, ax = plt.subplots(figsize=(7, 8))
a = r['area_cm']        # fwd_min, fwd_max, left_min, left_max
ax.add_patch(Rectangle((-a[3], a[0]), a[3] - a[2], a[1] - a[0], fill=False, ls=':', color='#999999'))
for i, (bx, by, w, d) in enumerate(r['boxes_cm']):
    # screen x = -left, screen y = forward
    ax.add_patch(FancyBboxPatch((-by - w / 2, bx - d / 2), w, d, boxstyle=f'round,pad={m}',
                                fc='#E45756', alpha=0.12, ec='#E45756', ls='--',
                                label='safety margin' if i == 0 else None))
    ax.add_patch(Rectangle((-by - w / 2, bx - d / 2), w, d, fc='#E45756', ec='#9E2A2B',
                           label=('obstacle where the camera put it' if r.get('obstacle_front_est_cm') else 'box')
                           if i == 0 else None))
if r.get('real_obstacle_front_cm') and r.get('width_cm') and r.get('boxes_cm'):
    # go_around.py: the box above is where the CAMERA put the obstacle; this is where the tape says it is
    f0, w, d, by = r['real_obstacle_front_cm'], r['width_cm'], r['depth_cm'], r['boxes_cm'][0][1]
    ax.add_patch(Rectangle((-by - w / 2, f0), w, d, fill=False, ec='k', lw=1.5, ls='-.',
                           label='real obstacle (tape)'))
c = np.array(r['corners']) * 100
p = np.array(r['path']) * 100
ax.plot(-c[:, 1], c[:, 0], 'o:', color='#888888', ms=4, lw=1, label='straight-line waypoints')
ax.plot(-p[:, 1], p[:, 0], 'k--', lw=1.6, label='planned smooth path')
if r.get('flown'):
    f = np.array(r['flown']) * 100
    air = f[:, 2] > 30
    ax.plot(-f[air, 1], f[air, 0], color='#4C78A8', lw=1.6, label='flown (drone estimate)')
gx, gy = r['goal_cm']
ax.plot(0, 0, 'k+', ms=14, mew=2); ax.annotate('start', (0, 0), (8, -12), textcoords='offset points')
ax.plot(-gy, gx, 'g*', ms=16, label='goal')
if r.get('measured_landing_cm'):
    lf, ll = r['measured_landing_cm']
    ax.plot(-ll, lf, 'x', color='#2CA02C', ms=10, mew=2, label='real landing (measured)')
ax.set_aspect('equal'); ax.grid(alpha=0.3)
ax.set_xlim(-a[3] - 10, -a[2] + 10); ax.set_ylim(a[0] - 10, a[1] + 10)
ax.set_xlabel('left  <-  y (cm)'); ax.set_ylabel('x forward (cm)')
xt = ax.get_xticks(); ax.set_xticks(xt); ax.set_xticklabels([f'{-v + 0:g}' for v in xt])
title = 'Path planned around obstacles (A*)'
if r.get('real_obstacle_front_cm') and r.get('obstacle_front_est_cm'):
    title = (f'See and go around: camera placed the obstacle at {r["obstacle_front_est_cm"]:.0f} cm '
             f'(tape {r["real_obstacle_front_cm"]:.0f} cm)')
if r.get('path_dev_mean_cm') is not None:
    title += f'\nflown within {r["path_dev_mean_cm"]} cm of the plan on average, closest to a box {r["closest_box_cm"]:.0f} cm'
ax.set_title(title, fontsize=11)
ax.legend(fontsize=8, loc='best')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
out = path[:-5] + '.png'
fig.savefig(out, dpi=150)
print(f'Saved {out}')
