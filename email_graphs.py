"""Graphs for the 2026-12-08 update email to Professor Zi.

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/email_graphs.py
Saves in ~/crazyflie/email_graphs/: 1_drift.png, 2_takeoff.png, 3_trajectories.png
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'email_graphs')
BLUE, ORANGE = '#257de0', '#f47230'          # categorical slots 1, 2
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'axes.edgecolor': '#bbbbbb',
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.titleweight': 'bold', 'axes.titlesize': 11, 'legend.frameon': False})


def topview(ax):
    """x forward = up, y left = left of the page."""
    ax.set_aspect('equal')
    ax.set_xlabel('sideways (cm, left is left)'); ax.set_ylabel('forward (cm)')


def drift():
    runs = json.load(open(os.path.join(HERE, 'drift_results.json')))
    fig, ax = plt.subplots(figsize=(6, 5.6))
    sq = np.array([[0, 0], [50, 0], [50, 50], [0, 50], [0, 0]])
    ax.plot(-sq[:, 1], sq[:, 0], color='#bbbbbb', lw=1, ls='--', zorder=1)
    flown = 0.0
    prev = (0.0, 0.0)
    for r in runs:
        tx, ty = r['target_cm']; rx, ry = r['real_cm']
        flown += np.hypot(tx - prev[0], ty - prev[1]); prev = (tx, ty)
        err = np.hypot(rx - tx, ry - ty)
        ax.plot([-ty, -ry], [tx, rx], color=INK2, lw=1, zorder=2)
        ax.scatter(-ty, tx, s=90, marker='s', facecolor='white', edgecolor=INK2, lw=1.5, zorder=3)
        ax.scatter(-ry, rx, s=60, color=BLUE, edgecolor='white', lw=2, zorder=4)
        dx = 10 if -ty >= -25 else -10
        ax.annotate(f"corner {r['corner']}\n{err:.1f} cm off", (-ry, rx), (dx * 1.2, 8 if tx > 25 else -26),
                    textcoords='offset points', ha='left' if dx > 0 else 'right', fontsize=9, color=INK)
    ax.scatter([], [], s=90, marker='s', facecolor='white', edgecolor=INK2, label='target')
    ax.scatter([], [], s=60, color=BLUE, label='real landing (tape measure)')
    ax.set_xlim(-75, 25); ax.set_ylim(-20, 80)
    topview(ax)
    xt = ax.get_xticks(); ax.set_xticks(xt); ax.set_xticklabels([f'{-v + 0:g}' for v in xt])
    ax.set_title('Drift test: where it really landed (top view)', loc='left', pad=20)
    ax.legend(loc='upper left', fontsize=9, bbox_to_anchor=(0, -0.12), ncol=2)
    ax.text(0, 1.015, 'One flight per corner of a 50 cm square. Error grows ~3.5 cm per metre flown.',
            transform=ax.transAxes, fontsize=9, color=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, '1_drift.png'), dpi=160); plt.close(fig)


def takeoff():
    files = [('takeoff_log_20261208_141008.csv', 'before: Flow deck on from the floor', ORANGE),
             ('takeoff_log_20261208_141115.csv', 'after: Flow deck ignored below 8 cm', BLUE)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    for f, label, c in files:
        r = np.array([[float(v) for v in row.values()] for row in csv.DictReader(open(os.path.join(HERE, f)))])
        t = r[:, 0]
        t = t - t[np.argmax(r[:, 3] > 0.03)]
        tilt = np.hypot(r[:, 4], r[:, 5])
        m = (t > -1) & (t < 5)
        a1.plot(t[m], tilt[m], color=c, lw=2, label=f'{label} (max {tilt[m].max():.0f}°)')
        a2.plot(t[m], r[m, 3] * 100, color=c, lw=2)
    a1.set_ylabel('tilt (degrees)'); a1.set_ylim(bottom=0)
    a1.legend(fontsize=9, loc='upper right')
    a1.set_title('Takeoff wobble fix: how far the drone tilts while taking off', loc='left')
    a2.set_ylabel('height (cm)'); a2.set_xlabel('seconds after leaving the floor'); a2.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, '2_takeoff.png'), dpi=160); plt.close(fig)


def trajectories():
    files = [('traj_circle_20261208_142633.csv', 'Circle, 1 m across'),
             ('traj_figure8_20261208_142801.csv', 'Figure-8, 1.2 m x 0.6 m')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, (f, title) in zip(axes, files):
        rows = list(csv.DictReader(open(os.path.join(HERE, f))))
        sp = np.array([[float(r['time']), float(r['x']), float(r['y'])] for r in rows if r['kind'] == 'setpoint'])
        es = np.array([[float(r['time']), float(r['x']), float(r['y'])] for r in rows if r['kind'] == 'estimate'])
        fly = es[(es[:, 0] >= sp[0, 0]) & (es[:, 0] <= sp[-1, 0])]
        d = np.array([np.min(np.hypot(sp[:, 1] - p[1], sp[:, 2] - p[2])) for p in fly]) * 100
        ax.plot(-sp[:, 2] * 100, sp[:, 1] * 100, color=INK2, lw=1.5, ls='--', label='planned path')
        ax.plot(-fly[:, 2] * 100, fly[:, 1] * 100, color=BLUE, lw=2, label='flown')
        ax.plot(0, 0, marker='+', color=INK, ms=12, mew=2)
        ax.annotate('start', (0, 0), (6, -12), textcoords='offset points', fontsize=9, color=INK2)
        topview(ax)
        xt = ax.get_xticks(); ax.set_xticks(xt); ax.set_xticklabels([f'{-v + 0:g}' for v in xt])
        ax.set_title(f'{title}\noff the path: {d.mean():.1f} cm average, {d.max():.1f} cm max', loc='left')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=9)
    fig.suptitle('Smooth trajectories (top view, 2 laps each, drone\'s own position estimate)',
                 x=0.01, ha='left', fontsize=11, color=INK2)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94]); fig.savefig(os.path.join(OUT, '3_trajectories.png'), dpi=160); plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    drift(); takeoff(); trajectories()
    print(f'Saved graphs in {OUT}')
