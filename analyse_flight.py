"""Summarise a flight log from accuracy_test.py.
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/analyse_flight.py [flight_log.csv]
"""
import csv, glob, os, sys
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob(os.path.expanduser('~/crazyflie/flight_log_*.csv')))
rows = list(csv.DictReader(open(path)))
t = np.array([float(r['time']) for r in rows]); t -= t[0]
x, y, z, yaw, sq = (np.array([float(r[k]) for r in rows]) for k in ('x', 'y', 'z', 'yaw', 'squal'))
air = z > 0.4
print(f'{os.path.basename(path)}: {len(t)} samples over {t[-1]:.1f} s, airborne {air.sum() * 0.05:.1f} s')

dt = np.median(np.diff(t))
win = max(3, int(1.0 / dt))
def hp(v):  # remove slow motion (1 s moving average) to leave the wobble
    k = np.ones(win) / win
    return v - np.convolve(v, k, mode='same')
ax, ay, az = hp(x)[air], hp(y)[air], hp(z)[air]
print(f'Wobble (position minus 1 s average), airborne: x rms {ax.std()*100:.1f} cm, y rms {ay.std()*100:.1f} cm, '
      f'z rms {az.std()*100:.1f} cm; peak x {np.abs(ax).max()*100:.1f} cm, y {np.abs(ay).max()*100:.1f} cm')
for name, v in (('x', ax), ('y', ay)):
    f = np.fft.rfftfreq(len(v), dt); p = np.abs(np.fft.rfft(v - v.mean()))
    band = (f > 0.3) & (f < 5)
    print(f'  dominant {name} wobble frequency: {f[band][p[band].argmax()]:.2f} Hz')

corners = [(0.5, 0, 0.5), (0.5, 0.5, 0.5), (0, 0.5, 0.5), (0, 0, 0.5)]
print('Hover at each corner (samples within 6 cm of target):')
for cx, cy, cz in corners:
    m = air & (np.hypot(x - cx, y - cy) < 0.06)
    if m.sum() < 5:
        print(f'  ({cx}, {cy}): too few samples'); continue
    print(f'  ({cx:.1f}, {cy:.1f}): {m.sum()*dt:.1f}s, spread x {np.ptp(x[m])*100:.1f} cm, y {np.ptp(y[m])*100:.1f} cm')
print(f'Overshoot: max x {x.max():.3f} m (target 0.5), max y {y.max():.3f} m (target 0.5), '
      f'min x {x[air].min():.3f}, min y {y[air].min():.3f}')
print(f'Height while airborne: mean {z[air].mean():.3f} m, range {z[air].min():.3f}-{z[air].max():.3f} m')
print(f'Yaw drift: {yaw[air].min():.1f} to {yaw[air].max():.1f} deg')
print(f'Flow quality in air: mean {sq[air].mean():.0f}, min {sq[air].min():.0f}')
print(f'Final estimate after landing: x {x[-1]*100:+.1f} cm, y {y[-1]*100:+.1f} cm')
