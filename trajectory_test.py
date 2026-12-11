"""Smooth trajectory test: fly a circle or a figure-8 and measure how closely it follows.

The shape is turned into smooth polynomial pieces and uploaded to the drone, which
then flies it on its own with the same high-level controller it uses for takeoff and
landing (no hand-over between controllers, so no jerk). Both shapes start and end at
the start mark.

  circle:   radius 0.5 m, IN FRONT of the start mark
            (up to 100 cm forward and 50 cm to each side)
  figure8:  1.2 m wide (60 cm left and right of the start) and 0.6 m deep
            (30 cm forward and back) - the start mark is where the 8 crosses

  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/trajectory_test.py circle            # dry run
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/trajectory_test.py circle --fly
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/trajectory_test.py figure8 --fly
Options: --laps 2  --period S (seconds per lap; bigger = slower)  --size 1.0 (scale 0.5-1.3)
Ctrl+C lands. Saves traj_<shape>_<time>.csv; plot with plot_trajectory.py.
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np
from cflib.crazyflie.mem import MemoryElement, Poly4D

import cf_common
from accuracy_test import PositionLog, LinkLost, wait, apply_gains, restore_gains

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.02
RAMP_S = 3.0          # seconds to speed up at the start and slow down at the end
MAX_SPEED = 0.5       # m/s - refuse anything faster
MAX_PIECES = 30       # trajectory memory on the drone holds ~31 pieces
SETTLE_S = 3.0
TRAJ_ID = 1


def shape_xy(shape, th, size):
    """Position on the shape at angle th (rad). Both start at (0, 0) when th = 0."""
    if shape == 'circle':
        r = 0.5 * size
        return r * (1 - math.cos(th)), r * math.sin(th)          # circle in front of the start
    a, b = 0.6 * size, 0.3 * size
    return b * math.sin(2 * th), a * math.sin(th)                # lobes to the left and right


def build(shape, laps, period, size):
    """Sampled path (t, x, y) with a smooth speed ramp at both ends."""
    total_angle = 2 * math.pi * laps
    w = 2 * math.pi / period
    cruise_angle = total_angle - w * RAMP_S
    if cruise_angle < 0:
        sys.exit('Too few laps for this period - use more laps or a shorter --period.')
    t_total = 2 * RAMP_S + cruise_angle / w
    ts = np.arange(0, t_total + DT / 2, DT)
    wt = np.where(ts < RAMP_S, w * 0.5 * (1 - np.cos(np.pi * ts / RAMP_S)),
         np.where(ts > t_total - RAMP_S, w * 0.5 * (1 - np.cos(np.pi * (t_total - ts) / RAMP_S)), w))
    th = np.concatenate([[0], np.cumsum((wt[1:] + wt[:-1]) / 2 * DT)])
    th *= total_angle / th[-1]                   # end exactly on the start
    xy = np.array([shape_xy(shape, a, size) for a in th])
    return np.column_stack([ts, xy])


def fit_pieces(path):
    """Fit 7th-order polynomial pieces (the drone's trajectory format). Returns pieces, max fit error."""
    t_total = path[-1, 0]
    n = min(MAX_PIECES, max(4, math.ceil(t_total / 1.0)))
    d = t_total / n
    pieces, worst = [], 0.0
    for k in range(n):
        m = (path[:, 0] >= k * d - 1e-9) & (path[:, 0] <= (k + 1) * d + 1e-9)
        tl = path[m, 0] - k * d
        w = np.ones(len(tl)); w[0] = w[-1] = 1000.0      # pin the ends so pieces join up
        coef = []
        for col in (1, 2):
            c = np.polynomial.polynomial.polyfit(tl, path[m, col], 7, w=w)
            worst = max(worst, float(np.abs(np.polynomial.polynomial.polyval(tl, c) - path[m, col]).max()))
            coef.append([float(v) for v in c])
        pieces.append((d, coef[0], coef[1]))
    return pieces, worst


def upload(cf, pieces, height):
    mem = cf.mem.get_mems(MemoryElement.TYPE_TRAJ)[0]
    z = [height] + [0.0] * 7
    mem.trajectory = [Poly4D(d, Poly4D.Poly(cx), Poly4D.Poly(cy), Poly4D.Poly(z), Poly4D.Poly([0.0] * 8))
                      for d, cx, cy in pieces]
    if not mem.write_data_sync():
        raise RuntimeError('Uploading the trajectory to the drone failed')
    cf.high_level_commander.define_trajectory(TRAJ_ID, 0, len(pieces))


def fly(scf, path, args):
    cf = scf.cf
    hl = cf.high_level_commander
    log = PositionLog(scf)
    log.cfg.start()
    t_start = None
    try:
        print(f'Taking off to {args.height} m ...')
        t_to = time.time()
        cf_common.takeoff(scf, args.brushless, args.height, 2.0,
                          lambda: log.samples[-1][3] if log.samples else 0.0, lambda: wait(log, 0.01))
        wait(log, max(0.0, 2.0 + SETTLE_S - (time.time() - t_to)))
        z = log.samples[-1][3]
        if z < args.height - 0.15:
            raise cf_common.TakeoffFailed(f'only reached {z*100:.0f} cm - not starting the shape')
        hl.go_to(0.0, 0.0, args.height, 0.0, 1.5)          # line up exactly on the start
        wait(log, 2.0)
        print(f'Flying the {args.shape} ({args.laps} laps, {path[-1, 0]:.0f} s) ...')
        t_start = time.time()
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        wait(log, path[-1, 0] + 1.0)
    except KeyboardInterrupt:
        print('\nInterrupted - landing now.')
    except cf_common.TakeoffFailed as e:
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        print('\n!!! RADIO LINK LOST - trying to land. If it keeps hovering, catch it and switch it off.')
    finally:
        for _ in range(5):
            try:
                hl.land(0.0, 2.0)
            except Exception:
                pass
            time.sleep(0.5)
        try:
            hl.stop()
            if args.brushless:
                cf.supervisor.send_arming_request(False)
            log.cfg.stop()
        except Exception:
            pass
    return log, t_start


def score(log, t_start, path, height):
    est = np.array([s[:4] for s in log.samples])
    est = est[(est[:, 0] >= t_start) & (est[:, 0] <= t_start + path[-1, 0])]
    if len(est) < 20:
        return None
    tt = est[:, 0] - t_start
    tx, ty = np.interp(tt, path[:, 0], path[:, 1]), np.interp(tt, path[:, 0], path[:, 2])
    lag = np.hypot(est[:, 1] - tx, est[:, 2] - ty) * 100
    d = np.sqrt(((est[:, None, 1:3] - path[None, ::5, 1:3]) ** 2).sum(-1)).min(1) * 100
    return {'path_mean_cm': round(float(d.mean()), 1), 'path_max_cm': round(float(d.max()), 1),
            'lag_mean_cm': round(float(lag.mean()), 1), 'lag_max_cm': round(float(lag.max()), 1),
            'height_rms_cm': round(float(np.sqrt(((est[:, 3] - height) ** 2).mean()) * 100), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('shape', choices=['circle', 'figure8'])
    ap.add_argument('--fly', action='store_true')
    ap.add_argument('--laps', type=int, default=2)
    ap.add_argument('--period', type=float, default=None, help='seconds per lap (default circle 12, figure8 18)')
    ap.add_argument('--size', type=float, default=1.0, help='scale the shape (0.5-1.3)')
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    args.period = args.period or (12.0 if args.shape == 'circle' else 18.0)
    if not 0.5 <= args.size <= 1.3 or not 0.3 <= args.height <= 1.0 or not 1 <= args.laps <= 5:
        sys.exit('Keep --size 0.5-1.3, --height 0.3-1.0, --laps 1-5.')

    path = build(args.shape, args.laps, args.period, args.size)
    pieces, fit_err = fit_pieces(path)
    speed = np.hypot(*np.gradient(path[:, 1:3], DT, axis=0).T)
    xs, ys = path[:, 1] * 100, path[:, 2] * 100
    print(f'{args.shape}: {args.laps} laps, {args.period:g} s per lap, {path[-1, 0]:.0f} s in total, '
          f'top speed {speed.max():.2f} m/s, height {args.height} m')
    print(f'Space used from the start mark: forward {xs.min():.0f} to {xs.max():.0f} cm, '
          f'left {ys.min():.0f} to {ys.max():.0f} cm. Keep ~50 cm extra clear all around.')
    print(f'Uploaded as {len(pieces)} smooth pieces (fit error {fit_err*1000:.1f} mm).')
    if speed.max() > MAX_SPEED:
        sys.exit(f'Too fast ({speed.max():.2f} m/s > {MAX_SPEED}). Use a longer --period.')
    if fit_err > 0.005:
        sys.exit('Shape too long to fit the drone\'s memory accurately - use fewer laps or a shorter period.')
    if not args.fly:
        print('Dry run only. Add --fly to take off.'); return

    cf_common.init()
    uri = cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'Connecting to {uri} ...')
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems:
            sys.exit('NOT READY: ' + '; '.join(problems))
        print('Uploading the trajectory ...')
        upload(scf.cf, pieces, args.height)
        print('Controller settings:')
        changes = apply_gains(scf, args)
        try:
            log, t_start = fly(scf, path, args)
        finally:
            try:
                restore_gains(scf, changes)
            except Exception:
                pass

    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = os.path.join(HERE, f'traj_{args.shape}_{stamp}.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'time', 'x', 'y', 'z'])
        if t_start:
            for r in path:
                w.writerow(['setpoint', t_start + r[0], r[1], r[2], args.height])
        for s in log.samples:
            w.writerow(['estimate', s[0], s[1], s[2], s[3]])
    m = score(log, t_start, path, args.height) if t_start else None
    if m:
        print(f'\nResult ({args.shape}, drone\'s own estimate):')
        print(f'  Distance from the planned path:  mean {m["path_mean_cm"]} cm, max {m["path_max_cm"]} cm')
        print(f'  Lag behind the moving target:    mean {m["lag_mean_cm"]} cm, max {m["lag_max_cm"]} cm')
        print(f'  Height wobble (rms):             {m["height_rms_cm"]} cm')
        print('Measure where it landed from the start mark (e.g. 5 cm forward, 2 cm right).')
    print(f'Saved {out}')
    print('Plot it:  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_trajectory.py')


if __name__ == '__main__':
    main()
