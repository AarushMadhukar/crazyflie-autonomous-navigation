"""Fly a square with the Flow deck and measure how closely the drone hits each corner.

Without --fly it only prints the flight plan (safe dry run). With --fly it runs
preflight checks, takes off, visits each waypoint, holds, logs the position
estimate, lands, and prints the error per waypoint. Ctrl+C lands immediately.

Examples:
  ./crazyflie-env/bin/python accuracy_test.py                    # dry run
  ./crazyflie-env/bin/python accuracy_test.py --fly                 # 2.1 Brushless
  ./crazyflie-env/bin/python accuracy_test.py --fly --no-brushless  # regular 2.1
"""
import argparse
import csv
import json
import math
import os
import sys
import threading
import time

from cflib.crazyflie.log import LogConfig

import cf_common

HOLD_S = 2.0      # time to hover at each waypoint
MEASURE_S = 1.5   # last part of the hold used to measure error
MAX_SIDE_M = 1.5  # refuse squares larger than this
MAX_HEIGHT_M = 1.5
LINK_TIMEOUT_S = 1.0  # no data for this long = radio link lost


def plan(side, height):
    return [(side, 0.0, height), (side, side, height),
            (0.0, side, height), (0.0, 0.0, height)]


class PositionLog:
    def __init__(self, scf):
        self.samples = []  # (t, x, y, z, yaw)
        self._lock = threading.Lock()
        self.cfg = LogConfig(name='pos', period_in_ms=50)
        for v in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z', 'stateEstimate.yaw'):
            self.cfg.add_variable(v, 'float')
        self.cfg.add_variable('motion.squal', 'uint8_t')  # Flow deck surface quality, 0-255
        scf.cf.log.add_config(self.cfg)
        self.cfg.data_received_cb.add_callback(self._cb)

    def _cb(self, ts, data, _):
        with self._lock:
            self.samples.append((time.time(), data['stateEstimate.x'], data['stateEstimate.y'],
                                 data['stateEstimate.z'], data['stateEstimate.yaw'],
                                 data['motion.squal']))

    def mean_since(self, t0):
        with self._lock:
            pts = [s for s in self.samples if s[0] >= t0]
        if not pts:
            return None
        n = len(pts)
        return tuple(sum(p[i] for p in pts) / n for i in (1, 2, 3))

    def save(self, path):
        with self._lock, open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time', 'x', 'y', 'z', 'yaw', 'squal'])
            w.writerows(self.samples)


class LinkLost(Exception):
    pass


def wait(log, seconds):
    """Sleep, but stop at once if position data stops arriving (radio link lost)."""
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(0.05)
        if log.samples and time.time() - log.samples[-1][0] > LINK_TIMEOUT_S:
            raise LinkLost()


def fly(scf, waypoints, height, velocity, brushless):
    hl = scf.cf.high_level_commander
    log = PositionLog(scf)
    log.cfg.start()
    results = []
    try:
        print(f'Taking off to {height} m ...')
        t_to = time.time()
        cf_common.takeoff(scf, brushless, height, 2.0,
                          lambda: log.samples[-1][3] if log.samples else 0.0, lambda: wait(log, 0.01))
        wait(log, max(0.0, 3.0 - (time.time() - t_to)))

        prev = (0.0, 0.0, height)
        for i, (x, y, z) in enumerate(waypoints, 1):
            dist = math.dist(prev, (x, y, z))
            dur = max(1.0, dist / velocity)
            print(f'[{i}/{len(waypoints)}] -> ({x:.2f}, {y:.2f}, {z:.2f})  {dur:.1f}s')
            hl.go_to(x, y, z, 0.0, dur)
            wait(log, dur + HOLD_S - MEASURE_S)
            t0 = time.time()
            wait(log, MEASURE_S)
            est = log.mean_since(t0)
            err = math.dist(est, (x, y, z)) if est else float('nan')
            results.append(((x, y, z), est, err))
            prev = (x, y, z)
    except KeyboardInterrupt:
        print('\nInterrupted - landing now.')
    except cf_common.TakeoffFailed as e:
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        print('\n!!! RADIO LINK LOST - no data for 1 s. Trying to send LAND repeatedly.\n'
              '!!! If it keeps hovering: move the Crazyradio closer / use a USB extension, '
              'or catch it and turn it off.')
    finally:
        for _ in range(5):  # repeat in case the link is flaky
            try:
                hl.land(0.0, 2.0)
            except Exception:
                pass
            time.sleep(0.5)
        hl.stop()
        if brushless:
            scf.cf.supervisor.send_arming_request(False)
        log.cfg.stop()
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), time.strftime('flight_log_%Y%m%d_%H%M%S.csv'))
        log.save(path)
        print(f'Position log saved to {path}')
        fly.last_path = path
        sq = [s[5] for s in log.samples if s[3] > 0.2]  # only while airborne
        if sq:
            print(f'Flow surface quality (squal) in air: mean {sum(sq) / len(sq):.0f}, '
                  f'min {min(sq)} (higher is better; under ~30 means the floor is hard to track)')
    return results


GAIN_GROUPS = {'pos_gain': ('posCtlPid.xKp', 'posCtlPid.yKp'),
               'vel_gain': ('velCtlPid.vxKp', 'velCtlPid.vyKp')}


def apply_gains(scf, args):
    """Change controller settings for this flight only. Returns {name: (old, new)}."""
    p = scf.cf.param
    changes = {}
    for opt, names in GAIN_GROUPS.items():
        scale = getattr(args, opt)
        if scale != 1.0:
            for n in names:
                old = float(p.get_value(n))
                changes[n] = (old, round(old * scale, 4))
    for item in args.set or []:
        n, v = item.split('=')
        changes[n] = (float(p.get_value(n)), float(v))
    for n, (old, new) in changes.items():
        p.set_value(n, str(new))
    time.sleep(0.3)
    for n, (old, new) in changes.items():
        now = float(p.get_value(n))
        print(f'  {n}: {old:g} -> {now:g}')
    return changes


def restore_gains(scf, changes):
    for n, (old, _) in changes.items():
        scf.cf.param.set_value(n, str(old))
    time.sleep(0.5)  # let the radio send them before the link closes
    for n, (old, _) in changes.items():
        if abs(float(scf.cf.param.get_value(n)) - old) > 1e-6:
            print(f'  WARNING: {n} not restored - power-cycle the drone before the next flight')


def current_gains(scf):
    names = [n for g in GAIN_GROUPS.values() for n in g]
    return {n: float(scf.cf.param.get_value(n)) for n in names}


def save_summary(path, args, gains, results):
    out = os.path.splitext(path)[0] + '.json'
    errs = [r[2] for r in results if not math.isnan(r[2])]
    with open(out, 'w') as f:
        json.dump({'label': args.label, 'side': args.side, 'height': args.height,
                   'velocity': args.velocity, 'gains': gains,
                   'corner_errors_cm': [round(e * 100, 2) for e in errs],
                   'measured_landing_cm': None}, f, indent=2)
    print(f'Summary saved to {out}')


def report(results):
    if not results:
        return
    print('\nWaypoint              Estimated position        Error')
    for (tx, ty, tz), est, err in results:
        e = f'({est[0]:+.3f}, {est[1]:+.3f}, {est[2]:+.3f})' if est else 'n/a'
        print(f'({tx:+.2f}, {ty:+.2f}, {tz:+.2f})   {e}   {err*100:5.1f} cm')
    errs = [r[2] for r in results if not math.isnan(r[2])]
    if errs:
        print(f'\nMean error {sum(errs)/len(errs)*100:.1f} cm, max {max(errs)*100:.1f} cm '
              '(vs. the drone\'s own estimate - check real drift with a tape measure)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fly', action='store_true', help='actually fly (default: dry run)')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True,
                    help='arm motors for Crazyflie 2.1 Brushless (default on; --no-brushless for 2.1)')
    ap.add_argument('--uri', help='Crazyflie URI (default: scan)')
    ap.add_argument('--side', type=float, default=0.5, help='square side in m (default 0.5)')
    ap.add_argument('--height', type=float, default=0.5, help='flight height in m (default 0.5)')
    ap.add_argument('--velocity', type=float, default=0.2, help='m/s (default 0.2)')
    ap.add_argument('--pos-gain', type=float, default=1.0,
                    help='scale the x/y position P gains for this flight (e.g. 0.8 = 20%% softer)')
    ap.add_argument('--vel-gain', type=float, default=1.0,
                    help='scale the x/y velocity P gains for this flight (e.g. 0.8 = 20%% softer)')
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE',
                    help='set any parameter for this flight, e.g. --set velCtlPid.vxKd=0.5 (repeatable)')
    ap.add_argument('--label', default='', help='a note saved with the results, e.g. "vel 0.8"')
    args = ap.parse_args()

    for g in (args.pos_gain, args.vel_gain):
        if not 0.3 <= g <= 1.5:
            sys.exit('Gain scales must be between 0.3 and 1.5 - change them in small steps.')
    if not 0 < args.side <= MAX_SIDE_M or not 0.2 <= args.height <= MAX_HEIGHT_M:
        sys.exit(f'Side must be 0-{MAX_SIDE_M} m and height 0.2-{MAX_HEIGHT_M} m.')

    wps = plan(args.side, args.height)
    print(f'Plan: take off to {args.height} m, square {args.side} m per side at '
          f'{args.velocity} m/s, hold {HOLD_S}s per corner, land.')
    print('Needs a clear area of at least '
          f'{args.side + 1:.1f} x {args.side + 1:.1f} m with a textured, well-lit floor.')
    for i, w in enumerate(wps, 1):
        print(f'  {i}. x={w[0]:+.2f}  y={w[1]:+.2f}  z={w[2]:.2f}')
    if not args.fly:
        print('\nDry run only. Add --fly to take off.')
        return

    cf_common.init()
    uri = args.uri or cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'\nConnecting to {uri} ...')
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems:
            sys.exit('NOT READY: ' + '; '.join(problems))
        print('Controller settings for this flight:')
        changes = apply_gains(scf, args)
        if not changes:
            print('  (defaults)')
        gains = current_gains(scf)
        try:
            results = fly(scf, wps, args.height, args.velocity, args.brushless)
        finally:
            restore_gains(scf, changes)
        report(results)
        save_summary(fly.last_path, args, gains, results)


if __name__ == '__main__':
    main()
