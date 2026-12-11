"""Drift test: compare where the drone THINKS it is with where it REALLY is.

Each run is one short flight that follows the square up to one corner and lands there:
  --corner 1   start -> corner 1, land
  --corner 2   start -> 1 -> 2, land
  --corner 3   start -> 1 -> 2 -> 3, land
  --corner 4   the full square back to the start, land
The drone's estimate is read while it hovers over the corner (the Flow deck can't
track once it is on the floor), then it lands straight down. You measure where it
landed and type it in. Power-cycle the drone between runs.

  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/drift_test.py --corner 1 --fly
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/drift_test.py --report     # all runs so far

How to measure: from the START mark to the centre of the drone.
  forward along the arrow, then sideways with R/L, in cm: "57 3R" = 57 forward, 3 right.
Ctrl+C lands immediately.
"""
import argparse
import json
import math
import os
import sys
import time

import cf_common
from accuracy_test import (PositionLog, LinkLost, wait, apply_gains, restore_gains,
                           current_gains)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'drift_results.json')
SETTLE_S = 4.0     # hover after takeoff before moving (corner 1 was always worst)
HOLD_S = 3.0       # hover at each corner
MEASURE_S = 2.0    # last part of the final hold used for the estimate


def ask_real(target):
    while True:
        try:
            s = input(f'\nMeasure the drone from the start mark (target {target[0]*100:.0f} forward, '
                      f'{target[1]*100:.0f} left).\nType forward, then sideways with R or L, in cm, '
                      'e.g. "57 3R" = 57 forward, 3 right (Enter alone = skip): ').strip()
        except EOFError:
            return None
        if not s:
            return None
        try:
            fwd, side = s.replace(',', ' ').upper().split()
            if side[-1] in 'RL':
                left = float(side[:-1]) * (-1 if side[-1] == 'R' else 1)
            else:
                left = float(side)  # plain number = left, negative = right
            print(f'  -> recorded {float(fwd):g} cm forward, {abs(left):g} cm '
                  f'{"right" if left < 0 else "left"}')
            return float(fwd), left
        except ValueError:
            print('Please type e.g. "57 3R" (57 forward, 3 right) or "50 2L"')


def fly_to_corner(scf, args, corners):
    hl = scf.cf.high_level_commander
    log = PositionLog(scf)
    log.cfg.start()
    est = None
    try:
        print('Taking off ...')
        t_to = time.time()
        cf_common.takeoff(scf, args.brushless, args.height, 2.0,
                          lambda: log.samples[-1][3] if log.samples else 0.0, lambda: wait(log, 0.01))
        wait(log, max(0.0, 2.0 + SETTLE_S - (time.time() - t_to)))
        prev = (0.0, 0.0)
        for i, (x, y) in enumerate(corners, 1):
            dur = max(1.0, math.dist(prev, (x, y)) / args.velocity)
            print(f'  -> corner {i}: {x*100:.0f} forward, {y*100:.0f} left')
            hl.go_to(x, y, args.height, 0.0, dur)
            wait(log, dur + HOLD_S - (MEASURE_S if i == len(corners) else 0))
            prev = (x, y)
        t0 = time.time()
        wait(log, MEASURE_S)
        est = log.mean_since(t0)
        print(f'Drone thinks it is at {est[0]*100:.1f} forward, {est[1]*100:.1f} left. Landing straight down ...')
    except KeyboardInterrupt:
        print('\nInterrupted - landing now.')
    except cf_common.TakeoffFailed as e:
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        print('\n!!! RADIO LINK LOST - sending LAND repeatedly. If it keeps hovering, catch it and switch it off.')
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
                scf.cf.supervisor.send_arming_request(False)
            log.cfg.stop()
        except Exception:
            pass
        stamp = time.strftime('%Y%m%d_%H%M%S')
        log.save(os.path.join(HERE, f'drift_log_{stamp}.csv'))
    return est


def load():
    return json.load(open(RESULTS)) if os.path.exists(RESULTS) else []


def report(runs):
    if not runs:
        print('No drift runs yet.'); return
    print('\nRun               Corner  Target (fwd,left)  Drone thinks     Really is        Real error  Estimate off')
    for r in runs:
        t, e, m = r['target_cm'], r['estimate_cm'], r['real_cm']
        line = (f'{r["time"]:<18}{r["corner"]:^6}  ({t[0]:4.0f}, {t[1]:4.0f})       '
                f'({e[0]:5.1f}, {e[1]:5.1f})   ')
        line += (f'({m[0]:5.1f}, {m[1]:5.1f})   {math.dist(m, t):6.1f} cm   {math.dist(m, e):6.1f} cm'
                 if m else 'not measured')
        print(line)
    meas = [r for r in runs if r['real_cm']]
    if meas:
        print('\nReal error   = distance from the tape mark (what we care about).')
        print('Estimate off = how wrong the drone\'s own position estimate is (Flow deck drift).')
        far = [r for r in meas if math.hypot(*r['estimate_cm']) > 20]
        if far:
            ratios = [math.hypot(*r['real_cm']) / math.hypot(*r['estimate_cm']) for r in far]
            print('Distance scale (real / estimated distance from start): '
                  + ', '.join(f'{v:.2f}' for v in ratios)
                  + '   (1.00 = perfect, 1.10 = flies 10% too far)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corner', type=int, choices=[1, 2, 3, 4], help='which corner to land at')
    ap.add_argument('--fly', action='store_true')
    ap.add_argument('--report', action='store_true', help='show all runs so far and exit')
    ap.add_argument('--side', type=float, default=0.5)
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--velocity', type=float, default=0.2)
    ap.add_argument('--vel-gain', type=float, default=0.8, help='default 0.8 (best from tuning)')
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.report:
        report(load()); return
    if not args.corner:
        sys.exit('Say which corner to land at, e.g. --corner 1 (or --report).')
    if not 0 < args.side <= 1.5 or not 0.2 <= args.height <= 1.5:
        sys.exit('Side must be 0-1.5 m and height 0.2-1.5 m.')

    s = args.side
    square = [(s, 0.0), (s, s), (0.0, s), (0.0, 0.0)]
    corners = square[:args.corner]
    target = corners[-1]
    print(f'Drift run: follow the {s} m square to corner {args.corner} '
          f'({target[0]*100:.0f} forward, {target[1]*100:.0f} left) at {args.height} m, then land there.')
    if not args.fly:
        print('Dry run only. Add --fly to take off.'); return

    cf_common.init()
    uri = cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'\nConnecting to {uri} ...')
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems:
            sys.exit('NOT READY: ' + '; '.join(problems))
        print('Controller settings:')
        changes = apply_gains(scf, args)
        gains = current_gains(scf)
        try:
            est = fly_to_corner(scf, args, corners)
        finally:
            try:
                restore_gains(scf, changes)
            except Exception:
                pass
    # radio link is closed now - measuring can take as long as you like
    if est is None:
        print('No estimate recorded (flight stopped early) - nothing saved.'); return
    real = ask_real(target)
    runs = load()
    runs.append({'time': time.strftime('%Y-%m-%d %H:%M'), 'corner': args.corner,
                 'target_cm': [target[0] * 100, target[1] * 100],
                 'estimate_cm': [round(est[0] * 100, 1), round(est[1] * 100, 1)],
                 'real_cm': list(real) if real else None,
                 'height': args.height, 'velocity': args.velocity, 'gains': gains})
    json.dump(runs, open(RESULTS, 'w'), indent=2)
    report(runs)
    print(f'\nSaved to {RESULTS}. Power-cycle the drone and put it on the start mark before the next run.')


if __name__ == '__main__':
    main()
