"""Takeoff wobble test: take off to 0.5 m, hover 5 s, land - and measure the wobble.

Today's logs showed the position estimate jumping ~25 cm backwards in the first
0.3 s, while the drone is still on the floor and the motors spin up. The controller
then "corrects" that, which is the lurch you see. This test compares fixes:

  --mode normal     what we do now (baseline)
  --mode flowoff    ignore the Flow deck until the drone is 8 cm up, then use it
  --mode fast       climb faster (1 s instead of 2 s) to get through the low zone quickly

  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/takeoff_test.py --mode normal
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/takeoff_test.py --mode flowoff
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/takeoff_test.py --mode fast
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/takeoff_test.py --report

Ctrl+C lands. Power-cycle and place the drone on the start mark before each run.
"""
import argparse
import csv
import json
import os
import sys
import threading
import time

import numpy as np
from cflib.crazyflie.log import LogConfig

import cf_common
from accuracy_test import LinkLost

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'takeoff_results.json')
HEIGHT = 0.5
FLOW_ON_Z = 0.08


class Log:
    def __init__(self, scf):
        self.rows, self.lock = [], threading.Lock()
        self.cfg = LogConfig(name='to', period_in_ms=20)
        for v in ('stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
                  'stabilizer.pitch', 'stabilizer.roll'):
            self.cfg.add_variable(v, 'float')
        self.cfg.add_variable('motion.deltaX', 'int16_t')
        self.cfg.add_variable('motion.deltaY', 'int16_t')
        scf.cf.log.add_config(self.cfg)
        self.cfg.data_received_cb.add_callback(self.cb)

    def cb(self, ts, d, _):
        with self.lock:
            self.rows.append((time.time(), d['stateEstimate.x'], d['stateEstimate.y'], d['stateEstimate.z'],
                              d['stabilizer.pitch'], d['stabilizer.roll'], d['motion.deltaX'], d['motion.deltaY']))

    def z(self):
        with self.lock:
            return self.rows[-1][3] if self.rows else 0.0

    def check(self):
        if self.rows and time.time() - self.rows[-1][0] > 1.0:
            raise LinkLost()


def wait(log, s):
    end = time.time() + s
    while time.time() < end:
        time.sleep(0.02)
        log.check()


def metrics(rows, t_cmd):
    a = np.array(rows)
    a = a[a[:, 0] >= t_cmd - 0.2]
    first3 = a[a[:, 0] < t_cmd + 3.0]
    hover = a[(a[:, 0] >= t_cmd + 3.0) & (a[:, 0] < t_cmd + 8.0)]
    dist = np.hypot(first3[:, 1], first3[:, 2])
    return {
        'takeoff_swing_cm': round(float(dist.max() * 100), 1),
        'takeoff_tilt_deg': round(float(np.abs(first3[:, 4:6]).max()), 1),
        'hover_swing_cm': round(float(np.hypot(hover[:, 1] - hover[:, 1].mean(),
                                               hover[:, 2] - hover[:, 2].mean()).max() * 100), 1) if len(hover) else None,
    }


def report():
    res = json.load(open(RESULTS)) if os.path.exists(RESULTS) else []
    if not res:
        print('No takeoff runs yet.'); return
    print(f'\n{"time":<18}{"mode":<10}{"takeoff swing":>15}{"max tilt":>10}{"hover swing":>13}{"you saw":>10}')
    for r in res:
        print(f'{r["time"]:<18}{r["mode"]:<10}{r["takeoff_swing_cm"]:>12.1f} cm{r["takeoff_tilt_deg"]:>7.1f} deg'
              f'{(r["hover_swing_cm"] or float("nan")):>10.1f} cm{(r.get("visual") or "-"):>10}')
    print('\nTakeoff swing = furthest the drone (thinks it) moved sideways in the first 3 s. Lower is better.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['normal', 'flowoff', 'fast'])
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if args.report:
        report(); return
    if not args.mode:
        sys.exit('Choose --mode normal, flowoff or fast (or --report).')

    cf_common.init()
    uri = cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'Takeoff test, mode: {args.mode}. Connecting to {uri} ...')
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems:
            sys.exit('NOT READY: ' + '; '.join(problems))
        p = scf.cf.param
        old_vx, old_vy = float(p.get_value('velCtlPid.vxKp')), float(p.get_value('velCtlPid.vyKp'))
        p.set_value('velCtlPid.vxKp', str(old_vx * args.vel_gain))
        p.set_value('velCtlPid.vyKp', str(old_vy * args.vel_gain))
        hl = scf.cf.high_level_commander
        log = Log(scf)
        log.cfg.start()
        time.sleep(0.5)
        t_cmd = None
        try:
            if args.mode == 'flowoff':
                p.set_value('motion.disable', '1')
                time.sleep(0.2)
            cf_common.arm(scf, args.brushless)
            print('Taking off ...')
            t_cmd = time.time()
            hl.takeoff(HEIGHT, 1.0 if args.mode == 'fast' else 2.0)
            if args.mode == 'flowoff':
                end = time.time() + 3.0
                while log.z() < FLOW_ON_Z and time.time() < end:
                    time.sleep(0.01)
                    log.check()
                p.set_value('motion.disable', '0')
                print(f'  Flow deck back on at {log.z()*100:.0f} cm')
            wait(log, 8.0 - (time.time() - t_cmd))
            print('Landing ...')
        except KeyboardInterrupt:
            print('\nInterrupted - landing now.')
        except LinkLost:
            print('\n!!! RADIO LINK LOST - sending LAND repeatedly. If it keeps hovering, catch it and switch it off.')
        finally:
            try:
                p.set_value('motion.disable', '0')
            except Exception:
                pass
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
                p.set_value('velCtlPid.vxKp', str(old_vx))
                p.set_value('velCtlPid.vyKp', str(old_vy))
                time.sleep(0.5)
            except Exception:
                pass
        stamp = time.strftime('%Y%m%d_%H%M%S')
        with open(os.path.join(HERE, f'takeoff_log_{stamp}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time', 'x', 'y', 'z', 'pitch', 'roll', 'flow_dx', 'flow_dy'])
            w.writerows(log.rows)

    if t_cmd is None or len(log.rows) < 50:
        print('Not enough data to score this run.'); return
    m = metrics(log.rows, t_cmd)
    try:
        v = input('\nHow did the takeoff look? 1 = smooth, 2 = small wobble, 3 = big wobble (Enter = skip): ').strip()
    except EOFError:
        v = ''
    m.update({'time': time.strftime('%Y-%m-%d %H:%M'), 'mode': args.mode,
              'visual': {'1': 'smooth', '2': 'small', '3': 'big'}.get(v)})
    res = json.load(open(RESULTS)) if os.path.exists(RESULTS) else []
    res.append(m)
    json.dump(res, open(RESULTS, 'w'), indent=2)
    report()


if __name__ == '__main__':
    main()
