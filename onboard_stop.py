"""Onboard see-and-stop: the AI deck GAP8 measures image expansion (EdgeFlow) and the drone's own
STM32 app ("lookstop") decides when to stop. The laptop only starts the flight and logs.
The Mac does NOT need to be on the AI deck Wi-Fi.

Needs the two onboard programs flashed once (see the steps in onboard_vs_laptop.md / chat):
  AI deck GAP8:  aideck/aideck_gap8_edgeflow_stop.bin
  Drone STM32:   firmware/cf21bl_lookstop.bin

1) Bench test - motors off. Start on the floor, then carry the drone slowly toward an object:
     ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/onboard_stop.py
   Shows the distance the DRONE computes, frame rate, and timing. Ends when you hold still 2 s.
2) Fly:
     ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/onboard_stop.py --fly --object 180

--object = tape distance to the object; ONLY used for the safety backstop (path ends 40 cm short).
Results: onboard_stop_<time>.json (all drone readings + timing for the latency report).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

from cflib.crazyflie.log import LogConfig

import cf_common
import look_and_stop as LS

HERE = os.path.dirname(os.path.abspath(__file__))
ONBOARD_LEAD_S = 0.7     # onboard median-of-5 rule; tuned on the 2026-12-10 gate flight (look_and_stop uses 1.2)


class EfLog:
    """Logs what the drone's lookstop app sees (two log blocks, they have a 26-byte limit)."""

    def __init__(self, scf):
        self.rows, self.timing, self.rows_lr, self.rows_s, self.lock = [], [], [], [], threading.Lock()
        a = LogConfig(name='ef_a', period_in_ms=50)
        for n, t in (('ef.dist', 'float'), ('ef.div', 'float'), ('ef.vx', 'float'), ('ef.close', 'uint8_t'),
                     ('ef.stop', 'uint8_t'), ('ef.ok', 'uint8_t'), ('ef.frame', 'uint32_t'), ('stateEstimate.x', 'float')):
            a.add_variable(n, t)
        b = LogConfig(name='ef_b', period_in_ms=100)
        for n in ('ef.ageus', 'ef.capus', 'ef.procus', 'ef.gapus', 'ef.rx2cmd', 'ef.rxcnt'):
            b.add_variable(n, 'uint32_t')
        cfgs = [a, b]
        try:                                   # left/right halves (lookstop with v2 messages)
            scf.cf.log.toc.get_element_by_complete_name('ef.distl')
            c = LogConfig(name='ef_c', period_in_ms=50)
            for n, t in (('ef.distl', 'float'), ('ef.distr', 'float'), ('ef.frame', 'uint32_t')):
                c.add_variable(n, t)
            c.data_received_cb.add_callback(self._c)
            cfgs.append(c)
        except Exception:
            pass
        try:                                   # 7 slices across the picture (lookstop with v3 messages)
            scf.cf.log.toc.get_element_by_complete_name('ef.s0')
            dd = LogConfig(name='ef_d', period_in_ms=50)
            for i in range(7):
                dd.add_variable(f'ef.s{i}', 'int16_t')
            dd.add_variable('ef.frame', 'uint32_t')
            dd.data_received_cb.add_callback(self._d)
            cfgs.append(dd)
        except Exception:
            pass
        self.cfgs = tuple(cfgs)
        for c in self.cfgs:
            scf.cf.log.add_config(c)
        a.data_received_cb.add_callback(self._a)
        b.data_received_cb.add_callback(self._b)

    def _d(self, ts, d, _):
        with self.lock:
            self.rows_s.append((time.time(), d['ef.frame'], [d[f'ef.s{i}'] for i in range(7)]))

    def _c(self, ts, d, _):
        with self.lock:
            self.rows_lr.append((time.time(), d['ef.frame'], d['ef.distl'], d['ef.distr']))

    def _a(self, ts, d, _):
        with self.lock:
            self.rows.append((time.time(), d['ef.dist'], d['ef.div'], d['ef.vx'], d['ef.close'], d['ef.stop'],
                              d['ef.ok'], d['ef.frame'], d['stateEstimate.x']))

    def _b(self, ts, d, _):
        with self.lock:
            self.timing.append((time.time(), d['ef.ageus'], d['ef.capus'], d['ef.procus'], d['ef.gapus'],
                                d['ef.rx2cmd'], d['ef.rxcnt']))

    def start(self):
        for c in self.cfgs:
            c.start()

    def stop(self):
        for c in self.cfgs:
            try:
                c.stop()
            except Exception:
                pass

    def last(self):
        with self.lock:
            return self.rows[-1] if self.rows else None


def set_enable(scf, enable):
    """Only switch the onboard stop on/off (one radio message - used mid-flight)."""
    scf.cf.param.set_value('lookstop.enable', '1' if enable else '0')


def set_params(scf, args, enable):
    p = scf.cf.param
    for n, v in (('stopcm', args.stop), ('lead', args.lead), ('confirm', LS.CONFIRM),
                 ('minspd', LS.MIN_SPEED), ('fscale', args.flow_scale)):
        p.set_value(f'lookstop.{n}', str(v))
    p.set_value('lookstop.enable', '1' if enable else '0')


def check_onboard(scf, ef):
    """Make sure the lookstop app is on the drone and the AI deck is sending EdgeFlow."""
    try:
        scf.cf.param.get_value('lookstop.enable')
    except Exception:
        sys.exit('The drone does not have the lookstop app - flash firmware/cf21bl_lookstop.bin first.')
    # the AI deck needs ~5-10 s after power-on (camera + 8-core cluster start): wait up to 15 s
    end = time.time() + 15
    while True:
        time.sleep(1.0)
        t = ef.timing
        if len(t) >= 5 and t[-1][6] - t[-5][6] >= 2:
            break
        if time.time() > end:
            sys.exit('No EdgeFlow messages from the AI deck after 15 s - flash aideck/aideck_gap8_edgeflow_stop.bin '
                     '(and restart the drone).')
        print('  waiting for the AI deck to start ...', flush=True)
    t = [r for r in ef.timing if r[0] >= ef.timing[-1][0] - 2.0]
    fps = (t[-1][6] - t[0][6]) / max(1e-3, t[-1][0] - t[0][0])
    print(f'Onboard vision running: {fps:.1f} frames/s from the AI deck.')
    return fps


def timing_summary(ef):
    t = [r for r in ef.timing if r[4] > 0]
    if not t:
        return {}
    med = lambda i: statistics.median(r[i] for r in t)
    s = {'frames_per_s': round(1e6 / med(4), 1), 'capture_us': med(2), 'edgeflow_us': med(3),
         'capture_to_send_us': med(1)}
    cmd = [r[5] for r in ef.timing if r[5] > 0]
    if cmd:
        s['receive_to_command_us'] = cmd[-1]
    return s


def bench(scf, ef, args):
    print('\nBench test (motors off): lift the drone to ~50 cm and carry it STRAIGHT toward the object at a slow')
    print('steady walk. Shown: what the DRONE computes onboard. Hold still 2 s to finish (or Ctrl-C).\n')
    x0 = None
    seen = -1
    try:
        while True:
            time.sleep(0.05)
            r = ef.last()
            if not r:
                continue
            t, dist, div, vx, close, stop, ok, frame, x = r
            if x0 is None:
                x0 = x
            if frame == seen:
                continue
            seen = frame
            real = f'   real {args.object - (x - x0) * 100 * args.flow_scale:5.0f} cm' if args.object else ''
            thr = args.stop + vx * 100 * args.lead
            if not ok:
                print(f'speed {vx*100:4.1f} cm/s   too little texture', flush=True)
            elif vx < LS.MIN_SPEED:
                print(f'speed {vx*100:4.1f} cm/s   (move a bit faster)', flush=True)
            else:
                flag = '  <-- drone would STOP here' if close else ''
                print(f'speed {vx*100:4.1f} cm/s   drone says {dist:5.0f} cm{real}   close {close}{flag}', flush=True)
            recent = [q for q in ef.rows if q[0] >= time.time() - 2.0]
            if x0 is not None and x - x0 > 0.5 and recent and max(q[8] for q in recent) - min(q[8] for q in recent) < 0.03:
                print('\nHeld still - test finished.')
                try:
                    subprocess.Popen(['afplay', '/System/Library/Sounds/Glass.aiff'])
                except Exception:
                    pass
                break
    except KeyboardInterrupt:
        pass


def fly(scf, ef, args, rec, timed):
    from accuracy_test import PositionLog, LinkLost, wait
    from trajectory_test import TRAJ_ID
    cf = scf.cf
    hl = cf.high_level_commander
    h = args.height
    log = PositionLog(scf)
    log.cfg.start()
    try:
        print(f'Taking off to {h} m ...')
        t_to = time.time()
        cf_common.takeoff(scf, args.brushless, h, 2.0, lambda: log.samples[-1][3] if log.samples else 0.0,
                          lambda: wait(log, 0.01))
        wait(log, max(0.0, 5.0 - (time.time() - t_to)))
        if log.samples[-1][3] < h - 0.15:
            raise cf_common.TakeoffFailed('did not reach flying height')
        hl.go_to(0.0, 0.0, h, 0.0, 1.5)
        wait(log, 2.0)
        t0 = time.time()
        wait(log, 1.5)
        oks = [r[6] for r in ef.rows if r[0] >= t0]
        if not oks or sum(oks) < len(oks) / 2:
            rec['result'] = 'too little texture ahead before starting'
            print('!! The AI deck finds too little texture ahead - landing.')
            return log
        set_params(scf, args, enable=True)
        print(f'Onboard stop ARMED. Flying forward at {args.speed} m/s (at most {args.max:.0f} cm) - the drone decides ...')
        t_move = time.time()
        rec['t_move'] = t_move
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        reason = None
        while reason is None:
            wait(log, 0.02)
            r = ef.last()
            if r and r[5] == 1:
                reason = 'ONBOARD: drone stopped itself (camera: object close)'
                rec['stop_dist_cm'] = round(r[1], 1)
            elif time.time() - t_move > timed[-1, 0] + 0.5:
                reason = f'reached the {args.max:.0f} cm limit WITHOUT the drone stopping'
        rec['result'] = reason
        print(f'{reason}. Drone said the object was {rec.get("stop_dist_cm", float("nan")):.0f} cm away.')
        wait(log, 3.5)
        est = log.mean_since(time.time() - 1.0)
        rec['hover_est_x_cm'] = round(est[0] * 100, 1)
    except KeyboardInterrupt:
        rec['result'] = 'stopped by you (Ctrl-C)'
        print('\nInterrupted - landing now.')
    except cf_common.TakeoffFailed as e:
        rec['result'] = f'takeoff failed: {e}'
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        rec['result'] = 'radio link lost'
        print('\n!!! RADIO LINK LOST - trying to land. (The onboard stop keeps working without the radio.)')
    finally:
        try:
            set_params(scf, args, enable=False)
        except Exception:
            pass
        print('Landing ...')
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
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fly', action='store_true')
    ap.add_argument('--object', type=float, default=None, help='tape distance drone front -> object, cm')
    ap.add_argument('--stop', type=float, default=60.0)
    ap.add_argument('--speed', type=float, default=0.2)
    ap.add_argument('--lead', type=float, default=ONBOARD_LEAD_S, help='start stopping this many s early (default 0.7)')
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--flow-scale', type=float, default=LS.FLOW_SCALE)
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if args.fly:
        if args.object is None:
            sys.exit('Measure the distance to the object and add --object <cm>.')
        args.max = (args.object - LS.BACKSTOP_CM) / args.flow_scale
        if not (args.stop + 40 <= args.max <= 260):
            sys.exit(f'Put the object between {args.stop + 40 + LS.BACKSTOP_CM:.0f} and 300 cm away.')

    cf_common.init()
    uri = cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'Connecting to {uri} ...')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    rec = {'time': stamp, 'mode': 'fly' if args.fly else 'bench', 'object_cm': args.object, 'stop_cm': args.stop,
           'speed': args.speed, 'height': args.height, 'flow_scale': args.flow_scale, 'lead_s': args.lead,
           'rule': 'median of last 5'}
    log = None
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems and (args.fly or not all('Battery' in p for p in problems)):
            sys.exit('NOT READY: ' + '; '.join(problems))
        ef = EfLog(scf)
        ef.start()
        try:
            rec['ai_deck_fps'] = round(check_onboard(scf, ef), 1)
            set_params(scf, args, enable=False)
            if not args.fly:
                bench(scf, ef, args)
            else:
                from accuracy_test import apply_gains, restore_gains
                from trajectory_test import fit_pieces, upload
                timed = LS.straight(args.max / 100, args.speed)
                pieces, _ = fit_pieces(timed)
                upload(scf.cf, pieces, args.height)
                changes = apply_gains(scf, args)
                try:
                    log = fly(scf, ef, args, rec, timed)
                finally:
                    try:
                        restore_gains(scf, changes)
                    except Exception:
                        pass
            time.sleep(0.3)
        finally:
            ef.stop()
    rec['timing'] = timing_summary(ef)
    t_move = rec.pop('t_move', 0)
    rec['ef_rows'] = [[round(r[0] - t_move, 3)] + [round(v, 4) if isinstance(v, float) else v for v in r[1:]] for r in ef.rows]
    rec['ef_timing'] = [[round(r[0] - t_move, 3)] + list(r[1:]) for r in ef.timing]
    rec['ef_lr'] = [[round(r[0] - t_move, 3), r[1], round(r[2], 1), round(r[3], 1)] for r in ef.rows_lr]
    rec['ef_slices'] = [[round(r[0] - t_move, 3), r[1]] + r[2] for r in ef.rows_s]
    if log:
        rec['flown'] = [[round(s[0] - t_move, 2), round(s[1], 4), round(s[2], 4), round(s[3], 4)] for s in log.samples]
    tm = rec['timing']
    if tm:
        print(f"\nOnboard timing: {tm['frames_per_s']} frames/s, capture {tm['capture_us']/1000:.0f} ms, "
              f"EdgeFlow {tm['edgeflow_us']/1000:.1f} ms, capture-done -> sent {tm['capture_to_send_us']/1000:.1f} ms"
              + (f", received -> stop command {tm['receive_to_command_us']/1000:.1f} ms" if 'receive_to_command_us' in tm else ''))
    if args.fly and log:
        try:
            ans = input('\nMeasure from the FRONT of the drone to the object with a tape, in cm (Enter to skip): ').strip()
            if ans:
                rec['real_cm'] = float(ans)
                print(f'You asked for {args.stop:.0f} cm; it stopped {float(ans) - args.stop:+.0f} cm off.')
        except (ValueError, EOFError):
            pass
    out = os.path.join(HERE, f'onboard_stop_{stamp}.json')
    json.dump(rec, open(out, 'w'), indent=0)
    print(f'Result: {rec.get("result", "bench test")}. Saved {out}')


if __name__ == '__main__':
    main()
