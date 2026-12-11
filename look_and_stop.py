"""Look and stop: fly straight ahead and stop in front of ANY object, using only the AI deck camera.

How: as the drone flies forward, an object ahead grows in the picture. The growth rate
(divergence) = speed / distance. The Flow deck gives the speed, so distance = speed / growth.
No marker needed - but the object must:
  * have texture or edges (a patterned box, a bookshelf, a chair back, a poster, a laptop screen
    showing a photo). A plain white wall gives nothing to track - the drone then stops anyway
    ("can't see texture") as a safety rule.
  * reach up to the drone's flying height (~50 cm) - the floor part of the picture is ignored.

Set up: object about 1.8 m straight in front of the drone, clear floor between them. Measure the
distance from the drone's front to the object with a tape and pass it as --object (cm).
1) Bench test - motors stay off. Start with the drone on the floor; when it says so, lift it to ~50 cm
   and carry it slowly and straight toward the object. It shows the distance it would compute in
   flight (camera growth x Flow-deck speed) and where it would stop:
     ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/look_and_stop.py
2) Fly:
     ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/look_and_stop.py --fly --object 180

Safety backstop: it never flies closer than 40 cm to where you said the object is, even if the
camera misses it (the result then says so). Q in the video window or Ctrl-C = land now.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import see_and_stop as S

HERE = os.path.dirname(os.path.abspath(__file__))
WATCHER = os.path.join(HERE, 'aideck', 'looming_watch.py')
MIN_SPEED = 0.08     # m/s - below this the growth is too small to judge distance
FLOW_SCALE = 0.94    # real distance / Flow-deck distance. Tape-measured 2026-12-09: 0.94, 0.93, 0.82, 0.80 -
                     # it varies. 0.94 is the SAFE choice: the 40 cm backstop holds for all of them (a lower
                     # value would let the drone fly closer than 40 cm on a 0.93 day). Change with --flow-scale.
BACKSTOP_CM = 40     # the straight path ends this far short of the object
RAMP_S = 1.5         # speed-up / slow-down time of the straight path
LEAD_S = 1.2         # start stopping this many seconds early: camera delay + 5 confirming readings + braking
CONFIRM = 5          # consecutive close readings needed to stop (filters the noisy early readings)
NO_TEXTURE_S = 1.0   # nothing trackable for this long while moving = stop (could be a blank wall)


class Looming(S.Vision):
    """Runs looming_watch.py and keeps its growth-rate readings."""

    def __init__(self, args):
        import subprocess
        import threading
        self.p = subprocess.Popen([S.AIDECK_PY, WATCHER, '--host', args.host], stdout=subprocess.PIPE,
                                  text=True, bufsize=1, cwd=os.path.dirname(WATCHER))
        self.frame_t = None
        self.seen = None
        self.last_ok = None
        self.history = []            # (time, div or None, n points)
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            now = time.time()
            with self.lock:
                self.frame_t = now
                if d['ok']:
                    self.last_ok = now
                self.history.append((now, d.get('div') if d['ok'] else None, d.get('n', 0)))

    def recent(self, k):
        """Last k readings (time, div or None)."""
        with self.lock:
            return [(t, dv) for t, dv, _ in self.history[-k:]]


def speed_over(log, t0, t1):
    """Forward speed (m/s) from the Flow-deck position estimate between t0 and t1."""
    pts = [s for s in log.samples if t0 - 0.05 <= s[0] <= t1 + 0.05]
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.1:
        return None
    return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])


def bench(vision, args, log):
    """Carry the drone by hand: distance from camera growth x Flow-deck speed, exactly as in flight."""
    print('\nBench test: lift the drone to ~50 cm, camera facing the object, and carry it STRAIGHT toward')
    print('the object without turning it, at a slow steady walk. Shows the distance the drone would')
    print('compute in flight (needs >= 8 cm/s).')
    print('To finish: after carrying it at least 50 cm, HOLD IT STILL for 2 s - it ends by itself with a')
    print('sound (Ctrl-C also works). Then measure from the drone front to the object.\n')
    if args.object:
        print(f'Start point: {args.object:.0f} cm from the object (the "real" column = that minus how far the')
        print('Flow deck says you carried it).\n')
    seen_t = 0
    x0 = log.samples[-1][1] if log.samples else 0.0
    rows = []
    try:
        while vision.p.poll() is None:
            time.sleep(0.05)
            now = time.time()
            if log.samples and log.samples[-1][1] - x0 > 0.5:
                still = speed_over(log, now - 2.0, now)
                recent = [s[1] for s in log.samples if s[0] >= now - 2.0]
                if still is not None and recent and max(recent) - min(recent) < 0.03:
                    print('\nHeld still - test finished.')
                    try:
                        subprocess.Popen(['afplay', '/System/Library/Sounds/Glass.aiff'])
                    except Exception:
                        print('\a')
                    break
            if log.samples and time.time() - log.samples[-1][0] > 1.0:
                print('NO DATA FROM THE DRONE (radio)'); time.sleep(1); continue
            if not vision.alive(2.0):
                print('NO VIDEO'); time.sleep(1); continue
            last = vision.recent(1)
            if not last or last[0][0] <= seen_t:
                continue
            t_img, dv = last[0]
            seen_t = t_img
            v = speed_over(log, t_img - 0.3, t_img)
            v = v * args.flow_scale if v is not None else None
            h = log.samples[-1][3] * 100 if log.samples else 0
            sp = f'speed {v*100:4.1f} cm/s' if v is not None else 'speed  ?'
            if dv is None:
                print(f'{sp}   too little texture to track', flush=True)
            elif v is None or v < MIN_SPEED:
                print(f'{sp}   (move a bit faster toward the object)', flush=True)
            elif dv <= 1e-3:
                print(f'{sp}   nothing getting closer', flush=True)
            else:
                d = v / dv * 100
                flag = '  <-- would STOP here' if d <= args.stop + v * 100 * LEAD_S else ''
                x = log.samples[-1][1] - x0
                real = f'   real {args.object - x*100*args.flow_scale:5.0f} cm' if args.object else ''
                print(f'{sp}   camera says {d:5.0f} cm{real}   (height {h:.0f} cm){flag}', flush=True)
                rows.append([round(t_img, 3), round(x, 4), round(v, 3), round(dv, 4), round(d, 1)])
    except KeyboardInterrupt:
        pass
    out = os.path.join(HERE, time.strftime('look_bench_%Y%m%d_%H%M%S.json'))
    json.dump({'start_object_cm': args.object, 'rows_t_x_speed_div_cameracm': rows}, open(out, 'w'), indent=0)
    if args.object and log.samples:
        print(f'Drone\'s own estimate of where you stopped (Flow deck x {args.flow_scale}): '
              f'{args.object - (log.samples[-1][1] - x0) * 100 * args.flow_scale:.0f} cm '
              'from the object. Now measure it with the tape.')
    if args.object and rows:
        r = [(row[4], args.object - row[1] * 100 * args.flow_scale) for row in rows
             if args.object - row[1] * 100 * args.flow_scale < 130]
        if r:
            ratio = statistics.median(c / g for c, g in r)
            print(f'\nWithin 130 cm: camera / real = {ratio:.2f} (1.00 = perfect, from {len(r)} readings)')
    print(f'Saved {out}')


def straight(length, speed):
    """Time-stamped straight line forward: short smooth speed-up, CONSTANT speed, short slow-down
    (go_to slows down gradually the whole second half - too slow near the object to judge distance)."""
    import numpy as np
    v = min(speed, length / RAMP_S)
    t_total = 2 * RAMP_S + (length - v * RAMP_S) / v
    ts = np.arange(0, t_total + 0.025, 0.05)
    vt = np.where(ts < RAMP_S, v * 0.5 * (1 - np.cos(np.pi * ts / RAMP_S)),
         np.where(ts > t_total - RAMP_S, v * 0.5 * (1 - np.cos(np.pi * np.clip(t_total - ts, 0, None) / RAMP_S)), v))
    x = np.concatenate([[0], np.cumsum((vt[1:] + vt[:-1]) / 2 * 0.05)])
    x *= length / x[-1]
    return np.column_stack([ts, x, np.zeros_like(x)])


def fly(scf, vision, args, rec, timed):
    import cf_common
    from trajectory_test import TRAJ_ID
    from accuracy_test import PositionLog, LinkLost, wait
    cf = scf.cf
    hl = cf.high_level_commander
    h = args.height
    log = PositionLog(scf)
    log.cfg.start()

    def check():
        wait(log, 0.02)
        if not vision.alive():
            raise S.VisionLost('the video stopped')

    def pause(seconds):
        end = time.time() + seconds
        while time.time() < end:
            check()

    readings = []
    try:
        print(f'Taking off to {h} m ...')
        t_to = time.time()
        cf_common.takeoff(scf, args.brushless, h, 2.0,
                          lambda: log.samples[-1][3] if log.samples else 0.0, check)
        pause(max(0.0, 5.0 - (time.time() - t_to)))
        if log.samples[-1][3] < h - 0.15:
            raise cf_common.TakeoffFailed('did not reach flying height')
        hl.go_to(0.0, 0.0, h, 0.0, 1.5)
        pause(2.0)
        t0 = time.time()
        pause(1.5)
        ok = [dv for t, dv, _ in vision.history if t >= t0]
        if not ok or sum(dv is not None for dv in ok) < len(ok) / 2:
            rec['result'] = 'too little texture ahead before starting'
            print('!! The camera finds too little texture ahead to track - landing. Use a patterned object.')
            return log

        duration = timed[-1, 0]
        rec.update(move_s=round(duration, 1))
        print(f'Flying forward at {args.speed} m/s (at most {args.max:.0f} cm), watching for anything ahead ...')
        t_move = time.time()
        rec['t_move'] = t_move
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        reason, close, seen_t = None, 0, t_move
        while reason is None:
            check()
            if time.time() - t_move > duration + 0.5:
                reason = f'reached the {args.max:.0f} cm limit WITHOUT seeing anything'
                break
            last = vision.recent(1)
            if not last or last[0][0] <= seen_t:
                continue                                    # wait for a new camera reading
            t_img, dv = last[0]
            seen_t = t_img
            v = speed_over(log, t_img - 0.3, t_img)
            v = v * args.flow_scale if v is not None else None
            if dv is None:
                if vision.last_ok and time.time() - vision.last_ok > NO_TEXTURE_S and (v or 0) > MIN_SPEED:
                    reason = "can't see any texture ahead (blank wall?) - stopping to be safe"
                continue
            if v is None or v < MIN_SPEED:
                close = 0
                continue
            dist = v / dv * 100 if dv > 1e-3 else float('inf')
            readings.append((round(t_img - t_move, 2), round(v, 3), round(dv, 4), round(min(dist, 999), 1)))
            trigger = args.stop + v * 100 * LEAD_S
            close = close + 1 if dist <= trigger else 0
            if close >= CONFIRM:
                reason = 'camera: object close'
                rec['stop_reading_cm'] = round(dist, 1)
        s = log.samples
        v = (s[-1][1] - s[-5][1]) / max(1e-3, s[-1][0] - s[-5][0]) if len(s) >= 5 else 0.0
        brake = min(0.15, max(0.0, v * 0.5))
        hl.go_to(s[-1][1] + brake, s[-1][2], h, 0.0, 1.5)
        rec.update(result=reason, stop_cmd_x_cm=round(s[-1][1] * 100, 1), speed_at_stop=round(v, 3))
        print(f'STOP ({reason}) at {s[-1][1]*100:.0f} cm forward, moving {v:.2f} m/s.')
        pause(3.5)
        est = log.mean_since(time.time() - 1.0)
        rec['hover_est_x_cm'] = round(est[0] * 100, 1)
        print(f'Drone thinks it flew {est[0]*100:.0f} cm forward.')
    except KeyboardInterrupt:
        rec['result'] = 'stopped by you (Ctrl-C)'
        print('\nInterrupted - landing now.')
    except S.VisionLost as e:
        rec['result'] = f'video lost: {e}'
        print(f'\n!!! {e} - landing now.')
    except cf_common.TakeoffFailed as e:
        rec['result'] = f'takeoff failed: {e}'
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        rec['result'] = 'radio link lost'
        print('\n!!! RADIO LINK LOST - trying to land. If it keeps hovering, catch it and switch it off.')
    finally:
        rec['readings'] = readings                          # (s after start, speed, growth, distance cm)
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
    ap.add_argument('--fly', action='store_true', help='take off (without it: bench test only)')
    ap.add_argument('--stop', type=float, default=60.0, help='stop this far from the object, cm (default 60)')
    ap.add_argument('--speed', type=float, default=0.2, help='top speed m/s (default 0.2)')
    ap.add_argument('--flow-scale', type=float, default=FLOW_SCALE,
                    help=f'real distance / Flow-deck distance on this floor (default {FLOW_SCALE})')
    ap.add_argument('--object', type=float, default=None,
                    help='tape-measured distance from the drone front to the object, cm (needed with --fly; '
                         'optional for the bench test: then it also shows the real distance)')
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--no-restart', action='store_true', help="don't power-cycle the drone first")
    ap.add_argument('--host', default='192.168.4.1', help=argparse.SUPPRESS)
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if not (40 <= args.stop <= 150 and 0.1 <= args.speed <= 0.3 and 0.3 <= args.height <= 1.0):
        sys.exit('Keep --stop 40-150 cm, --speed 0.1-0.3 m/s, --height 0.3-1.0 m.')
    if not 0.5 <= args.flow_scale <= 1.5:
        sys.exit('--flow-scale should be between 0.5 and 1.5.')
    if args.fly:
        if args.object is None:
            sys.exit('Measure how far the object is from the front of the drone and add --object <cm>.')
        args.max = (args.object - BACKSTOP_CM) / args.flow_scale   # in Flow-deck units: really ends 40 cm short
        if not (args.stop + 40 <= args.max <= 260):
            sys.exit(f'Put the object between {args.stop + 40 + BACKSTOP_CM:.0f} and 300 cm away '
                     f'(it needs room to fly at speed before it gets to {args.stop:.0f} cm).')

    if not args.no_restart:
        S.restart_drone()
    vision = Looming(args)
    try:
        print('Waiting for the camera video ...')
        end = time.time() + 30
        while not vision.alive() and time.time() < end:
            if vision.p.poll() is not None:
                sys.exit('The camera helper stopped - see the messages above.')
            time.sleep(0.2)
        if not vision.alive():
            sys.exit('No video after 30 s. Is the Mac on "WiFi streaming example"?')
        print('Video is coming in.')
        import cf_common
        if not args.fly:
            from accuracy_test import PositionLog
            cf_common.init()
            uri = cf_common.find_uri()
            if not uri:
                sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
            print(f'Connecting to {uri} (motors stay OFF) - keep the drone still on the floor for a moment ...')
            with cf_common.connect(uri) as scf:
                problems = cf_common.preflight(scf)
                if problems and not all('Battery' in p for p in problems):
                    sys.exit('NOT READY: ' + '; '.join(problems))
                log = PositionLog(scf)
                log.cfg.start()
                try:
                    bench(vision, args, log)
                finally:
                    log.cfg.stop()
            return

        from accuracy_test import apply_gains, restore_gains
        cf_common.init()
        uri = cf_common.find_uri()
        if not uri:
            sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
        print(f'Connecting to {uri} ...')
        from trajectory_test import fit_pieces, upload
        timed = straight(args.max / 100, args.speed)
        pieces, fit_err = fit_pieces(timed)
        if fit_err > 0.005:
            sys.exit('Could not fit the straight path - try a smaller --object distance.')
        rec = {'time': time.strftime('%Y%m%d_%H%M%S'), 'stop_cm': args.stop, 'speed': args.speed,
               'object_cm': args.object, 'max_cm': args.max, 'height': args.height, 'flow_scale': args.flow_scale}
        with cf_common.connect(uri) as scf:
            problems = cf_common.preflight(scf)
            if problems:
                sys.exit('NOT READY: ' + '; '.join(problems))
            print('Uploading the straight path ...')
            upload(scf.cf, pieces, args.height)
            print('Controller settings:')
            changes = apply_gains(scf, args)
            try:
                log = fly(scf, vision, args, rec, timed)
            finally:
                try:
                    restore_gains(scf, changes)
                except Exception:
                    pass
    finally:
        vision.close()

    t_move = rec.pop('t_move', 0)
    rec['flown'] = [[round(s[0] - t_move, 2), round(s[1], 4), round(s[2], 4), round(s[3], 4)] for s in log.samples]
    try:
        ans = input('\nMeasure from the FRONT of the drone (camera) to the object with a tape, '
                    'in cm (Enter to skip): ').strip()
        if ans:
            rec['real_cm'] = float(ans)
            print(f'You asked for {args.stop:.0f} cm; it stopped {float(ans) - args.stop:+.0f} cm off.')
        elif 'hover_est_x_cm' in rec:
            print(f'(By its own estimate it stopped {args.object - rec["hover_est_x_cm"] * args.flow_scale:.0f} cm '
                  'from the object.)')
    except (ValueError, EOFError):
        pass
    out = os.path.join(HERE, f'look_stop_{rec["time"]}.json')
    json.dump(rec, open(out, 'w'), indent=1)
    print(f'Result: {rec.get("result")}. Saved {out}')


if __name__ == '__main__':
    main()
