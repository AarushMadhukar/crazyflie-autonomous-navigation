"""See and stop: fly straight ahead and stop in front of an ArUco marker the AI deck camera sees.

Set up: tape a printed marker (ID 0, 12 cm) upright at camera height (~50 cm), 1.2-1.5 m in front
of the drone. The drone faces the marker (front = forward). Join "WiFi streaming example".

1) Bench test - no flying. Carry the drone by hand toward the marker and watch GO / STOP:
     ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/see_and_stop.py
2) Fly:
     ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/see_and_stop.py --fly

The flight: take off to 0.5 m, look for the marker for 3 s (lands if it doesn't see one), fly
forward toward it, and STOP as soon as the camera says it is --stop cm away (default 50). It also
stops if it loses sight of the marker, if the video stops, or after --max cm (default 150).
Hovers 3 s, lands, and asks you to measure the real distance to the marker.
Q in the video window or Ctrl-C = land now.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AIDECK_PY = os.path.join(HERE, 'aideck-env', 'bin', 'python')
WATCHER = os.path.join(HERE, 'aideck', 'marker_watch.py')
LATENCY_S = 0.4      # camera delay + time to brake: start stopping this much early
SEEN_MAX_AGE = 0.6   # a reading older than this counts as "marker not in view"


class Vision:
    """Runs marker_watch.py (OpenCV lives in aideck-env) and keeps its latest readings."""

    def __init__(self, args):
        cmd = [AIDECK_PY, WATCHER, '--size', str(args.size), '--stop', str(args.stop), '--host', args.host]
        if args.id is not None:
            cmd += ['--id', str(args.id)]
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1, cwd=os.path.dirname(WATCHER))
        self.frame_t = None
        self.seen = None             # (time, ahead_cm, side_cm, id)
        self.history = []            # (time, ahead_cm or None)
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
                if d['seen']:
                    self.seen = (now, d['ahead'], d['side'], d['id'])
                self.history.append((now, d['ahead'] if d['seen'] else None))

    def alive(self, max_age=1.0):
        return self.frame_t is not None and time.time() - self.frame_t < max_age and self.p.poll() is None

    def ahead(self, max_age=SEEN_MAX_AGE):
        s = self.seen
        return s[1] if s and time.time() - s[0] < max_age else None

    def since(self, t0):
        with self.lock:
            return [a for t, a in self.history if t >= t0 and a is not None]

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                self.p.kill()


class VisionLost(Exception):
    pass


def restart_drone(wait_s=20):
    """Power-cycle the drone over the radio so the AI deck starts with a fresh video stream."""
    import cflib.crtp
    from cflib.utils.power_switch import PowerSwitch
    import cf_common
    cflib.crtp.init_drivers()
    print('Restarting the drone over the Crazyradio (fresh video stream) ...')
    try:
        PowerSwitch(cf_common.DEFAULT_URI).stm_power_cycle()
    except Exception as e:
        print(f'  Could not restart it ({e}) - carrying on.')
        return
    print(f'  Waiting {wait_s} s for the AI deck Wi-Fi - make sure your Mac rejoins "WiFi streaming example".')
    time.sleep(wait_s)


def bench(vision, args):
    trigger = args.stop + args.speed * 100 * LATENCY_S
    print(f'\nBench test: the drone would stop when the camera reads <= {trigger:.0f} cm '
          f'(--stop {args.stop:.0f} + {trigger - args.stop:.0f} cm early for the delay at {args.speed} m/s).')
    print('Move the drone toward the marker by hand. Ctrl-C or Q in the video window to end.\n')
    last = None
    try:
        while vision.p.poll() is None:
            time.sleep(0.25)
            a = vision.ahead()
            state = 'NO MARKER' if a is None else ('STOP' if a <= trigger else 'GO')
            if not vision.alive(2.0):
                state = 'NO VIDEO'
            line = f'{state:9s}' + ('' if a is None else f'  camera says {a:5.1f} cm')
            if line != last:
                print(line, flush=True)
                last = line
    except KeyboardInterrupt:
        pass


def fly(scf, vision, args, rec):
    import cf_common
    from accuracy_test import PositionLog, LinkLost, wait
    cf = scf.cf
    hl = cf.high_level_commander
    h = args.height
    log = PositionLog(scf)
    log.cfg.start()

    def check():
        wait(log, 0.02)
        if not vision.alive():
            raise VisionLost('the video stopped')

    def pause(seconds):
        end = time.time() + seconds
        while time.time() < end:
            check()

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

        print('Looking for the marker (3 s) ...')
        t0 = time.time()
        pause(3.0)
        seen = vision.since(t0)
        if len(seen) < 5:
            rec['result'] = 'no marker seen'
            print('!! Did not see the marker - landing. Is it in front of the camera, at about drone height?')
            return log
        d0 = statistics.median(seen)
        trigger = args.stop + args.speed * 100 * LATENCY_S
        rec.update(first_seen_cm=d0, trigger_cm=round(trigger, 1))
        print(f'Marker seen {d0:.0f} cm ahead. Will stop when it is {args.stop:.0f} cm away.')
        if d0 <= trigger:
            rec['result'] = 'already close enough'
            print('Already that close - not moving.')
            return log

        # aim 15 cm past the stop point (capped at --max) so it is the camera that has to stop it
        travel = min(args.max / 100, (d0 - args.stop) / 100 + 0.15)
        duration = max(2.0, 2.2 * travel / args.speed)   # go_to's peak speed is ~2.2x its average
        rec.update(aim_cm=round(travel * 100, 1), move_s=round(duration, 1))
        print(f'Flying forward (up to {travel*100:.0f} cm, top speed {args.speed} m/s) ...')
        t_move = time.time()
        rec['t_move'] = t_move
        hl.go_to(travel, 0.0, h, 0.0, duration)
        reason = None
        while reason is None:
            check()
            a = vision.ahead()
            if a is not None and a <= trigger:
                reason, rec['stop_reading_cm'] = 'camera: marker close', a
            elif a is None and time.time() - t_move > SEEN_MAX_AGE:
                reason = 'lost sight of the marker'
            elif time.time() - t_move > duration + 0.5:
                reason = f'reached the {args.max:.0f} cm limit' if travel >= args.max / 100 else \
                    'reached the aim point WITHOUT the camera stopping it'
        # brake: new target a little ahead of where it is now, according to its current speed
        s = log.samples
        v = (s[-1][1] - s[-5][1]) / max(1e-3, s[-1][0] - s[-5][0]) if len(s) >= 5 else 0.0
        brake = min(0.15, max(0.0, v * 0.5))
        hl.go_to(s[-1][1] + brake, s[-1][2], h, 0.0, 1.5)
        rec.update(result=reason, stop_cmd_x_cm=round(s[-1][1] * 100, 1), speed_at_stop=round(v, 3))
        print(f'STOP ({reason}) at {s[-1][1]*100:.0f} cm forward, moving {v:.2f} m/s.')
        pause(2.0)
        t1 = time.time()
        pause(3.0)
        cam = vision.since(t1)
        est = log.mean_since(t1)
        if cam:
            rec['hover_camera_cm'] = round(statistics.median(cam), 1)
        rec['hover_est_x_cm'] = round(est[0] * 100, 1)
        print(f'Hovering: camera says the marker is {rec.get("hover_camera_cm", float("nan")):.0f} cm away; '
              f'drone thinks it flew {est[0]*100:.0f} cm forward.')
    except KeyboardInterrupt:
        rec['result'] = 'stopped by you (Ctrl-C)'
        print('\nInterrupted - landing now.')
    except VisionLost as e:
        rec['result'] = f'video lost: {e}'
        print(f'\n!!! {e} - landing now.')
    except cf_common.TakeoffFailed as e:
        rec['result'] = f'takeoff failed: {e}'
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        rec['result'] = 'radio link lost'
        print('\n!!! RADIO LINK LOST - trying to land. If it keeps hovering, catch it and switch it off.')
    finally:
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
    ap.add_argument('--stop', type=float, default=50.0, help='stop this far from the marker, cm (default 50)')
    ap.add_argument('--speed', type=float, default=0.2, help='top speed m/s (default 0.2)')
    ap.add_argument('--max', type=float, default=150.0, help='never fly further forward than this, cm (default 150)')
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--size', type=float, default=120.0, help='marker black square, mm (default 120)')
    ap.add_argument('--id', type=int, default=None, help='only react to this marker ID')
    ap.add_argument('--no-restart', action='store_true', help="don't power-cycle the drone first")
    ap.add_argument('--host', default='192.168.4.1', help=argparse.SUPPRESS)
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if not (30 <= args.stop <= 150 and 0.05 <= args.speed <= 0.3 and 30 <= args.max <= 250
            and 0.3 <= args.height <= 1.0):
        sys.exit('Keep --stop 30-150 cm, --speed 0.05-0.3 m/s, --max 30-250 cm, --height 0.3-1.0 m.')

    if not args.no_restart:
        restart_drone()
    vision = Vision(args)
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
        if not args.fly:
            bench(vision, args)
            return

        import cf_common
        from accuracy_test import apply_gains, restore_gains
        cf_common.init()
        uri = cf_common.find_uri()
        if not uri:
            sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
        print(f'Connecting to {uri} ...')
        stamp = time.strftime('%Y%m%d_%H%M%S')
        rec = {'time': stamp, 'stop_cm': args.stop, 'speed': args.speed, 'max_cm': args.max,
               'height': args.height, 'marker_mm': args.size,
               'calibrated': os.path.exists(os.path.join(HERE, 'aideck', 'camera_calib.json'))}
        with cf_common.connect(uri) as scf:
            problems = cf_common.preflight(scf)
            if problems:
                sys.exit('NOT READY: ' + '; '.join(problems))
            print('Controller settings:')
            changes = apply_gains(scf, args)
            try:
                log = fly(scf, vision, args, rec)
            finally:
                try:
                    restore_gains(scf, changes)
                except Exception:
                    pass
    finally:
        vision.close()

    t_move = rec.pop('t_move', None)
    rec['flown'] = [[round(s[0] - (t_move or 0), 2), round(s[1], 4), round(s[2], 4), round(s[3], 4)]
                    for s in log.samples]
    rec['camera'] = [[round(t - (t_move or 0), 2), a] for t, a in vision.history]
    if 'hover_camera_cm' in rec:
        try:
            ans = input('\nMeasure from the FRONT of the drone (camera) to the marker sheet with a tape, '
                        'in cm (Enter to skip): ').strip()
            if ans:
                real = float(ans)
                rec['real_cm'] = real
                print(f'Real {real:.0f} cm vs camera {rec["hover_camera_cm"]:.0f} cm '
                      f'(camera error {rec["hover_camera_cm"] - real:+.0f} cm); '
                      f'you asked for {args.stop:.0f} cm, so it stopped {real - args.stop:+.0f} cm off.')
        except (ValueError, EOFError):
            pass
    out = os.path.join(HERE, f'see_stop_{rec["time"]}.json')
    json.dump(rec, open(out, 'w'), indent=1)
    print(f'Result: {rec.get("result")}. Saved {out}')


if __name__ == '__main__':
    main()
