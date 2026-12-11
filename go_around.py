"""See and go around: fly toward a goal, SEE an obstacle with the AI deck camera, stop, plan a path
around it, and carry on to the goal.

  1. Flies straight forward toward the goal at 0.2 m/s, watching with the camera (look_and_stop).
  2. When the camera says something is close, it stops and hovers.
  3. It places the obstacle where the camera measured it: front face = camera distance ahead.
     The camera measures DISTANCE, not width, so you tell it the obstacle's size (--width,
     --depth, a bit generous is fine).
  4. Plans a path around it (plan_path.py's A* planner, --margin 25 cm), flies it, lands at the goal.
  5. Asks where it really landed (tape) and saves goaround_<time>.json - draw it with plot_plan.py.

Set up: a free-standing obstacle with texture at drone height (chair with the bag facing the
drone, a patterned box...), ~1.8 m in front of the drone, room to fly ~1 m to the side of it and
~1.2 m past it. Measure with a tape: drone front -> obstacle (--object), obstacle width and depth.

  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/go_around.py --object 180 --width 50 --depth 50 --goal 320
  (add --fly to take off; without it, it only prints the plan it would make if the camera
   saw the obstacle where you said)

--object is ONLY a safety backstop (the forward leg never goes closer than 40 cm to it). Where the
obstacle is comes from the camera. If the camera doesn't see it, the drone stops and lands - no
go-around. --side left/right picks which way round (default left). Q / Ctrl-C = land now.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np

import look_and_stop as LS
import see_and_stop as S
from plan_path import plan, timing, clearance

HERE = os.path.dirname(os.path.abspath(__file__))


def plan_around(here, goal, obstacle_front, args, fs, lateral=None):
    """Plan from `here` to `goal` around a box whose front face is at obstacle_front (all in the drone's
    own Flow-deck coordinates, metres). Real cm from the user are converted with the flow scale fs."""
    w, d = args.width / 100 / fs, args.depth / 100 / fs
    slack = getattr(args, 'slack', 0.0) / 100 / fs           # camera placement error: grow the box front and back
    bias = -0.02 if args.side == 'left' else 0.02          # nudge the box so the planner picks that side
    box = (obstacle_front + d / 2, bias, w, d + 2 * slack)
    if lateral is not None:                     # measured by the camera: (right edge y, left edge y), m
        w = lateral[1] - lateral[0]
        box = (obstacle_front + d / 2, (lateral[0] + lateral[1]) / 2, w, d + 2 * slack)
    margin = args.margin / 100 / fs
    side_room = max(abs(box[1]) + w / 2, w / 2) + margin + 0.45
    area = [min(-0.3, here[0] - 0.3), goal[0] + 0.3, -side_room, side_room]
    # Make the chosen side the ONLY way round: an invisible wall from the obstacle out to the other side.
    # (A 2 cm nudge was not enough: the drone drifts a few cm sideways before planning - 2026-12-11
    # it chose left and still flew right.)
    sgn = 1 if args.side == 'left' else -1                    # +1 = keep the left (positive y) side open
    wall = (box[0], box[1] - sgn * (w / 2 + 1.0), 2.0, box[3])
    corners, smooth = plan(here, goal, [box, wall], margin, area)
    timed, length = timing(smooth, args.speed)
    return box, margin, area, corners, timed, length


def to_plot_format(rec, log, args):
    """Convert to plot_plan.py's format, in real cm/m (Flow-deck numbers x flow scale)."""
    fs = args.flow_scale
    rec.pop('t_move', None); rec.pop('t_leg2', None)
    if 'box' in rec:
        bx, by, bw, bd = rec.pop('box')
        rec['boxes_cm'] = [[round(v * 100 * fs, 1) for v in (bx, by, bw, bd)]]
        rec['margin_cm'] = round(rec.pop('margin') * 100 * fs, 1)
        rec['area_cm'] = [round(a * 100 * fs, 1) for a in rec.pop('area')]
        rec['corners'] = [[c[0] * fs, c[1] * fs] for c in rec['corners']]
        rec['path'] = [[q[0] * fs, q[1] * fs] for q in rec['path']]
    else:
        rec.update(boxes_cm=[], area_cm=[-30, args.goal + 30, -100, 100], corners=[[0, 0], [args.goal / 100, 0]],
                   path=[[0, 0], [args.goal / 100, 0]])
    rec['flown'] = [[round(q[1] * fs, 4), round(q[2] * fs, 4), round(q[3], 4)] for q in log.samples] if log else []
    rec['real_obstacle_front_cm'] = args.object


def fly(scf, vision, args, rec, straight_timed, goal):
    import cf_common
    from accuracy_test import PositionLog, LinkLost, wait
    from trajectory_test import TRAJ_ID, fit_pieces, upload
    cf = scf.cf
    hl = cf.high_level_commander
    h, fs = args.height, args.flow_scale
    log = PositionLog(scf)
    log.cfg.start()
    watching = [True]                                   # camera only matters on the forward leg

    def check():
        wait(log, 0.02)
        if watching[0] and not vision.alive():
            raise S.VisionLost('the video stopped')

    def pause(seconds):
        end = time.time() + seconds
        while time.time() < end:
            check()

    readings = []
    try:
        print(f'Taking off to {h} m ...')
        t_to = time.time()
        cf_common.takeoff(scf, args.brushless, h, 2.0, lambda: log.samples[-1][3] if log.samples else 0.0, check)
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
            print('!! The camera finds too little texture ahead - landing.')
            return log

        # ---- leg 1: straight ahead, camera watching
        duration = straight_timed[-1, 0]
        print(f'Leg 1: flying toward the goal at {args.speed} m/s, watching for obstacles ...')
        t_move = time.time()
        rec['t_move'] = t_move
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        reason, close, seen_t, recent = None, 0, t_move, []
        while reason is None:
            check()
            if time.time() - t_move > duration + 0.5:
                reason = 'reached the safety limit WITHOUT seeing the obstacle'
                break
            last = vision.recent(1)
            if not last or last[0][0] <= seen_t:
                continue
            t_img, dv = last[0]
            seen_t = t_img
            v = LS.speed_over(log, t_img - 0.3, t_img)
            if dv is None:
                if vision.last_ok and time.time() - vision.last_ok > LS.NO_TEXTURE_S and (v or 0) > LS.MIN_SPEED:
                    reason = "can't see any texture ahead - stopping to be safe"
                continue
            if v is None or v * fs < LS.MIN_SPEED:
                close = 0
                continue
            vr = v * fs
            dist = vr / dv * 100 if dv > 1e-3 else float('inf')
            x_img = float(np.interp(t_img, [s[0] for s in log.samples], [s[1] for s in log.samples]))
            readings.append((round(t_img - t_move, 2), round(vr, 3), round(dv, 4), round(min(dist, 999), 1), round(x_img, 4)))
            recent = (recent + [(dist, x_img)])[-LS.CONFIRM:]
            close = close + 1 if dist <= args.stop + vr * 100 * LS.LEAD_S else 0
            if close >= LS.CONFIRM:
                reason = 'camera: obstacle close'
        s = log.samples
        v = (s[-1][1] - s[-5][1]) / max(1e-3, s[-1][0] - s[-5][0]) if len(s) >= 5 else 0.0
        hl.go_to(s[-1][1] + min(0.15, max(0.0, v * 0.5)), s[-1][2], h, 0.0, 1.5)
        rec['result_leg1'] = reason
        print(f'STOP ({reason}) at {s[-1][1]*100:.0f} cm forward (drone estimate).')
        watching[0] = False
        pause(2.0)
        if reason != 'camera: obstacle close':
            rec['result'] = f'no go-around: {reason}'
            print('No go-around - the camera did not place the obstacle. Landing.')
            return log

        # ---- where is the obstacle? each of the 5 confirming readings says: front face = x + distance
        fronts = [x + d / 100 / fs for d, x in recent]
        front = statistics.median(fronts)
        here = tuple(log.mean_since(time.time() - 0.5)[:2])
        rec.update(obstacle_front_est_cm=round(front * 100 * fs, 1), stop_at_cm=round(here[0] * 100 * fs, 1))
        print(f'Camera places the obstacle front {(front - here[0])*100*fs:.0f} cm ahead '
              f'(at {front*100*fs:.0f} cm from the start). Planning around it ({args.side}) ...')
        try:
            box, margin, area, corners, timed, length = plan_around(here, goal, front, args, fs)
        except ValueError as e:
            rec['result'] = f'no path: {e}'
            print(f'!! Cannot plan around it: {e}. Landing here.')
            return log
        pieces, fit_err = fit_pieces(timed)
        if fit_err > 0.005:
            rec['result'] = 'path too long for trajectory memory'
            print('!! Path does not fit the drone\'s trajectory memory - landing here.')
            return log
        rec.update(box=box, margin=margin, area=area, corners=[list(map(float, c)) for c in corners],
                   path=timed[::5, 1:3].round(4).tolist())
        print(f'Path: {length*100*fs:.0f} cm, {timed[-1, 0]:.0f} s, waypoints ' +
              ' -> '.join(f'({p[0]*100*fs:.0f}, {p[1]*100*fs:.0f})' for p in corners))
        upload(cf, pieces, h)
        # ---- leg 2: around the obstacle to the goal
        print('Leg 2: going around ...')
        rec['t_leg2'] = time.time()
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        pause(timed[-1, 0] + 1.0)
        t1 = time.time()
        pause(1.5)
        est = log.mean_since(t1)
        rec['est_goal_cm'] = [round(est[0] * 100 * fs, 1), round(est[1] * 100 * fs, 1)]
        rec['result'] = 'went around and reached the goal'
        print(f'At the goal (drone thinks {est[0]*100*fs:.0f} fwd, {est[1]*100*fs:.0f} left). Landing ...')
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
        rec['readings'] = readings          # (s after start, real speed, growth, camera cm, x when seen)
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
    ap.add_argument('--object', type=float, required=True, help='tape: drone front -> obstacle front, cm (safety backstop only)')
    ap.add_argument('--width', type=float, required=True, help='obstacle width (left-right), cm')
    ap.add_argument('--depth', type=float, required=True, help='obstacle depth (front-back), cm')
    ap.add_argument('--goal', type=float, required=True, help='goal straight ahead of the start, cm (past the obstacle)')
    ap.add_argument('--side', choices=('left', 'right'), default='left')
    ap.add_argument('--margin', type=float, default=25.0, help='keep this far from the obstacle, cm (default 25)')
    ap.add_argument('--stop', type=float, default=60.0)
    ap.add_argument('--speed', type=float, default=0.2)
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--flow-scale', type=float, default=LS.FLOW_SCALE)
    ap.add_argument('--no-restart', action='store_true')
    ap.add_argument('--host', default='192.168.4.1', help=argparse.SUPPRESS)
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    fs = args.flow_scale
    if not (0.1 <= args.speed <= 0.3 and 0.3 <= args.height <= 1.0 and 10 <= args.margin <= 60
            and 10 <= args.width <= 150 and 10 <= args.depth <= 150 and 0.5 <= fs <= 1.5):
        sys.exit('Keep --speed 0.1-0.3, --height 0.3-1.0, --margin 10-60, --width/--depth 10-150, --flow-scale 0.5-1.5.')
    if args.goal < args.object + args.depth + args.margin + 30:
        sys.exit(f'--goal must be past the obstacle: at least {args.object + args.depth + args.margin + 30:.0f} cm.')
    if args.object < args.stop + 40 + LS.BACKSTOP_CM:
        sys.exit(f'Put the obstacle at least {args.stop + 40 + LS.BACKSTOP_CM:.0f} cm away.')
    goal = (args.goal / 100 / fs, 0.0)
    straight_timed = LS.straight((args.object - LS.BACKSTOP_CM) / 100 / fs, args.speed)

    # preview: the plan it would make if the camera put the obstacle exactly where the tape says
    stop_x = (args.object - args.stop) / 100 / fs
    box, margin, area, corners, timed, length = plan_around((stop_x, 0.0), goal, args.object / 100 / fs, args, fs)
    print(f'Preview (if the camera sees it at {args.object:.0f} cm): stop at about {args.object - args.stop:.0f} cm, '
          f'then {length*100*fs:.0f} cm around the {args.side} side in {timed[-1, 0]:.0f} s. Sideways room needed: '
          f'{(args.width / 2 + args.margin + 20):.0f} cm {args.side} of the centre line.')
    print('Waypoints (fwd, left cm): ' + ' -> '.join(f'({p[0]*100*fs:.0f}, {p[1]*100*fs:.0f})' for p in corners))
    if not args.fly:
        print('Dry run only. Add --fly to take off.')
        return

    if not args.no_restart:
        S.restart_drone()
    vision = LS.Looming(args)
    log = None
    stamp = time.strftime('%Y%m%d_%H%M%S')
    rec = {'time': stamp, 'object_cm': args.object, 'width_cm': args.width, 'depth_cm': args.depth,
           'goal_cm': [args.goal, 0.0], 'side': args.side, 'margin_cm': args.margin, 'stop_cm': args.stop,
           'speed': args.speed, 'height': args.height, 'flow_scale': fs}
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
        from accuracy_test import apply_gains, restore_gains
        from trajectory_test import fit_pieces, upload
        pieces, fit_err = fit_pieces(straight_timed)
        cf_common.init()
        uri = cf_common.find_uri()
        if not uri:
            sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
        print(f'Connecting to {uri} ...')
        with cf_common.connect(uri) as scf:
            problems = cf_common.preflight(scf)
            if problems:
                sys.exit('NOT READY: ' + '; '.join(problems))
            upload(scf.cf, pieces, args.height)
            print('Controller settings:')
            changes = apply_gains(scf, args)
            try:
                log = fly(scf, vision, args, rec, straight_timed, goal)
            finally:
                try:
                    restore_gains(scf, changes)
                except Exception:
                    pass
    finally:
        vision.close()

    to_plot_format(rec, log, args)
    rec['measured_landing_cm'] = None
    if log and rec.get('result') == 'went around and reached the goal':
        from drift_test import ask_real
        real = ask_real((args.goal / 100, 0.0))
        if real:
            rec['measured_landing_cm'] = list(real)
            print(f'Real landing is {math.dist(real, (args.goal, 0)):.0f} cm from the goal.')
    out = os.path.join(HERE, f'goaround_{stamp}.json')
    json.dump(rec, open(out, 'w'), indent=1)
    print(f'Result: {rec.get("result")}. Saved {out}')
    print(f'Draw it:  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_plan.py {out}')


if __name__ == '__main__':
    main()
