"""See and go around, with ONBOARD detection: the AI deck (EdgeFlow) + the drone's lookstop app
detect the obstacle and stop the drone by themselves; the laptop then places the obstacle from the
drone's own readings, plans a path around it (A*), and the drone flies it to the goal.

Needs the onboard programs (already flashed 2026-12-10): AI deck edgeflow-stop, drone lookstop.
The Mac does NOT need the AI deck Wi-Fi.

Set up: a FREE-STANDING obstacle with texture/edges facing the drone at ~50 cm high (chair with the
bag on the front of the backrest, a printed box on a stool ...), ~1.8 m ahead, ~0.8 m clear on the
--side, ~1.4 m free past it. Measure: drone front -> obstacle (--object), its width and depth.

  preview (no flying):
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/go_around_onboard.py --object 180 --width 50 --depth 50 --goal 320
  fly: add --fly (and --height to put the camera on the textured part)

--object is ONLY the safety backstop (leg 1 never gets closer than 40 cm to it). Where the obstacle
is comes from the drone's camera readings. If the drone does not stop itself, it lands - no go-around.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import cf_common
import go_around as GA
import look_and_stop as LS
import onboard_stop as OB

HERE = os.path.dirname(os.path.abspath(__file__))


def obstacle_front(ef, t_stop, fs, n=5):
    """Front face (Flow-deck x, m) from the drone's last n valid distance readings before it stopped."""
    seen, vals = set(), []
    for t, dist, div, vx, close, stop, ok, frame, x in reversed(list(ef.rows)):
        if t > t_stop + 0.05 or frame in seen:
            continue
        seen.add(frame)
        if ok and dist < 999 and vx >= LS.MIN_SPEED:
            vals.append(x + dist / 100 / fs)
        if len(vals) >= n:
            break
    return statistics.median(vals) if vals else None, len(vals)


TIE = 1.15   # one side must read at least 15% further away to count as more open


def choose_side(ef, t_stop, n=5):
    """The drone's own choice: go round the side of the picture that is further away (more open),
    from its last n left/right readings before it stopped. Returns (side, info)."""
    seen, L, R = set(), [], []
    for t, frame, dl, dr in reversed(list(ef.rows_lr)):
        if t > t_stop + 0.05 or frame in seen:
            continue
        seen.add(frame)
        L.append(dl); R.append(dr)
        if len(L) >= n:
            break
    if not L:
        return None, {'reason': 'no left/right readings (old AI deck program?)'}
    ml, mr = statistics.median(L), statistics.median(R)
    if mr > ml * TIE:
        side, why = 'right', f'right half looks further away ({mr:.0f} cm vs {ml:.0f} cm on the left)'
    elif ml > mr * TIE:
        side, why = 'left', f'left half looks further away ({ml:.0f} cm vs {mr:.0f} cm on the right)'
    else:
        side, why = 'left', f'both halves equally close ({ml:.0f} / {mr:.0f} cm) - tie, default left'
    return side, {'left_cm': round(ml, 1), 'right_cm': round(mr, 1), 'reason': why, 'tie': 'tie' in why}


ARM_CM = 0          # onboard stop is live from the start (user, 2026-12-11: no blind zone after take-off)
MIN_SIDESTEP_CM = 40   # never pass closer than this sideways, however small the obstacle looks
SLICE_PX = [-60 + 20 * i for i in range(7)]   # slice centres, px from the picture middle (left -> right)
UNSEEN_CM = 40     # an obstacle edge outside the camera view: assume it goes on at least this much further


def focal_px():
    try:
        return json.load(open(os.path.join(HERE, 'aideck', 'camera_calib.json')))['K'][0][0]
    except Exception:
        return 186.0


FAR_X = 2.5        # ... at least 2.5 x (or nothing close at all) counts as clearly open
VIEW_PX = 70       # the slices cover +-70 px around the picture middle


def measure_extent(ef, t_stop, margin_cm, front, fs, n=20, t_from=0.0):
    """From the drone's last n slice profiles before it stopped: where the obstacle's left/right edges
    are (cm, drone frame: left +) and how far it must go sideways each way.
    'Close' is judged against the drone's robust obstacle distance (the one it stopped on), not the
    single closest slice; an EMPTY slice (no texture) is unknown, not open: an edge only counts as
    seen where the next slice clearly reads far. Unseen edges: to the edge of the view + UNSEEN_CM."""
    row_by_frame = {r[7]: r for r in ef.rows}
    seen, vals, refs = set(), [[] for _ in range(7)], []
    for t, frame, sl in reversed(list(ef.rows_s)):
        if t > t_stop + 0.05 or t < t_from or frame in seen or frame not in row_by_frame:
            continue
        seen.add(frame)
        r = row_by_frame[frame]
        v, x = r[3], r[8]
        if v < LS.MIN_SPEED:
            continue
        refs.append((front - x) * 100 * fs)                           # obstacle distance at this frame, cm
        for i, s in enumerate(sl):
            if s != 32767:
                vals[i].append(v / (s / 1000) * 100 if s > 1 else 999.0)
        if len(refs) >= n:
            break
    if len(refs) < 3:
        return None
    ref = statistics.median(refs)
    dist = [statistics.median(v) if len(v) >= 2 else None for v in vals]   # None = unknown
    state = []
    for d in dist:
        if d is None:
            state.append('?')
        elif d <= FAR_X * ref and d < 900:
            state.append('#')                                         # obstacle (or too close to call)
        else:
            state.append('.')                                         # clearly open
    near = [i for i, st in enumerate(state) if st == '#']
    if not near:                                                      # it did stop, so something is ahead
        near = [2, 3, 4]
    il, ir = min(near), max(near)
    f = focal_px()
    left_seen = il > 0 and state[il - 1] == '.'
    right_seen = ir < 6 and state[ir + 1] == '.'
    left_px = SLICE_PX[il] - 10 if left_seen else -VIEW_PX            # unseen: at least to the view edge
    right_px = SLICE_PX[ir] + 10 if right_seen else VIEW_PX
    y_left = -left_px / f * ref + (0 if left_seen else UNSEEN_CM)
    y_right = -right_px / f * ref - (0 if right_seen else UNSEEN_CM)
    side_l = [x for i in (0, 1, 2) for x in vals[i]]
    side_r = [x for i in (4, 5, 6) for x in vals[i]]
    # also the separate left/right-half readings over the same frames (independent second opinion)
    frames = seen
    for t, frame, dl, dr in getattr(ef, 'rows_lr', []):
        if frame in frames:
            if dl < 900: side_l.append(dl)
            if dr < 900: side_r.append(dr)
    open_l = statistics.median(side_l) if len(side_l) >= 5 else None    # how far away the left third looks
    open_r = statistics.median(side_r) if len(side_r) >= 5 else None
    return {'open_left_cm': round(open_l, 1) if open_l else None, 'open_right_cm': round(open_r, 1) if open_r else None,
            'slice_cm': [round(d) if d is not None else None for d in dist], 'map': ''.join(state),
            'ahead_cm': round(ref, 1), 'left_edge_cm': round(y_left, 1), 'right_edge_cm': round(y_right, 1),
            'left_edge_seen': left_seen, 'right_edge_seen': right_seen,
            'sidestep_left_cm': round(y_left + margin_cm, 1), 'sidestep_right_cm': round(-(y_right - margin_cm), 1)}


def fly(scf, ef, args, rec, straight_timed, goal):
    from accuracy_test import PositionLog, LinkLost, wait
    from trajectory_test import TRAJ_ID, fit_pieces, upload
    cf = scf.cf
    hl = cf.high_level_commander
    h, fs = args.height, args.flow_scale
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

        # ---- leg 1: straight ahead, the DRONE watches and stops itself
        # The camera readings are noisiest while the drone is still speeding up: arm the onboard stop only
        # once it is at cruising speed AND has flown ARM_CM (2026-12-11: two false stops after 22-29 cm).
        print(f'Leg 1: flying toward the goal at {args.speed} m/s, onboard stop live ...')
        t_move = time.time()
        rec['t_move'] = t_move
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        t_stop, t_armed = None, None
        while t_stop is None:
            wait(log, 0.02)
            if t_armed is None:
                s_ = log.samples
                old = [q for q in s_ if q[0] >= s_[-1][0] - 0.3]
                v_ = (old[-1][1] - old[0][1]) / max(1e-3, old[-1][0] - old[0][0]) * fs if len(old) > 1 else 0.0
                if ARM_CM <= 0 or (s_[-1][1] * 100 * fs >= ARM_CM and v_ >= 0.8 * args.speed):
                    OB.set_enable(scf, True)
                    t_armed = time.time()
                    rec['armed_at_cm'] = round(s_[-1][1] * 100 * fs, 1)
                    print(f'  onboard stop ARMED at {rec["armed_at_cm"]:.0f} cm, {v_:.2f} m/s')
            else:
                r = ef.last()
                if r and r[5] == 1 and r[0] > t_armed:
                    t_stop = r[0]
            if t_stop is None and time.time() - t_move > straight_timed[-1, 0] + 0.5:
                break
        if t_stop is None:
            OB.set_enable(scf, False)
            rec['result'] = 'no go-around: reached the safety limit WITHOUT the drone stopping'
            print(rec['result'] + '. Landing.')
            return log
        OB.set_enable(scf, False)                       # don't let it trigger again on leg 2 (one message only)
        rec['result_leg1'] = 'ONBOARD: drone stopped itself'
        wait(log, 2.0)

        # ---- where is the obstacle? (the drone's own last readings before it stopped)
        front, n = obstacle_front(ef, t_stop, fs)
        here = tuple(log.mean_since(time.time() - 0.5)[:2])
        if front is None or front <= here[0] + 0.15:
            rec['result'] = 'no go-around: could not place the obstacle from the readings'
            print('!! ' + rec['result'] + '. Landing.')
            return log
        rec.update(obstacle_front_est_cm=round(front * 100 * fs, 1), stop_at_cm=round(here[0] * 100 * fs, 1),
                   readings_used=n)
        lateral = None
        ext = measure_extent(ef, t_stop, args.margin, front, fs, t_from=t_armed - 0.5) if args.side_mode == 'auto' else None
        if ext:
            rec['extent'] = ext
            gap = ext['sidestep_left_cm'] - ext['sidestep_right_cm']
            ol, orr = ext.get('open_left_cm'), ext.get('open_right_cm')
            clear_open = ol and orr and max(ol, orr) > 1.25 * min(ol, orr)
            if clear_open:              # wide areas over many frames: the steadiest evidence
                side = 'left' if ol > orr else 'right'
                why = f"{side} third of the view is clearly more open ({ol:.0f} cm left vs {orr:.0f} cm right)"
            elif abs(gap) >= 20:        # one edge found and the other not
                side = 'left' if gap < 0 else 'right'
                why = f"only the {side} edge was found: shorter sidestep ({min(ext['sidestep_left_cm'], ext['sidestep_right_cm']):.0f} cm)"
            else:
                side = 'left'
                why = (f"no clear difference (left {ol} / right {orr} cm, sidesteps {ext['sidestep_left_cm']:.0f} / "
                       f"{ext['sidestep_right_cm']:.0f} cm) - default left, NOT a real decision")
            print('Decision: ' + why)
            print(f"Camera slices (left->right, cm): {ext['slice_cm']}  map [{ext['map']}]  "
                  f"(# obstacle, . open, ? unknown; obstacle {ext['ahead_cm']:.0f} cm ahead)")
            print(f"Obstacle edges: {ext['left_edge_cm']:+.0f} cm (left, {'seen' if ext['left_edge_seen'] else 'beyond view'}) "
                  f"to {ext['right_edge_cm']:+.0f} cm (right, {'seen' if ext['right_edge_seen'] else 'beyond view'}). "
                  f"Sidestep needed: LEFT {ext['sidestep_left_cm']:.0f} cm, RIGHT {ext['sidestep_right_cm']:.0f} cm "
                  f"-> the drone goes {side.upper()}.")
            rec['side_choice'] = {'reason': why}
            args.side = side
            yl, yr = ext['left_edge_cm'], ext['right_edge_cm']
            floor = MIN_SIDESTEP_CM - args.margin                 # edge at least this far out on the chosen side
            if side == 'left' and yl < floor:
                yl = floor
            if side == 'right' and yr > -floor:
                yr = -floor
            rec['extent']['used_edges_cm'] = [round(yr, 1), round(yl, 1)]
            lateral = (yr / 100 / fs + here[1], yl / 100 / fs + here[1])
        elif args.side_mode == 'auto':
            side, info = choose_side(ef, t_stop)
            rec['side_choice'] = info
            if side is None:
                side = 'left'
                print(f"!! Could not choose a side ({info['reason']}) - going left.")
            else:
                print(f"The drone chose to go {side.upper()}: {info['reason']}.")
            args.side = side
        rec['side'] = args.side
        print(f'Drone stopped itself. Its readings put the obstacle front {(front - here[0])*100*fs:.0f} cm ahead '
              f'(at {front*100*fs:.0f} cm from the start; tape says {args.object:.0f}). Planning around it ({args.side}) ...')
        try:
            if args.quick:   # the drone sets its own goal: straight on, past the obstacle it just located
                goal = (front + (args.depth + args.slack + args.margin + 50) / 100 / fs, 0.0)
                rec['goal_cm'] = [round(goal[0] * 100 * fs, 1), 0.0]
                print(f'Goal set by the drone: {goal[0]*100*fs:.0f} cm from the start, past the obstacle.')
            box, margin, area, corners, timed, length = GA.plan_around(here, goal, front, args, fs, lateral=lateral)
        except ValueError as e:
            rec['result'] = f'no path: {e}'
            print(f'!! Cannot plan around it: {e}. Landing here.')
            return log
        pieces, fit_err = fit_pieces(timed)
        if fit_err > 0.005:
            rec['result'] = 'path too long for trajectory memory'
            print('!! Path does not fit the trajectory memory - landing here.')
            return log
        rec.update(box=box, margin=margin, area=area, corners=[list(map(float, c)) for c in corners],
                   path=timed[::5, 1:3].round(4).tolist())
        print(f'Path: {length*100*fs:.0f} cm, {timed[-1, 0]:.0f} s, waypoints ' +
              ' -> '.join(f'({p[0]*100*fs:.0f}, {p[1]*100*fs:.0f})' for p in corners))
        upload(cf, pieces, h)

        # ---- leg 2: around the obstacle to the goal
        print('Leg 2: going around ...')
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        wait(log, timed[-1, 0] + 1.0)
        t1 = time.time()
        wait(log, 1.5)
        est = log.mean_since(t1)
        rec['est_goal_cm'] = [round(est[0] * 100 * fs, 1), round(est[1] * 100 * fs, 1)]
        rec['result'] = 'went around and reached the goal'
        print(f'At the goal (drone thinks {est[0]*100*fs:.0f} fwd, {est[1]*100*fs:.0f} left). Landing ...')
    except KeyboardInterrupt:
        rec['result'] = 'stopped by you (Ctrl-C)'
        print('\nInterrupted - landing now.')
    except cf_common.TakeoffFailed as e:
        rec['result'] = f'takeoff failed: {e}'
        print(f'\n!!! TAKEOFF FAILED: {e}')
    except LinkLost:
        rec['result'] = 'radio link lost'
        print('\n!!! RADIO LINK LOST - trying to land.')
    finally:
        try:
            OB.set_enable(scf, False)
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
    ap.add_argument('--quick', action='store_true',
                    help='no measuring: obstacle >= ~1.7 m ahead by eye, assumed <= 60x60 cm, the drone sets the goal '
                         'past the obstacle itself and picks the side; forward leg never longer than --max-forward')
    ap.add_argument('--max-forward', type=float, default=120.0, help='quick mode safety limit for the forward leg, cm')
    ap.add_argument('--object', type=float, default=None, help='tape: drone front -> obstacle front, cm (backstop only)')
    ap.add_argument('--width', type=float, default=None, help='obstacle width (left-right), cm')
    ap.add_argument('--depth', type=float, default=None, help='obstacle depth (front-back), cm')
    ap.add_argument('--goal', type=float, default=None, help='goal straight ahead of the start, cm')
    ap.add_argument('--side', choices=('auto', 'left', 'right'), default='auto',
                    help='auto (default): the drone picks the more open side from its camera; or force left/right')
    ap.add_argument('--margin', type=float, default=25.0)
    ap.add_argument('--slack', type=float, default=15.0,
                    help='camera placement error allowance: box grown this much front and back, cm (default 15)')
    ap.add_argument('--stop', type=float, default=60.0)
    ap.add_argument('--lead', type=float, default=OB.ONBOARD_LEAD_S)
    ap.add_argument('--speed', type=float, default=0.2)
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--flow-scale', type=float, default=LS.FLOW_SCALE)
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    fs = args.flow_scale
    if args.quick:
        args.width = args.width or 60.0
        args.depth = args.depth or 60.0
        assumed = args.max_forward + LS.BACKSTOP_CM + 20          # where we assume it for the preview only
        args.object, object_for_rec = assumed, None
        args.goal = assumed + args.depth + args.slack + args.margin + 50
    else:
        missing = [n for n in ('object', 'width', 'depth', 'goal') if getattr(args, n) is None]
        if missing:
            sys.exit('Give ' + ', '.join('--' + n for n in missing) + ' (tape measurements), or use --quick.')
        object_for_rec = args.object
    args.side_mode = args.side
    if args.side == 'auto':
        args.side = 'left'          # only for the preview; in flight the drone decides
    if args.goal < args.object + args.depth + args.slack + args.margin + 30:
        sys.exit(f'--goal must be past the obstacle: at least {args.object + args.depth + args.slack + args.margin + 30:.0f} cm.')
    if args.object < args.stop + 40 + LS.BACKSTOP_CM:
        sys.exit(f'Put the obstacle at least {args.stop + 40 + LS.BACKSTOP_CM:.0f} cm away.')
    goal = (args.goal / 100 / fs, 0.0)
    forward = args.max_forward if args.quick else args.object - LS.BACKSTOP_CM
    straight_timed = LS.straight(forward / 100 / fs, args.speed)

    stop_x = (args.object - args.stop) / 100 / fs
    box, margin, area, corners, timed, length = GA.plan_around((stop_x, 0.0), goal, args.object / 100 / fs, args, fs)
    print(f'Preview (if the drone sees it at {args.object:.0f} cm): stop near {args.object - args.stop:.0f} cm, then '
          f'{length*100*fs:.0f} cm around the {args.side} side. Side room needed: {args.width/2 + args.margin + 20:.0f} cm'
          + (' on BOTH sides (the drone decides which way in flight).' if args.side_mode == 'auto' else '.'))
    print('Waypoints (fwd, left cm): ' + ' -> '.join(f'({p[0]*100*fs:.0f}, {p[1]*100*fs:.0f})' for p in corners))
    if not args.fly:
        print('Dry run only. Add --fly to take off.')
        return

    cf_common.init()
    uri = cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'Connecting to {uri} ...')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    rec = {'time': stamp, 'onboard': True, 'quick': args.quick, 'object_cm': object_for_rec, 'width_cm': args.width, 'depth_cm': args.depth,
           'goal_cm': [args.goal, 0.0], 'side': args.side_mode, 'margin_cm': args.margin, 'slack_cm': args.slack, 'stop_cm': args.stop,
           'lead_s': args.lead, 'speed': args.speed, 'height': args.height, 'flow_scale': fs}
    log = None
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems:
            sys.exit('NOT READY: ' + '; '.join(problems))
        ef = OB.EfLog(scf)
        ef.start()
        try:
            rec['ai_deck_fps'] = round(OB.check_onboard(scf, ef), 1)
            OB.set_params(scf, args, enable=False)
            from accuracy_test import apply_gains, restore_gains
            from trajectory_test import fit_pieces, upload
            pieces, _ = fit_pieces(straight_timed)
            upload(scf.cf, pieces, args.height)
            changes = apply_gains(scf, args)
            try:
                log = fly(scf, ef, args, rec, straight_timed, goal)
            finally:
                try:
                    restore_gains(scf, changes)
                except Exception:
                    pass
        finally:
            ef.stop()
    t_move = rec.get('t_move', 0)
    rec['timing'] = OB.timing_summary(ef)
    rec['ef_rows'] = [[round(r[0] - t_move, 3)] + [round(v, 4) if isinstance(v, float) else v for v in r[1:]] for r in ef.rows]
    rec['ef_slices'] = [[round(r[0] - t_move, 3), r[1]] + list(r[2]) for r in ef.rows_s]
    rec['ef_lr'] = [[round(r[0] - t_move, 3), r[1], round(r[2], 1), round(r[3], 1)] for r in ef.rows_lr]
    GA.to_plot_format(rec, log, args)
    rec['measured_landing_cm'] = None
    if args.quick:
        args.object = None                                   # nothing was measured
        rec['real_obstacle_front_cm'] = None
    if log and rec.get('result') == 'went around and reached the goal' and not args.quick:
        from drift_test import ask_real
        real = ask_real((args.goal / 100, 0.0))
        if real:
            rec['measured_landing_cm'] = list(real)
            print(f'Real landing is {math.dist(real, (args.goal, 0)):.0f} cm from the goal.')
    out = os.path.join(HERE, f'goaround_onboard_{stamp}.json')
    json.dump(rec, open(out, 'w'), indent=1)
    print(f'Result: {rec.get("result")}. Saved {out}')
    print(f'Draw it:  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_plan.py {out}')


if __name__ == '__main__':
    main()
