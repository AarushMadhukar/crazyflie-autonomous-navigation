"""Plan a path around known obstacles (boxes) and fly it.

All distances in cm, measured from the start mark: forward = along the drone's arrow,
left = to the drone's left (right is negative).

  # dry run: plan only, saves plan_<time>.json - draw it with plot_plan.py
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/plan_path.py --goal 150,0 --box 75,0,30,30

  # fly it
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/plan_path.py --goal 150,0 --box 75,0,30,30 --fly

  --box FWD,LEFT,WIDTH,DEPTH   a box centred at FWD,LEFT with WIDTH (left-right) and DEPTH
                               (forward-back) in cm. Repeat --box for more boxes.
  --margin 25                  keep the drone's centre at least this far from any box (cm)
  --area=-30,200,-100,100      allowed flying area: fwd_min,fwd_max,left_min,left_max (cm)
                               (write it with = because it starts with a minus sign)

How it works: the area becomes a grid of 5 cm squares, every square closer than the
margin to a box is blocked, A* finds the shortest free route, the route is straightened
and its corners rounded, and it is uploaded as a smooth trajectory like the circle.
"""
import argparse
import heapq
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 0.05          # grid square size (m)
DT = 0.02
RAMP_S = 1.5         # speed up / slow down time (s)


# ---------------------------------------------------------------- geometry
def box_dist(p, box):
    """Distance (m) from point p=(x,y) to the edge of an axis-aligned box (0 inside)."""
    cx, cy, w, d = box                  # w = left-right size, d = forward-back size
    dx = max(abs(p[0] - cx) - d / 2, 0.0)
    dy = max(abs(p[1] - cy) - w / 2, 0.0)
    return math.hypot(dx, dy)


def clearance(p, boxes):
    return min((box_dist(p, b) for b in boxes), default=float('inf'))


def in_area(p, area):
    return area[0] <= p[0] <= area[1] and area[2] <= p[1] <= area[3]


# ---------------------------------------------------------------- planning
class Grid:
    def __init__(self, area, boxes, margin):
        self.area, self.boxes, self.margin = area, boxes, margin
        self.nx = int(round((area[1] - area[0]) / CELL)) + 1
        self.ny = int(round((area[3] - area[2]) / CELL)) + 1
        self.free = np.ones((self.nx, self.ny), bool)
        for i in range(self.nx):
            for j in range(self.ny):
                if clearance(self.pos((i, j)), boxes) < margin:
                    self.free[i, j] = False

    def pos(self, c):
        return (self.area[0] + c[0] * CELL, self.area[2] + c[1] * CELL)

    def cell(self, p):
        return (int(round((p[0] - self.area[0]) / CELL)), int(round((p[1] - self.area[2]) / CELL)))

    def ok(self, p):
        return in_area(p, self.area) and clearance(p, self.boxes) >= self.margin


def astar(g, start, goal):
    """Shortest 8-connected route of grid cells from start to goal, or None."""
    s, t = g.cell(start), g.cell(goal)
    h = lambda c: math.hypot(c[0] - t[0], c[1] - t[1])
    openq = [(h(s), 0.0, s)]
    came, cost = {s: None}, {s: 0.0}
    steps = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    while openq:
        _, c, cur = heapq.heappop(openq)
        if cur == t:
            route = []
            while cur is not None:
                route.append(cur); cur = came[cur]
            return [g.pos(c) for c in reversed(route)]
        if c > cost[cur]:
            continue
        for dx, dy, step in steps:
            n = (cur[0] + dx, cur[1] + dy)
            if not (0 <= n[0] < g.nx and 0 <= n[1] < g.ny) or not g.free[n]:
                continue
            if dx and dy and not (g.free[cur[0] + dx, cur[1]] and g.free[cur[0], cur[1] + dy]):
                continue                                   # don't cut a blocked corner
            nc = c + step
            if nc < cost.get(n, float('inf')):
                cost[n], came[n] = nc, cur
                heapq.heappush(openq, (nc + h(n), nc, n))
    return None


def line_ok(g, a, b):
    n = max(2, int(math.dist(a, b) / 0.01))
    return all(g.ok((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)) for k in range(n + 1))


def straighten(g, pts):
    """Keep only the turning points needed: jump to the furthest point still in direct view."""
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not line_ok(g, pts[i], pts[j]):
            j -= 1
        out.append(pts[j]); i = j
    return out


def chaikin(pts, n):
    pts = np.array(pts)
    for _ in range(n):
        new = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            new += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        new.append(pts[-1])
        pts = np.array(new)
    return pts


def densify(pts, step=0.01):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.array(out)


def plan(start, goal, boxes, margin, area):
    """Return (corner waypoints, smooth dense path) or raise ValueError.

    Plans with a little extra clearance so the corners have room to be rounded, then
    checks the rounded path against the real margin. Picks the roundest safe path.
    """
    for name, p in (('start', start), ('goal', goal)):
        if not in_area(p, area):
            raise ValueError(f'the {name} is outside the flying area')
        if clearance(p, boxes) < margin:
            raise ValueError(f'the {name} is closer than {margin*100:.0f} cm to a box')
    g_real = Grid.__new__(Grid); g_real.area, g_real.boxes, g_real.margin = area, boxes, margin
    best = None
    for extra in (0.12, 0.08, 0.04, 0.0):
        g = Grid(area, boxes, margin + extra)
        # near the start and goal only the real margin applies, so the path can leave/arrive directly
        for i in range(g.nx):
            for j in range(g.ny):
                q = g.pos((i, j))
                if not g.free[i, j] and min(math.dist(q, start), math.dist(q, goal)) < extra + 0.2 \
                        and clearance(q, boxes) >= margin:
                    g.free[i, j] = True
        route = astar(g, start, goal)
        if route is None:
            continue
        route[0], route[-1] = start, goal
        class Relaxed:            # same rule as the grid: extra clearance, except near start/goal
            @staticmethod
            def ok(q, ex=extra):
                if not in_area(q, area):
                    return False
                c = clearance(q, boxes)
                return c >= margin + ex or (c >= margin and min(math.dist(q, start), math.dist(q, goal)) < ex + 0.2)
        corners = straighten(Relaxed, route)
        if not all(line_ok(g_real, a, b) for a, b in zip(corners[:-1], corners[1:])):
            corners = straighten(g_real, route)
        for n in (5, 4, 3, 2, 1, 0):
            smooth = densify(chaikin(corners, n))
            if all(g_real.ok(q) for q in smooth):
                length = float(np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum())
                if best is None or n > best[0] or (n == best[0] and length < best[1]):
                    best = (n, length, corners, smooth)
                break
        if best and best[0] >= 4:
            break
    if best is None:
        raise ValueError('no free path - the boxes block the way (try a smaller --margin or bigger --area)')
    return best[2], best[3]


def timing(path, speed):
    """Time-stamp the path: smooth speed-up, constant speed, smooth slow-down."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    v = min(speed, L / RAMP_S)                      # short paths: lower top speed
    t_total = 2 * RAMP_S + (L - v * RAMP_S) / v
    ts = np.arange(0, t_total + DT / 2, DT)
    vt = np.where(ts < RAMP_S, v * 0.5 * (1 - np.cos(np.pi * ts / RAMP_S)),
         np.where(ts > t_total - RAMP_S, v * 0.5 * (1 - np.cos(np.pi * (t_total - ts) / RAMP_S)), v))
    st = np.concatenate([[0], np.cumsum((vt[1:] + vt[:-1]) / 2 * DT)])
    st *= L / st[-1]
    x, y = np.interp(st, s, path[:, 0]), np.interp(st, s, path[:, 1])
    return np.column_stack([ts, x, y]), L


# ---------------------------------------------------------------- flying
def fly(scf, timed, pieces, args, goal):
    import cf_common
    from accuracy_test import PositionLog, LinkLost, wait
    from trajectory_test import TRAJ_ID
    cf = scf.cf
    hl = cf.high_level_commander
    log = PositionLog(scf)
    log.cfg.start()
    t_start, est_goal = None, None
    try:
        print(f'Taking off to {args.height} m ...')
        t_to = time.time()
        cf_common.takeoff(scf, args.brushless, args.height, 2.0,
                          lambda: log.samples[-1][3] if log.samples else 0.0, lambda: wait(log, 0.01))
        wait(log, max(0.0, 5.0 - (time.time() - t_to)))
        if log.samples[-1][3] < args.height - 0.15:
            raise cf_common.TakeoffFailed('did not reach flying height - not starting the path')
        hl.go_to(0.0, 0.0, args.height, 0.0, 1.5)
        wait(log, 2.0)
        print(f'Flying the planned path ({timed[-1, 0]:.0f} s) ...')
        t_start = time.time()
        hl.start_trajectory(TRAJ_ID, 1.0, relative_position=False)
        wait(log, timed[-1, 0] + 1.0)
        t0 = time.time()
        wait(log, 1.5)
        est_goal = log.mean_since(t0)
        print(f'At the goal. Drone thinks it is at {est_goal[0]*100:.1f} forward, {est_goal[1]*100:.1f} left. Landing ...')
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
    return log, t_start, est_goal


def parse_pair(s, n):
    v = [float(x) for x in s.replace(' ', '').split(',')]
    if len(v) != n:
        raise argparse.ArgumentTypeError(f'expected {n} numbers separated by commas, got "{s}"')
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--goal', required=True, type=lambda s: parse_pair(s, 2), help='FWD,LEFT in cm')
    ap.add_argument('--box', action='append', default=[], type=lambda s: parse_pair(s, 4),
                    help='FWD,LEFT,WIDTH,DEPTH in cm (repeatable)')
    ap.add_argument('--margin', type=float, default=25.0, help='cm (default 25)')
    ap.add_argument('--area', type=lambda s: parse_pair(s, 4), default=[-30, 200, -100, 100],
                    help='fwd_min,fwd_max,left_min,left_max in cm')
    ap.add_argument('--speed', type=float, default=0.2, help='m/s (default 0.2)')
    ap.add_argument('--height', type=float, default=0.5)
    ap.add_argument('--fly', action='store_true')
    ap.add_argument('--vel-gain', type=float, default=0.8)
    ap.add_argument('--pos-gain', type=float, default=1.0)
    ap.add_argument('--set', action='append', metavar='PARAM=VALUE')
    ap.add_argument('--brushless', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if not 0.05 <= args.speed <= 0.4 or not 0.3 <= args.height <= 1.0 or not 10 <= args.margin <= 60:
        sys.exit('Keep --speed 0.05-0.4 m/s, --height 0.3-1.0 m, --margin 10-60 cm.')

    goal = (args.goal[0] / 100, args.goal[1] / 100)
    boxes = [(b[0] / 100, b[1] / 100, b[2] / 100, b[3] / 100) for b in args.box]
    area = [a / 100 for a in args.area]
    margin = args.margin / 100
    try:
        corners, smooth = plan((0.0, 0.0), goal, boxes, margin, area)
    except ValueError as e:
        sys.exit(f'Cannot plan: {e}')
    timed, length = timing(smooth, args.speed)
    from trajectory_test import fit_pieces
    pieces, fit_err = fit_pieces(timed)
    closest = min(clearance(p, boxes) for p in timed[:, 1:3]) if boxes else float('inf')

    print(f'Planned path: {length*100:.0f} cm long, {timed[-1, 0]:.0f} s at up to {args.speed} m/s, '
          f'{len(corners) - 2} turn(s).')
    print('Waypoints (fwd, left cm): ' + ' -> '.join(f'({p[0]*100:.0f}, {p[1]*100:.0f})' for p in corners))
    if boxes:
        print(f'Closest approach to a box edge: {closest*100:.0f} cm (margin {args.margin:.0f} cm).')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = os.path.join(HERE, f'plan_{stamp}.json')
    k = 1
    while os.path.exists(out):
        k += 1; out = os.path.join(HERE, f'plan_{stamp}_{k}.json')
    record = {'time': stamp, 'goal_cm': args.goal, 'boxes_cm': args.box, 'margin_cm': args.margin,
              'area_cm': args.area, 'speed': args.speed, 'height': args.height,
              'corners': [[float(a), float(b)] for a, b in corners],
              'path': timed[::5, 1:3].round(4).tolist(), 'flown': None, 'measured_landing_cm': None}
    if fit_err > 0.005:
        sys.exit(f'Path too long for the drone\'s trajectory memory (fit error {fit_err*1000:.0f} mm) - '
                 'use a closer goal or a higher --speed.')
    if not args.fly:
        json.dump(record, open(out, 'w'), indent=1)
        print(f'Saved {out}\nDraw it:  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_plan.py\n'
              'Dry run only. Add --fly to take off.')
        return

    import cf_common
    from accuracy_test import apply_gains, restore_gains
    from trajectory_test import upload
    from drift_test import ask_real
    cf_common.init()
    uri = cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')
    print(f'Connecting to {uri} ...')
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)
        if problems:
            sys.exit('NOT READY: ' + '; '.join(problems))
        print('Uploading the path ...')
        upload(scf.cf, pieces, args.height)
        print('Controller settings:')
        changes = apply_gains(scf, args)
        try:
            log, t_start, est_goal = fly(scf, timed, pieces, args, goal)
        finally:
            try:
                restore_gains(scf, changes)
            except Exception:
                pass
    record['flown'] = [[round(s[1], 4), round(s[2], 4), round(s[3], 4)] for s in log.samples]
    if t_start:
        est = np.array([s[1:3] for s in log.samples if t_start <= s[0] <= t_start + timed[-1, 0]])
        if len(est):
            dev = np.array([np.min(np.linalg.norm(timed[:, 1:3] - p, axis=1)) for p in est]) * 100
            near = min(clearance(p, boxes) for p in est) * 100 if boxes else float('nan')
            print(f'\nResult (drone\'s own estimate): distance from the planned path mean {dev.mean():.1f} cm, '
                  f'max {dev.max():.1f} cm; closest it came to a box edge: {near:.0f} cm.')
            record['path_dev_mean_cm'], record['path_dev_max_cm'] = round(float(dev.mean()), 1), round(float(dev.max()), 1)
            record['closest_box_cm'] = round(float(near), 1)
    if est_goal:
        real = ask_real(goal)
        if real:
            record['measured_landing_cm'] = list(real)
            print(f'Real landing is {math.dist(real, (goal[0]*100, goal[1]*100)):.1f} cm from the goal.')
    json.dump(record, open(out, 'w'), indent=1)
    print(f'Saved {out}\nDraw it:  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_plan.py')


if __name__ == '__main__':
    main()
