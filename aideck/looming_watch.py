"""Helper for look_and_stop.py (runs in aideck-env): measures how fast the view ahead is GROWING.

When the drone flies at an object, the object gets bigger in the picture. The growth rate
("divergence", 1/s) equals speed / distance, so:  time to contact = 1 / divergence,
distance = speed / divergence. Works on ANY object with some texture/edges; a blank wall
gives nothing to track (reported as ok=false).

Tracks corner points in the centre of the picture (the drone's flight direction, at camera
height - the floor in the lower part of the picture is left out, it also "grows").
One JSON line per camera image on stdout:
  {"t": <unix time>, "ok": true, "div": 0.31, "n": 54, "dt": 0.30}
  {"t": <unix time>, "ok": false, "n": 3}
Shows the video with the tracked points and the time-to-contact; records it to Crazyflie/videos/.
"""
import argparse
import collections
import csv
import json
import os
import signal
import sys
import time

import cv2
import numpy as np

OUT = sys.stdout
sys.stdout = sys.stderr          # everything else printed goes to the terminal, not the data pipe

import stream                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW_S = 0.3                   # compare with the picture from this long ago (bigger, clearer growth)
MIN_POINTS = 12
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def roi(shape):
    """Centre of the picture: middle half across, from above centre to a little below it."""
    h, w = shape
    return int(w * 0.25), int(w * 0.75), int(h * 0.20), int(h * 0.58)


NEIGHBOURS = 6                   # compare each point with its 6 nearest tracked points ...
NEAR_PX = (10, 60)               # ... that are 10-60 px away (close enough to be on the same surface)
PERCENTILE = 75                  # report the growth of the fast-growing (= nearest) part of the view


def divergence(ref, cur, dt):
    """Growth rate (1/s) of the nearest surface in the centre region, between two pictures dt s apart.

    Real scenes hold things at many distances (railing, posters, wall behind), each growing at its
    own rate; one fit over all of them reads too far (~1.3x on the 2026-12-09 lab recordings).
    So growth is measured LOCALLY: for each point, how much the gaps to its nearest neighbours
    stretched (neighbours are almost always on the same surface). The 75th percentile of those
    local rates picks the nearer surfaces (tested on recordings: 1.05x bench, 0.99x flight).
    """
    x0, x1, y0, y1 = roi(ref.shape)
    mask = np.zeros_like(ref)
    mask[y0:y1, x0:x1] = 255
    p0 = cv2.goodFeaturesToTrack(ref, maxCorners=300, qualityLevel=0.005, minDistance=4, mask=mask, blockSize=5)
    if p0 is None or len(p0) < MIN_POINTS:
        return None, 0 if p0 is None else len(p0), None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(ref, cur, p0, None, **LK)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(cur, ref, p1, None, **LK)        # track back: drop bad points
    good = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm(p0 - pb, axis=2).ravel() < 0.7)
    a, b = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
    if len(a) < MIN_POINTS:
        return None, len(a), None
    gaps = np.linalg.norm(a[:, None] - a[None], axis=2)
    np.fill_diagonal(gaps, np.inf)
    rates, used = [], []
    for i in range(len(a)):
        nb = [j for j in np.argsort(gaps[i])[:NEIGHBOURS] if NEAR_PX[0] <= gaps[i, j] <= NEAR_PX[1]]
        if len(nb) < 3:
            continue
        rates.append(np.median([np.log(np.linalg.norm(b[i] - b[j]) / gaps[i, j]) / dt for j in nb]))
        used.append(i)
    if len(rates) < 8:
        return None, len(rates), None
    return float(np.percentile(rates, PERCENTILE)), len(rates), (a[used].reshape(-1, 1, 2), b[used].reshape(-1, 1, 2))


def _stop(*_):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _stop)        # the flight script ends us with SIGTERM: still close the video
    signal.signal(signal.SIGINT, _stop)
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default=stream.HOST)
    args = ap.parse_args()
    hist = collections.deque()
    video = raw = None
    os.makedirs(os.path.join(os.path.dirname(HERE), 'videos'), exist_ok=True)
    vpath = os.path.join(os.path.dirname(HERE), 'videos', time.strftime('look_stop_%Y%m%d_%H%M%S.mp4'))
    rawpath = vpath[:-4] + '_raw.mp4'                    # plain camera images, for re-analysis
    logf = open(vpath[:-4] + '.csv', 'w', newline='')
    logw = csv.writer(logf)
    logw.writerow(['time', 'ok', 'div', 'points', 'dt'])
    try:
        for img in stream.frames(restart=False, host=args.host):
            t = time.time()
            hist.append((t, img))
            while len(hist) > 2 and t - hist[1][0] >= WINDOW_S:
                hist.popleft()
            view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            x0, x1, y0, y1 = roi(img.shape)
            cv2.rectangle(view, (x0, y0), (x1, y1), (160, 160, 160), 1)
            msg = {'t': t, 'ok': False, 'n': 0}
            t_ref, ref = hist[0]
            dt = t - t_ref
            if dt >= WINDOW_S * 0.6:
                div, n, pts = divergence(ref, img, dt)
                msg['n'] = n
                if div is not None:
                    msg.update(ok=True, div=round(div, 4), dt=round(dt, 3))
                    for p, q in zip(*pts):
                        cv2.line(view, tuple(p.ravel().astype(int)), tuple(q.ravel().astype(int)), (0, 255, 0), 1)
                    ttc = 1 / div if div > 0.02 else float('inf')
                    colour = (0, 0, 255) if ttc < 3 else (0, 255, 255)
                    cv2.putText(view, f'contact in {ttc:.1f} s' if ttc < 99 else 'not approaching', (5, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
                else:
                    cv2.putText(view, f'too little texture ({n} pts)', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (0, 0, 255), 1)
            OUT.write(json.dumps(msg) + '\n'); OUT.flush()
            logw.writerow([f'{t:.3f}', int(msg['ok']), msg.get('div', ''), msg['n'], msg.get('dt', '')])
            if video is None:
                video = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*'mp4v'), 10, view.shape[1::-1])
                raw = cv2.VideoWriter(rawpath, cv2.VideoWriter_fourcc(*'mp4v'), 10, view.shape[1::-1], False)
            video.write(view)
            raw.write(img)
            if os.environ.get('SEE_STOP_HEADLESS'):
                continue
            cv2.imshow('Look and stop (Q = quit and land)',
                       cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        logf.close()
        if video is not None:
            video.release()
            raw.release()
            print(f'Camera video saved: {vpath}')
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
