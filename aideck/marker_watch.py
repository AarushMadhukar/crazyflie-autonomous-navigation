"""Helper for see_and_stop.py (runs in aideck-env): watches the AI deck video for ArUco markers.

Writes one JSON line per camera image to stdout:
  {"t": <unix time>, "seen": true, "id": 0, "ahead": 83.2, "side": -4.1}   (cm, nearest marker)
  {"t": <unix time>, "seen": false}
Shows the video with the reading drawn on it, and records it to Crazyflie/videos/.
Closing the window (Q) ends the stream, which makes see_and_stop.py land.
"""
import argparse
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
from aruco_distance import load_calib   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _stop(*_):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _stop)        # the flight script ends us with SIGTERM: still close the video
    signal.signal(signal.SIGINT, _stop)
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=float, default=120.0, help='marker black square in mm')
    ap.add_argument('--id', type=int, default=None, help='only this marker ID (default: any)')
    ap.add_argument('--stop', type=float, default=None, help='stop distance in cm, drawn on screen')
    ap.add_argument('--host', default=stream.HOST)
    args = ap.parse_args()
    s = args.size / 1000.0
    objp = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    K = dist = video = None
    os.makedirs(os.path.join(os.path.dirname(HERE), 'videos'), exist_ok=True)
    vpath = os.path.join(os.path.dirname(HERE), 'videos', time.strftime('see_stop_%Y%m%d_%H%M%S.mp4'))
    try:
        for img in stream.frames(restart=False, host=args.host):
            t = time.time()
            if K is None:
                K, dist, _ = load_calib(img.shape)
            corners, ids, _ = det.detectMarkers(img)
            view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            best = None
            if ids is not None and len(corners):
                cv2.aruco.drawDetectedMarkers(view, corners, ids)
                for c, mid in zip(corners, ids.ravel()):
                    if args.id is not None and mid != args.id:
                        continue
                    ok, _, tvec = cv2.solvePnP(objp, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    if ok and tvec[2, 0] > 0:
                        x, _, z = tvec.ravel() * 100
                        if best is None or z < best['ahead']:
                            best = {'id': int(mid), 'ahead': round(float(z), 1), 'side': round(float(-x), 1)}
            msg = {'t': t, 'seen': best is not None}
            if best:
                msg.update(best)
                colour = (0, 0, 255) if args.stop and best['ahead'] <= args.stop else (0, 255, 255)
                cv2.putText(view, f"{best['ahead']:.0f} cm", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
            else:
                cv2.putText(view, 'no marker', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            OUT.write(json.dumps(msg) + '\n'); OUT.flush()
            if video is None:
                video = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*'mp4v'), 10, view.shape[1::-1])
            video.write(view)
            if os.environ.get('SEE_STOP_HEADLESS'):
                continue
            cv2.imshow('See and stop (Q = quit and land)',
                       cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if video is not None:
            video.release()
            print(f'Camera video saved: {vpath}')
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
