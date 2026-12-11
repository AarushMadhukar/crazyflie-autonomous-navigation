"""See ArUco markers with the AI deck camera and measure how far away they are.

Join "WiFi streaming example" first, then:
  ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/aruco_distance.py
  (add --size 120 with the black-square size you measured on the print, in mm)

For every marker it sees it shows (in the window and in Terminal):
  ahead  = distance straight in front of the camera (cm)
  side   = how far left (+) or right (-) of the camera's centre line (cm)
  up     = how far above (+) or below (-) the camera (cm)
Press R to record the current reading (saved to aruco_readings.csv with a number),
S to save a snapshot, Q to quit.

MARKER ON THIS SCREEN (no printer, no keyboard needed):
  1) ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/aruco_distance.py --screen
     shows marker ID 0 full-screen: measure its black square with a ruler (mm), press Esc.
  2) ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/aruco_distance.py --screen --size 150
     Hold the drone still ~2 s at each test distance: the reading is RECORDED AUTOMATICALLY when
     it is steady, and spoken ("Recorded: fifty one centimetres"). Then move to the next distance.
     Esc on the marker, or Ctrl-C, ends.
"""
import argparse
import csv
import subprocess
import json
import os
import time

import cv2
import numpy as np

from stream import frames

HERE = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(HERE, 'camera_calib.json')
READINGS = os.path.join(HERE, 'aruco_readings.csv')


def load_calib(shape):
    if os.path.exists(CALIB):
        c = json.load(open(CALIB))
        return np.array(c['K']), np.array(c['dist']), True
    # rough guess until calibrated (AI deck camera ~ 87 deg horizontal field of view)
    h, w = shape
    f = (w / 2) / np.tan(np.radians(87 / 2))
    print('!! No camera_calib.json yet - distances are ROUGH. Run calibrate_camera.py first.')
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), np.zeros(5), False


MARKER_WIN = 'ArUco marker (Esc = stop)'
_say = [None]


def say(text):
    p = _say[0]
    if p is not None and p.poll() is None:
        return
    try:
        _say[0] = subprocess.Popen(['say', '-r', '190', text])
    except Exception:
        pass


def marker_screen():
    """Full-screen marker ID 0, as large as fits. Returns (image, y where the status text goes)."""
    cv2.namedWindow(MARKER_WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(MARKER_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(MARKER_WIN, np.full((200, 200), 255, np.uint8))
    cv2.waitKey(300)
    _, _, w, h = cv2.getWindowImageRect(MARKER_WIN)
    w, h = max(w, 800), max(h, 500)
    side = int(0.78 * min(w, h))
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, side)
    img = np.full((h, w), 255, np.uint8)
    x0, y0 = (w - side) // 2, (h - side) // 2 - int(0.04 * h)
    img[y0:y0 + side, x0:x0 + side] = mk
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), y0 + side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=float, default=None, help='black square size in mm (default 120 on paper)')
    ap.add_argument('--screen', action='store_true', help='show the marker full-screen here, auto-record, speak')
    ap.add_argument('--no-restart', action='store_true')
    ap.add_argument('--host', default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    screen_img = text_y = None
    if args.screen:
        screen_img, text_y = marker_screen()
        if args.size is None:              # step 1: just show it so it can be measured
            img = screen_img.copy()
            cv2.putText(img, 'Measure the BLACK square side to side with a ruler (mm), then press Esc. '
                        'Run again with --screen --size <mm>.', (20, text_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
            say('Measure the black square with a ruler, then press escape.')
            while True:
                cv2.imshow(MARKER_WIN, img)
                if (cv2.waitKey(100) & 0xFF) in (27, ord('q')):
                    break
            cv2.destroyAllWindows()
            return
        say('Marker distance test. Waiting for the camera.')
    if args.size is None:
        args.size = 120.0
    steady, last_rec_z, last_rec_t, last_seen_say = [], None, 0.0, 0.0
    s = args.size / 1000.0
    objp = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    K = dist = None
    last_print, n_rec, fps_t, fps_n, fps = 0.0, 0, time.time(), 0, 0.0
    current = []
    if os.path.exists(READINGS):
        n_rec = sum(1 for _ in open(READINGS)) - 1
    try:
      for img in frames(restart=not args.no_restart, **({'host': args.host} if args.host else {})):
        if K is None:
            K, dist, calibrated = load_calib(img.shape)
        fps_n += 1
        if time.time() - fps_t >= 1.0:
            fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()
        corners, ids, _ = det.detectMarkers(img)
        view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        current = []
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(view, corners, ids)
            for c, mid in zip(corners, ids.ravel()):
                ok, rvec, tvec = cv2.solvePnP(objp, c.reshape(4, 2), K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                x, y, z = tvec.ravel() * 100           # camera: x right, y down, z ahead (cm)
                current.append((int(mid), z, -x, -y))
                cv2.drawFrameAxes(view, K, dist, rvec, tvec, s / 2, 1)
                p = c.reshape(4, 2).min(0).astype(int)
                cv2.putText(view, f'{z:.0f}cm', (int(p[0]), max(10, int(p[1]) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(view, f'{fps:.0f} fps', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        if current and time.time() - last_print > 0.5:
            print('  '.join(f'ID {m}: ahead {z:5.1f} cm, side {sd:+5.1f} cm, up {u:+5.1f} cm'
                            for m, z, sd, u in current), flush=True)
            last_print = time.time()
        if args.screen:
            now = time.time()
            z0 = min((z for m, z, sd, u in current), default=None)
            if z0 is None:
                steady = []
                if now - last_seen_say > 10:
                    say('I cannot see the marker.')
                    last_seen_say = now
            else:
                steady = [(t, z) for t, z in steady if now - t < 2.0] + [(now, z0)]
                zs = [z for _, z in steady]
                if (len(zs) >= 4 and now - steady[0][0] > 1.4 and max(zs) - min(zs) < 0.03 * np.median(zs)
                        and (last_rec_z is None or abs(np.median(zs) - last_rec_z) > 8 or now - last_rec_t > 15)):
                    zm = float(np.median(zs)); m, _, sd, u = min(current, key=lambda c: c[1])
                    new = not os.path.exists(READINGS)
                    with open(READINGS, 'a', newline='') as f:
                        w = csv.writer(f)
                        if new:
                            w.writerow(['n', 'time', 'id', 'ahead_cm', 'side_cm', 'up_cm', 'calibrated'])
                        n_rec += 1
                        w.writerow([n_rec, time.strftime('%H:%M:%S'), m, round(zm, 1), round(sd, 1), round(u, 1), calibrated])
                    print(f'  RECORDED #{n_rec}: ahead {zm:.1f} cm', flush=True)
                    say(f'Recorded: {zm:.0f} centimetres.')
                    last_rec_z, last_rec_t, steady = zm, now, []
            img2 = screen_img.copy()
            msg = (f'camera says {z0:.0f} cm' if z0 is not None else 'marker NOT seen') + \
                  f'   |   recorded so far: {n_rec}   |   hold still ~2 s to record   |   Esc = stop'
            cv2.putText(img2, msg, (20, text_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 140, 0) if z0 is not None else (0, 0, 200), 2)
            cv2.imshow(MARKER_WIN, img2)
            if (cv2.waitKey(1) & 0xFF) in (27, ord('q')):
                break
            continue
        cv2.imshow('ArUco distance (R = record, S = snapshot, Q = quit)',
                   cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            if not current:
                print('  (no marker in view - nothing recorded)')
            else:
                new = not os.path.exists(READINGS)
                with open(READINGS, 'a', newline='') as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(['n', 'time', 'id', 'ahead_cm', 'side_cm', 'up_cm', 'calibrated'])
                    for m, z, sd, u in current:
                        n_rec += 1
                        w.writerow([n_rec, time.strftime('%H:%M:%S'), m, round(z, 1), round(sd, 1),
                                    round(u, 1), calibrated])
                        print(f'  RECORDED #{n_rec}: ID {m} ahead {z:.1f} cm - write down the tape-measure distance!')
        if key == ord('s'):
            os.makedirs(os.path.join(HERE, 'snapshots'), exist_ok=True)
            pth = os.path.join(HERE, 'snapshots', time.strftime('aruco_%H%M%S.png'))
            cv2.imwrite(pth, view); print(f'  Saved {pth}')
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    if args.screen:
        say(f'Done. {n_rec} readings recorded.')


if __name__ == '__main__':
    main()
