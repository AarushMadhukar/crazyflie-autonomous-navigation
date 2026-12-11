"""Calibrate the AI deck camera with a checkerboard (needed to measure distances, e.g. ArUco markers).

EASIEST - board on THIS screen, with spoken guidance (no printer, no second window):
  Join "WiFi streaming example", then:
  ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/calibrate_camera.py --square 25.5 --screen
  (--square = one black square measured on the screen with a ruler, in mm; measure it once with
   show_checkerboard.py - the board here is drawn exactly the same size)

  The board fills the screen; progress is written in the white margin under it and SPOKEN.
  Hold the DRONE 50-90 cm from the screen and follow the voice: it says which way to turn the
  drone's nose so the board lands in each part of the camera picture (map, top-right of the
  screen: green = done), then which way to tilt it (left/right/up/down, ~30 deg).
  "Tink" = photo taken, "Glass" = finished. Esc or Q on the board, or Ctrl-C, ends early.

Printed board instead: no --screen; a video window shows the camera with the corners drawn.

Saves camera_calib.json only if the photos were varied enough (tilt + picture coverage + a
believable focal length); otherwise camera_calib_REJECTED_<time>.json with the reasons.
Photos are kept in calib_photos/<time>/.
"""
import argparse
import json
import os
import subprocess
import time

import cv2
import numpy as np

from stream import frames

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERN = (8, 5)                     # inner corners of the 9 x 6 square board
COLS, ROWS = 9, 6
N_PHOTOS = 30
BOARD_WIN = 'Calibration board (Esc / Q = stop)'
# rough lens guess, only to judge tilt / position while guiding (the calibration finds the real one)
K_GUESS = np.array([[180.0, 0, 162], [0, 180.0, 122], [0, 0, 1]])

REGIONS = {'top left': (0, 0), 'top right': (2, 0), 'bottom left': (0, 2), 'bottom right': (2, 2),
           'middle': (1, 1), 'left edge': (0, 1), 'right edge': (2, 1), 'top': (1, 0), 'bottom': (1, 2)}
TILTS = ('left', 'right', 'up', 'down')


def sound(name):
    try:
        subprocess.Popen(['afplay', f'/System/Library/Sounds/{name}.aiff'])
    except Exception:
        pass


_say_proc = [None]


def say(text):
    """Speak (skipped if still speaking - never queue up stale instructions)."""
    p = _say_proc[0]
    if p is not None and p.poll() is None:
        return
    try:
        _say_proc[0] = subprocess.Popen(['say', '-r', '190', text])
    except Exception:
        pass


def board_image(w, h):
    """Same board as show_checkerboard.py: 9 x 6 squares, as big as fits, half a square of border."""
    sq = int(min(w / (COLS + 1), h / (ROWS + 1)))
    img = np.full((h, w), 255, np.uint8)
    x0, y0 = (w - COLS * sq) // 2, (h - ROWS * sq) // 2
    for r in range(ROWS):
        for c in range(COLS):
            if (r + c) % 2 == 0:
                img[y0 + r * sq:y0 + (r + 1) * sq, x0 + c * sq:x0 + (c + 1) * sq] = 0
    return img, sq, y0 + ROWS * sq


def classify(corners, obj, size):
    """Where the board is in the picture (3x3 cell) and which way it is tilted (rough)."""
    c = corners.reshape(-1, 2).mean(0)
    cell = (min(2, int(3 * c[0] / size[0])), min(2, int(3 * c[1] / size[1])))
    ok, rv, _ = cv2.solvePnP(obj, corners, K_GUESS, None)
    tilt = set()
    if ok:
        n = cv2.Rodrigues(rv)[0][:, 2]          # board normal in camera coordinates
        n = n if n[2] < 0 else -n               # pointing back toward the camera
        yaw, pitch = np.degrees(np.arctan2(n[0], -n[2])), np.degrees(np.arctan2(n[1], -n[2]))
        if yaw > 15: tilt.add('left')
        if yaw < -15: tilt.add('right')
        if pitch > 15: tilt.add('up')
        if pitch < -15: tilt.add('down')
    return cell, tilt


# which way to TURN THE DRONE'S NOSE so the board appears in that part of the camera picture
# (turning the nose right moves the board LEFT in the picture; nose down moves it UP)
ACTIONS = {(0, 0): 'right and down', (1, 0): 'down', (2, 0): 'left and down',
           (0, 1): 'right', (1, 1): 'straight at the board', (2, 1): 'left',
           (0, 2): 'right and up', (1, 2): 'up', (2, 2): 'left and up'}
ORDER = [(0, 0), (2, 0), (0, 2), (2, 2), (1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]


def next_hint(cells, tilts):
    for cell in ORDER:
        if cell not in cells:
            act = ACTIONS[cell]
            if cell == (1, 1):
                return 'Point the drone straight at the board.'
            return f'Turn the drone nose {act}, until the board is near the edge of the camera view.'
    for t in TILTS:
        if t not in tilts:
            return f'Now tilt the drone {t}, about thirty degrees, keeping the whole board in view.'
    return 'Good. Keep turning and tilting between photos.'


def draw_map(img, cells, x, y, s=26):
    """Small 3x3 map of the camera picture: green = done."""
    for cy in range(3):
        for cx in range(3):
            col = (0, 170, 0) if (cx, cy) in cells else (200, 200, 200)
            cv2.rectangle(img, (x + cx * s, y + cy * s), (x + (cx + 1) * s - 3, y + (cy + 1) * s - 3), col, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--square', type=float, default=20.0, help='square size in mm (measured on paper or screen)')
    ap.add_argument('--screen', action='store_true', help='draw the board full-screen here, with on-board progress and voice')
    ap.add_argument('--headless', action='store_true', help='no window at all; sounds only (board shown elsewhere)')
    ap.add_argument('--no-restart', action='store_true')
    ap.add_argument('--host', default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    photo_dir = os.path.join(HERE, 'calib_photos', time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(photo_dir, exist_ok=True)
    obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * args.square / 1000.0
    obj_pts, img_pts, last_t, last_c = [], [], 0.0, None
    cells, tilts = set(), set()
    size = None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    last_status = last_hint_t = 0.0
    hint = 'Hold the drone so its camera sees the whole board.'

    board = None
    if args.screen:
        cv2.namedWindow(BOARD_WIN, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(BOARD_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow(BOARD_WIN, np.full((200, 200), 255, np.uint8))
        cv2.waitKey(300)
        _, _, bw, bh = cv2.getWindowImageRect(BOARD_WIN)
        board, sq_px, text_y = board_image(max(bw, 800), max(bh, 500))
        say('Calibration. Waiting for the camera.')

    def show_board(status, seen):
        if board is None:
            return False
        img = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        y = text_y + max(18, (img.shape[0] - text_y) // 2)
        cv2.putText(img, status, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 0) if seen else (0, 0, 200), 2)
        draw_map(img, cells, img.shape[1] - 100, 10)        # top-right corner, outside the board
        cv2.imshow(BOARD_WIN, img)
        return (cv2.waitKey(1) & 0xFF) in (ord('q'), 27)

    print(f'Photos taken: 0/{N_PHOTOS}')
    try:
        for img in frames(restart=not args.no_restart, **({'host': args.host} if args.host else {})):
            size = img.shape[::-1]
            found, corners = cv2.findChessboardCornersSB(img, PATTERN, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
            if not found:
                found, corners = cv2.findChessboardCorners(
                    img, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
                if found:
                    corners = cv2.cornerSubPix(img, corners, (5, 5), (-1, -1), crit)
            view = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if found:
                corners = corners.astype(np.float32)
                cv2.drawChessboardCorners(view, PATTERN, corners, found)
                cell, tilt = classify(corners, obj, size)
                new_info = cell not in cells or bool(tilt - tilts)
                moved = last_c is None or np.linalg.norm(corners.mean(0) - last_c.mean(0)) > 12 \
                    or abs(cv2.contourArea(corners[[0, PATTERN[0] - 1, -1, -PATTERN[0]]]) -
                           cv2.contourArea(last_c[[0, PATTERN[0] - 1, -1, -PATTERN[0]]])) > 400
                if time.time() - last_t > 1.0 and (new_info or moved):
                    obj_pts.append(obj); img_pts.append(corners)
                    cells.add(cell); tilts |= tilt
                    last_t, last_c = time.time(), corners
                    cv2.imwrite(os.path.join(photo_dir, f'{len(obj_pts):02d}.png'), img)
                    hint = next_hint(cells, tilts)
                    print(f'Photo {len(obj_pts)}/{N_PHOTOS}. {hint}', flush=True)
                    sound('Tink')
                    if args.screen and time.time() - last_hint_t > 4:
                        say(f'{len(obj_pts)}. {hint}')
                        last_hint_t = time.time()
                    view[:] = 255 - view
            if time.time() - last_status > 3.0:
                cv2.imwrite(os.path.join(photo_dir, 'latest_view.png'), img)
                print(f'  board {"SEEN" if found else "not seen"} | photos {len(obj_pts)}/{N_PHOTOS}', flush=True)
                if args.screen and not found and time.time() - last_hint_t > 8:
                    say('I cannot see the whole board. Move the drone back a little, or reduce glare.')
                    last_hint_t = time.time()
                last_status = time.time()
            done = len(obj_pts) >= N_PHOTOS
            if args.screen:
                status = (f'Photos {len(obj_pts)}/{N_PHOTOS} | board {"SEEN" if found else "NOT seen"} | '
                          f'picture parts {len(cells)}/9 | tilts {len(tilts)}/4 | {hint}')
                if show_board(status, found) or done:
                    break
                continue
            if args.headless:
                if done:
                    break
                continue
            cv2.putText(view, f'{len(obj_pts)}/{N_PHOTOS}', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if found else (0, 0, 255), 1)
            cv2.imshow('Calibration (Q = quit)', cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
            if (cv2.waitKey(1) & 0xFF) == ord('q') or done:
                break
    except KeyboardInterrupt:
        print('\nStopped early.')
    cv2.destroyAllWindows()
    sound('Glass')
    if len(obj_pts) < 10:
        print(f'Only {len(obj_pts)} photos - need at least 10. Run it again.')
        if args.screen:
            say('Not enough photos. Please run it again.')
        return
    print('Calculating ...')
    rms, K, dist, rvecs, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    # sanity checks: straight-on photos in one place cannot separate focal length from distance
    normals = [cv2.Rodrigues(r)[0][:, 2] for r in rvecs]
    spread = float(max(np.degrees(np.arccos(np.clip(abs(np.dot(n, normals[0])), -1, 1))) for n in normals))
    centres = np.array([c.reshape(-1, 2).mean(0) for c in img_pts], dtype=np.float64)
    cover_x = float((centres[:, 0].max() - centres[:, 0].min()) / size[0])
    cover_y = float((centres[:, 1].max() - centres[:, 1].min()) / size[1])
    problems = []
    if spread < 20:
        problems.append(f'the board was only tilted {spread:.0f} deg between photos (need 20-40 deg: tilt the drone left/right/up/down)')
    if cover_x < 0.3 or cover_y < 0.25:
        problems.append(f'the board stayed in one part of the picture (moved {cover_x*100:.0f}% across, {cover_y*100:.0f}% '
                        'up/down): put it in every part of the picture')
    if not 100 <= K[0, 0] <= 400:
        problems.append(f'focal length {K[0, 0]:.0f} px is not believable for this camera (expected ~150-300)')
    out = os.path.join(HERE, 'camera_calib.json')
    if problems:
        out = os.path.join(HERE, time.strftime('camera_calib_REJECTED_%Y%m%d_%H%M.json'))
        print('\n!! CALIBRATION NOT USED:')
        for pr in problems:
            print('   - ' + pr)
    json.dump({'date': time.strftime('%Y-%m-%d %H:%M'), 'image_size': [int(v) for v in size], 'rms_px': float(rms),
               'K': K.tolist(), 'dist': dist.ravel().tolist(), 'photos': len(obj_pts),
               'square_mm': args.square, 'board': 'screen' if (args.screen or args.headless) else 'paper',
               'tilt_range_deg': spread, 'coverage': [cover_x, cover_y], 'problems': problems,
               'photos_dir': photo_dir}, open(out, 'w'), indent=2)
    print(f'Calibration error: {rms:.2f} pixels (under ~0.8 is good, over 1.5 means redo it); '
          f'board tilt range {spread:.0f} deg; picture coverage {cover_x*100:.0f}% x {cover_y*100:.0f}%')
    print(f'Focal length {K[0, 0]:.0f} px, image centre ({K[0, 2]:.0f}, {K[1, 2]:.0f})')
    print(f'Saved {out}')
    if args.screen:
        say('Calibration finished. ' + ('It looks good.' if not problems else 'But it was not good enough. Check the terminal.'))


if __name__ == '__main__':
    main()
