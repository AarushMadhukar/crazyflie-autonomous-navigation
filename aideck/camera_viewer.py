"""Live AI deck camera viewer that recovers on its own when the stream stalls.

Based on Bitcraze's opencv-viewer.py (same stream format), plus:
  - restarts the drone over the Crazyradio before connecting, because the AI deck
    streamer can get stuck after a viewer disconnects and only a restart clears it
  - if no data arrives for 10 s it restarts the drone and connects again
    (use --no-restart to skip this, e.g. without a Crazyradio)
  - one window, frame rate printed once per second
  - press S in the window to save a snapshot, Q (or Ctrl+C in Terminal) to quit

  ~/crazyflie/aideck-env/bin/python ~/crazyflie/aideck/camera_viewer.py
"""
import argparse
import os
import socket
import struct
import subprocess
import time

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('-n', default='192.168.4.1', help='AI deck IP (default: access-point mode)')
ap.add_argument('-p', type=int, default=5000, help='port')
ap.add_argument('--no-restart', action='store_true', help='do not restart the drone over the radio')
args = ap.parse_args()

SNAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snapshots')
TIMEOUT_S = 10.0
CF_PYTHON = os.path.expanduser('~/crazyflie/crazyflie-env/bin/python')
RESTART_CODE = ("import cflib.crtp;from cflib.utils.power_switch import PowerSwitch;"
                "cflib.crtp.init_drivers();PowerSwitch('radio://0/80/2M/E7E7E7E7E7').stm_power_cycle()")


class Stalled(Exception):
    pass


def rx(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise Stalled('deck closed the connection')
        data.extend(chunk)
    return data


def read_frame(sock):
    """Return (image, format) for the next frame, or raise Stalled."""
    length, _, _ = struct.unpack('<HBB', rx(sock, 4))
    header = rx(sock, length - 2)
    if len(header) < 11:
        raise Stalled('garbled header')
    magic, width, height, depth, fmt, size = struct.unpack('<BHHBBI', header[:11])
    if magic != 0xBC or size > 2_000_000:
        raise Stalled('lost sync with stream')
    img = bytearray()
    while len(img) < size:
        clen, _, _ = struct.unpack('<HBB', rx(sock, 4))
        img.extend(rx(sock, clen - 2))
    if fmt == 0:  # raw 8-bit pixels (the AI deck camera is greyscale)
        frame = np.frombuffer(bytes(img[:width * height]), np.uint8).reshape(height, width)
    else:         # JPEG
        frame = cv2.imdecode(np.frombuffer(bytes(img), np.uint8), cv2.IMREAD_UNCHANGED)
    return frame


def restart_drone():
    """Power-cycle the drone (and AI deck) over the Crazyradio, then wait for its Wi-Fi."""
    if args.no_restart:
        return
    print('Restarting the drone over the Crazyradio ...', flush=True)
    r = subprocess.run([CF_PYTHON, '-c', RESTART_CODE], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        print('  Could not restart it (is the Crazyradio plugged in and the drone on?)', flush=True)
        return
    print('  Waiting 20 s for the AI deck Wi-Fi to come back (your Mac should rejoin by itself) ...',
          flush=True)
    for _ in range(20):
        cv2.waitKey(1)
        time.sleep(1)


def main():
    reconnects = 0
    while True:
        restart_drone()
        try:
            print(f'Connecting to {args.n}:{args.p} ...', flush=True)
            sock = socket.create_connection((args.n, args.p), timeout=5)
            sock.settimeout(TIMEOUT_S)
            print('Connected - waiting for images', flush=True)
            frames, t0 = 0, time.time()
            while True:
                frame = read_frame(sock)
                if frame is None:
                    continue
                frames += 1
                cv2.imshow('AI deck camera  (S = snapshot, Q = quit)', frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    return
                if key == ord('s'):
                    os.makedirs(SNAP_DIR, exist_ok=True)
                    path = os.path.join(SNAP_DIR, time.strftime('snap_%H%M%S.png'))
                    cv2.imwrite(path, frame)
                    print(f'Saved {path}', flush=True)
                if time.time() - t0 >= 1.0:
                    print(f'{frames / (time.time() - t0):4.1f} frames/s', flush=True)
                    frames, t0 = 0, time.time()
        except (socket.timeout, TimeoutError):
            why = f'no data for {TIMEOUT_S:.0f} s'
        except (Stalled, OSError, struct.error) as e:
            why = str(e)
        try:
            sock.close()
        except Exception:
            pass
        reconnects += 1
        print(f'Stream stopped ({why}). Restarting and reconnecting (#{reconnects}) ... '
              'check you are still on "WiFi streaming example"', flush=True)
        cv2.waitKey(1)
        time.sleep(1.0)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
