"""Shared AI deck camera stream reader (same format as Bitcraze's opencv-viewer).

    from stream import frames
    for img in frames():          # greyscale numpy images, reconnects on its own
        ...

Restarts the drone over the Crazyradio before connecting (clears a stuck streamer) and
again if no image arrives for TIMEOUT_S. Pass restart=False to skip that.
"""
import os
import socket
import struct
import subprocess
import time

import cv2
import numpy as np

HOST, PORT = '192.168.4.1', 5000
TIMEOUT_S = 10.0
CF_PYTHON = os.path.expanduser('~/crazyflie/crazyflie-env/bin/python')
RESTART_CODE = ("import cflib.crtp;from cflib.utils.power_switch import PowerSwitch;"
                "cflib.crtp.init_drivers();PowerSwitch('radio://0/80/2M/E7E7E7E7E7').stm_power_cycle()")


class Stalled(Exception):
    pass


def _rx(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise Stalled('deck closed the connection')
        data.extend(chunk)
    return data


def read_frame(sock):
    length, _, _ = struct.unpack('<HBB', _rx(sock, 4))
    header = _rx(sock, length - 2)
    if len(header) < 11:
        raise Stalled('garbled header')
    magic, width, height, depth, fmt, size = struct.unpack('<BHHBBI', header[:11])
    if magic != 0xBC or size > 2_000_000:
        raise Stalled('lost sync with stream')
    img = bytearray()
    while len(img) < size:
        clen, _, _ = struct.unpack('<HBB', _rx(sock, 4))
        img.extend(_rx(sock, clen - 2))
    if fmt == 0:
        return np.frombuffer(bytes(img[:width * height]), np.uint8).reshape(height, width)
    frame = cv2.imdecode(np.frombuffer(bytes(img), np.uint8), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise Stalled('could not decode a JPEG image')
    return frame


def restart_drone(wait_s=20):
    print('Restarting the drone over the Crazyradio ...', flush=True)
    try:
        r = subprocess.run([CF_PYTHON, '-c', RESTART_CODE], capture_output=True, text=True, timeout=30)
        ok = r.returncode == 0
    except Exception:
        ok = False
    if not ok:
        print('  Could not restart it (is the Crazyradio plugged in and the drone on?)', flush=True)
        return
    print(f'  Waiting {wait_s} s for the AI deck Wi-Fi (your Mac should rejoin by itself) ...', flush=True)
    for _ in range(wait_s):
        cv2.waitKey(1)
        time.sleep(1)


def frames(restart=True, host=HOST, port=PORT):
    """Yield greyscale images forever, reconnecting (and restarting the drone) if the stream stops."""
    n = 0
    while True:
        if restart:
            restart_drone()
        sock = None
        try:
            print(f'Connecting to {host}:{port} ...', flush=True)
            sock = socket.create_connection((host, port), timeout=5)
            sock.settimeout(TIMEOUT_S)
            print('Connected - receiving images', flush=True)
            while True:
                yield read_frame(sock)
        except (socket.timeout, TimeoutError):
            why = f'no images for {TIMEOUT_S:.0f} s'
        except (Stalled, OSError, struct.error) as e:
            why = str(e)
        finally:
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass
        n += 1
        print(f'Stream stopped ({why}). Reconnecting (#{n}) - check you are on "WiFi streaming example"',
              flush=True)
        time.sleep(1.0)
