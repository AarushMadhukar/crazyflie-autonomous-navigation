"""AI deck stream diagnostic - runs on its own while you're on the drone's Wi-Fi.

Run it while connected to "WiFi streaming example", with the Crazyradio plugged in:
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/aideck/aideck_diag.py

It restarts the drone over the radio, records the drone's console (where the camera
chip reports what it's doing), tries to receive images over Wi-Fi, and writes
everything to ~/crazyflie/aideck/diag_report.txt. Takes about 2 minutes. Never flies.
"""
import os
import socket
import struct
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.utils.power_switch import PowerSwitch

URI = 'radio://0/80/2M/E7E7E7E7E7'
SECONDS = int(os.environ.get('DIAG_SECONDS', '90'))
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diag_report.txt')
lines = []


def log(msg):
    msg = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(msg, flush=True)
    lines.append(msg)


def stream_test(seconds):
    """Read the deck's image port like a viewer would and record any gaps in the data."""
    try:
        sock = socket.create_connection(('192.168.4.1', 5000), timeout=5)
    except OSError as e:
        log(f'WIFI: could not connect to 192.168.4.1:5000 ({e}) - are you on "WiFi streaming example"?')
        return
    log('WIFI: connected to deck image port')
    sock.settimeout(0.5)
    total, t0, last_data, gaps = 0, time.time(), time.time(), []
    while time.time() - t0 < seconds:
        try:
            d = sock.recv(65536)
        except socket.timeout:
            d = None
        except OSError as e:
            log(f'WIFI: socket error {e}')
            break
        now = time.time()
        if d == b'':
            log('WIFI: deck closed the connection')
            break
        if d:
            if now - last_data > 2:
                gaps.append((round(last_data - t0, 1), round(now - last_data, 1)))
                log(f'WIFI: data resumed after a {now - last_data:.1f}s gap')
            total += len(d)
            last_data = now
    still_silent = time.time() - last_data
    if still_silent > 2:
        gaps.append((round(last_data - t0, 1), round(still_silent, 1)))
        log(f'WIFI: no data for the last {still_silent:.1f}s (stalled at {last_data - t0:.1f}s)')
    sock.close()
    log(f'WIFI: {total / 79056:.0f} frames ({total} bytes) in {seconds}s; gaps over 2s (start s, length s): {gaps or "none"}')


def main():
    cflib.crtp.init_drivers()
    log('Restarting the drone over the radio ...')
    try:
        PowerSwitch(URI).stm_power_cycle()
    except Exception as e:
        log(f'Restart failed: {e} - is the Crazyradio plugged in and the drone on?')
        return
    time.sleep(1.5)

    console = []
    cf = Crazyflie(rw_cache=os.path.expanduser('~/crazyflie/cache'))
    cf.console.receivedChar.add_callback(console.append)
    cf.open_link(URI)
    log('Recording drone console for 25 s while the AI deck boots ...')
    time.sleep(25)

    log(f'Testing the image stream over Wi-Fi for {SECONDS} s - stay on the drone Wi-Fi ...')
    stream_test(SECONDS)
    time.sleep(3)
    cf.close_link()

    text = ''.join(console)
    keep = [ln for ln in text.splitlines()
            if any(k in ln.upper() for k in ('AI', 'CPX', 'ESP', 'GAP', 'WIFI', 'CAM', 'DECK', 'CLIENT', 'SYS:'))]
    with open(REPORT, 'w') as f:
        f.write('\n'.join(lines) + '\n\n--- drone console (AI deck related) ---\n' + '\n'.join(keep)
                + '\n\n--- full console ---\n' + text)
    log(f'Done. Report saved to {REPORT}')


if __name__ == '__main__':
    timer = threading.Timer(SECONDS + 90, lambda: (print('Timed out'), os._exit(1)))
    timer.daemon = True
    timer.start()
    main()
    os._exit(0)
