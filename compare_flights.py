"""Compare accuracy-test flights side by side (wobble, overshoot, corner error, gains).

  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/compare_flights.py            # all flights
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/compare_flights.py -n 4       # last 4

Lower wobble and overshoot are better. Corner error is from the drone's own estimate.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def metrics(path, side=0.5):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r['time']) for r in rows]); t -= t[0]
    x, y, z = (np.array([float(r[k]) for r in rows]) for k in ('x', 'y', 'z'))
    sq = np.array([float(r.get('squal') or 0) for r in rows])
    air = z > 0.4
    dt = np.median(np.diff(t))
    win = max(3, int(1.0 / dt))
    k = np.ones(win) / win
    wob = np.hypot((x - np.convolve(x, k, 'same'))[air], (y - np.convolve(y, k, 'same'))[air])
    f = np.fft.rfftfreq(air.sum(), dt)
    p = np.abs(np.fft.rfft(x[air] - np.convolve(x, k, 'same')[air]))
    band = (f > 0.3) & (f < 5)
    return {
        'wobble_rms_cm': wob.std() * 100 if wob.size else float('nan'),
        'wobble_peak_cm': wob.max() * 100 if wob.size else float('nan'),
        'wobble_hz': f[band][p[band].argmax()] if band.any() else float('nan'),
        'overshoot_cm': max(x.max() - side, y.max() - side, -x[air].min(), -y[air].min()) * 100,
        'squal': sq[air].mean() if air.any() else float('nan'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-n', type=int, default=0, help='only the last N flights')
    args = ap.parse_args()
    logs = sorted(glob.glob(os.path.join(HERE, 'flight_log_*.csv')))
    if args.n:
        logs = logs[-args.n:]
    if not logs:
        print('No flight logs found.'); return
    print(f'{"flight":<16}{"label":<14}{"posKp":>7}{"velKp":>7}{"wobble":>9}{"peak":>7}{"Hz":>6}'
          f'{"oversh":>8}{"corner":>8}{"squal":>7}')
    print(f'{"":<16}{"":<14}{"":>7}{"":>7}{"rms cm":>9}{"cm":>7}{"":>6}{"cm":>8}{"mean cm":>8}{"":>7}')
    for path in logs:
        info = {}
        js = os.path.splitext(path)[0] + '.json'
        if os.path.exists(js):
            info = json.load(open(js))
        g = info.get('gains', {})
        errs = info.get('corner_errors_cm') or []
        m = metrics(path, info.get('side', 0.5))
        name = os.path.basename(path)[11:-4]
        print(f'{name:<16}{(info.get("label") or "-")[:13]:<14}'
              f'{g.get("posCtlPid.xKp", float("nan")):>7.2f}{g.get("velCtlPid.vxKp", float("nan")):>7.2f}'
              f'{m["wobble_rms_cm"]:>9.1f}{m["wobble_peak_cm"]:>7.1f}{m["wobble_hz"]:>6.2f}'
              f'{m["overshoot_cm"]:>8.1f}{(sum(errs) / len(errs) if errs else float("nan")):>8.1f}{m["squal"]:>7.0f}')
    print('\nnan = not recorded (flights before gain logging was added). Defaults are the first flights.')


if __name__ == '__main__':
    main()
