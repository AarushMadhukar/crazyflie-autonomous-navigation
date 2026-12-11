"""Draw a flight log as a PNG: top-down path plus x/y/z over time.
  ~/crazyflie/aideck-env/bin/python ~/crazyflie/plot_flight.py flight_log.csv [measured_x_cm measured_y_cm]
"""
import csv, os, sys
import cv2
import numpy as np

path = sys.argv[1]
meas = (float(sys.argv[2]) / 100, float(sys.argv[3]) / 100) if len(sys.argv) > 3 else None
rows = list(csv.DictReader(open(path)))
t = np.array([float(r['time']) for r in rows]); t -= t[0]
x, y, z = (np.array([float(r[k]) for r in rows]) for k in ('x', 'y', 'z'))

W, H = 1400, 700
img = np.full((H, W, 3), 255, np.uint8)
grey, dark, blue, red, green, orange = (210,) * 3, (60,) * 3, (200, 110, 30), (40, 40, 210), (60, 160, 60), (0, 140, 255)
font = cv2.FONT_HERSHEY_SIMPLEX

# --- top-down view (left): forward (x) up, left (y) to the left, like looking down from above
ox, oy, s = 420, 560, 700  # origin pixel, pixels per metre
def P(px, py):  # world x (fwd), y (left) -> pixel
    return int(ox - py * s), int(oy - px * s)
for g in np.arange(-0.1, 0.75, 0.1):
    cv2.line(img, P(g, 0.6), P(g, -0.15), grey, 1); cv2.line(img, P(-0.1, g), P(0.7, g), grey, 1)
sq = [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5), (0, 0)]
for a, b in zip(sq, sq[1:]):
    cv2.line(img, P(*a), P(*b), dark, 2, cv2.LINE_AA)
pts = np.array([P(a, b) for a, b in zip(x, y)], np.int32)
air = z > 0.05
cv2.polylines(img, [pts[air]], False, blue, 2, cv2.LINE_AA)
cv2.circle(img, P(0, 0), 7, green, -1)
cv2.circle(img, P(x[-1], y[-1]), 7, blue, -1)
if meas:
    cv2.drawMarker(img, P(*meas), red, cv2.MARKER_TILTED_CROSS, 22, 3)
cv2.putText(img, 'Top view (10 cm grid)  forward ^   left <', (40, 40), font, 0.7, dark, 2, cv2.LINE_AA)
cv2.putText(img, 'grey/black: planned square   blue: drone estimate', (40, 640), font, 0.55, dark, 1, cv2.LINE_AA)
cv2.putText(img, 'green: start   blue dot: estimated landing' + ('   red X: measured landing' if meas else ''),
            (40, 670), font, 0.55, dark, 1, cv2.LINE_AA)

# --- time series (right)
left, right = 860, 1370
def series(v, top, height, lo, hi, color, label):
    cv2.rectangle(img, (left, top), (right, top + height), grey, 1)
    tp = left + (t / t[-1]) * (right - left)
    vp = top + height - (np.clip(v, lo, hi) - lo) / (hi - lo) * height
    cv2.polylines(img, [np.stack([tp, vp], 1).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    cv2.putText(img, f'{label} ({lo:+.1f} to {hi:+.1f} m)', (left, top - 8), font, 0.55, dark, 1, cv2.LINE_AA)
series(x, 70, 160, -0.1, 0.6, blue, 'x forward')
series(y, 280, 160, -0.1, 0.6, orange, 'y left')
series(z, 490, 140, 0.0, 0.6, green, 'z height')
cv2.putText(img, f'0 s', (left, 660), font, 0.5, dark, 1); cv2.putText(img, f'{t[-1]:.0f} s', (right - 40, 660), font, 0.5, dark, 1)
cv2.putText(img, os.path.basename(path), (left, 690), font, 0.5, dark, 1)

out = os.path.splitext(path)[0] + '.png'
cv2.imwrite(out, img)
print(out)
