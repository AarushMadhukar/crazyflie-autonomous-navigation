"""Render the 'How does a drone know where it is?' explainer as a vertical MP4.

1080x1920, 30 fps, blueprint/neon style. The bottom-left corner
(x < 520, y > 1150) is kept empty for a green-screen voiceover.

  python make_explainer.py              # full video -> explainer.mp4
  python make_explainer.py --preview    # contact sheet of stills -> preview.png
"""
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, S, FPS = 1080, 1920, 2, 30
HERE = os.path.dirname(os.path.abspath(__file__))

NAVY = (7, 16, 38)
CYAN = (80, 215, 255)
ORANGE = (255, 145, 45)
WHITE = (235, 245, 255)
RED = (255, 75, 95)
GREEN = (90, 255, 160)
DARK = (4, 14, 26)

AVENIR = '/System/Library/Fonts/Avenir Next.ttc'
MONO = '/System/Library/Fonts/SFNSMono.ttf'
_fonts = {}


def font(size, face='heavy'):
    key = (int(size), face)
    if key not in _fonts:
        if face == 'mono':
            _fonts[key] = ImageFont.truetype(MONO, int(size))
        else:
            _fonts[key] = ImageFont.truetype(AVENIR, int(size), index={'heavy': 8, 'demi': 2, 'bold': 0}[face])
    return _fonts[key]


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def lerp(a, b, t):
    return a + (b - a) * t


def lerp2(p, q, t):
    return (lerp(p[0], q[0], t), lerp(p[1], q[1], t))


def mul(col, k):
    return tuple(int(clamp(c * k, 0, 255)) for c in col)


class Canvas:
    """Neon layer drawn at 2x on black; added on top of the background."""

    def __init__(self):
        self.im = Image.new('RGB', (W * S, H * S), (0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
        self.panels = []          # callables drawing semi-opaque panels at 1x
        self.placeholder = True   # False when exporting a transparent overlay

    def P(self, p):
        return (p[0] * S, p[1] * S)

    def line(self, pts, col, w=3):
        self.d.line([self.P(p) for p in pts], fill=col, width=max(1, int(w * S)), joint='curve')

    def ellipse(self, c, rx, ry, col=None, w=3, fill=None):
        if rx <= 0 or ry <= 0:
            return
        x, y = c
        self.d.ellipse([(x - rx) * S, (y - ry) * S, (x + rx) * S, (y + ry) * S],
                       outline=col, width=max(1, int(w * S)), fill=fill)

    def circle(self, c, r, col=None, w=3, fill=None):
        self.ellipse(c, r, r, col, w, fill)

    def rect(self, x0, y0, x1, y1, col=None, w=3, fill=None, r=0):
        self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=r * S,
                                 outline=col, width=max(1, int(w * S)), fill=fill)

    def poly(self, pts, col=None, fill=None, w=3):
        self.d.polygon([self.P(p) for p in pts], outline=col, fill=fill, width=max(1, int(w * S)))

    def text(self, xy, s, size, col, face='heavy', anchor='mm'):
        self.d.text(self.P(xy), s, font=font(size * S, face), fill=col, anchor=anchor)

    def dashed(self, a, b, col, w=2, dash=14, gap=10, offset=0.0):
        L = math.dist(a, b)
        if L == 0:
            return
        step = dash + gap
        s = -(offset % step)
        while s < L:
            s0, s1 = max(0, s), min(L, s + dash)
            if s1 > s0:
                self.line([lerp2(a, b, s0 / L), lerp2(a, b, s1 / L)], col, w)
            s += step

    def arrow(self, a, b, col, w=4, head=18):
        self.line([a, b], col, w)
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        for da in (2.6, -2.6):
            self.line([b, (b[0] + math.cos(ang + da) * head, b[1] + math.sin(ang + da) * head)], col, w)

    def brackets(self, x0, y0, x1, y1, col, L=40, w=3):
        for (x, y, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            self.line([(x, y + sy * L), (x, y), (x + sx * L, y)], col, w)


# ---------------------------------------------------------------- drones

def drone_top(c, cx, cy, sc, t, col=CYAN):
    for i, ang in enumerate((45, 135, 225, 315)):
        a = math.radians(ang)
        mx, my = cx + math.cos(a) * 70 * sc, cy + math.sin(a) * 70 * sc
        c.line([(cx, cy), (mx, my)], col, 6 * sc)
        c.circle((mx, my), 36 * sc, mul(col, .4), 2 * sc)
        c.circle((mx, my), 11 * sc, col, 3 * sc, fill=DARK)
        spin = t * 35 * (1 if i % 2 == 0 else -1)
        for k in (0, math.pi):
            b = spin + k
            c.line([(mx + math.cos(b) * 12 * sc, my + math.sin(b) * 12 * sc),
                    (mx + math.cos(b) * 34 * sc, my + math.sin(b) * 34 * sc)], mul(col, .85), 4 * sc)
    c.rect(cx - 22 * sc, cy - 30 * sc, cx + 22 * sc, cy + 30 * sc, col, 3 * sc, fill=DARK, r=8 * sc)
    c.poly([(cx, cy - 24 * sc), (cx - 8 * sc, cy - 12 * sc), (cx + 8 * sc, cy - 12 * sc)], fill=ORANGE)


def drone_side(c, cx, cy, sc, t, col=CYAN, tilt=0.0):
    ca, sa = math.cos(tilt), math.sin(tilt)

    def R(x, y):
        return (cx + (x * ca - y * sa) * sc, cy + (x * sa + y * ca) * sc)

    def box(x0, y0, x1, y1, outline, fill=DARK, w=3):
        c.poly([R(x0, y0), R(x1, y0), R(x1, y1), R(x0, y1)], outline, fill, w * sc)

    c.line([R(-95, 0), R(95, 0)], col, 5 * sc)
    for x in (-95, 95):
        box(x - 8, -18, x + 8, 3, col)
        ph = t * 30 + x
        c.line([R(x - 42, -24), R(x + 42, -24)], mul(col, .35), 3 * sc)
        c.line([R(x - 42 * abs(math.cos(ph)), -24), R(x + 42 * abs(math.cos(ph)), -24)], col, 4 * sc)
    box(-40, -8, 40, 8, col)
    box(-28, -19, 28, -10, mul(col, .7))          # AI deck (top)
    box(-15, 9, 15, 17, ORANGE)                   # Flow deck (bottom)
    c.circle(R(0, 18), 3 * sc, ORANGE, fill=ORANGE)
    return R(0, 19)


def laptop(c, cx, cy, sc, t, lines_shown=1.0):
    c.poly([(cx - 120 * sc, cy - 150 * sc), (cx + 120 * sc, cy - 150 * sc),
            (cx + 120 * sc, cy), (cx - 120 * sc, cy)], CYAN, DARK, 3)
    c.poly([(cx - 145 * sc, cy), (cx + 145 * sc, cy), (cx + 165 * sc, cy + 22 * sc),
            (cx - 165 * sc, cy + 22 * sc)], CYAN, DARK, 3)
    code = [(0.55, CYAN), (0.8, ORANGE), (0.4, CYAN), (0.7, WHITE), (0.5, CYAN), (0.65, ORANGE)]
    n = int(len(code) * lines_shown + 0.999)
    for i, (L, col) in enumerate(code[:n]):
        y = cy - 128 * sc + i * 21 * sc
        x0 = cx - 100 * sc + (20 * sc if i in (2, 3, 4) else 0)
        c.line([(x0, y), (x0 + 170 * sc * L, y)], mul(col, .9), 6 * sc)
    # Crazyradio dongle on the right side of the base
    c.rect(cx + 165 * sc, cy + 2 * sc, cx + 205 * sc, cy + 18 * sc, ORANGE, 3, fill=DARK, r=4)
    return (cx + 205 * sc, cy + 10 * sc)


# ---------------------------------------------------------------- scenes
# each scene: f(c, lt, dur) draws on the neon canvas; local time lt in seconds

def s_hook(c, lt, dur):
    z = lerp(0.9, 2.1, ease(lt / dur))
    cx, cy = 540, 860 + math.sin(lt * 2.2) * 8
    for k in range(3):
        r = ((lt * 220 + k * 160) % 480) + 60
        c.circle((540, 860), r, mul(CYAN, .5 * (1 - r / 540)), 2)
    drone_top(c, cx, cy, z, lt)
    sy = 600 + (lt * 260) % 520
    c.line([(110, sy), (970, sy)], mul(CYAN, .5), 2)
    c.brackets(110, 600, 970, 1120, CYAN)
    c.text((130, 1090), 'TARGET: CRAZYFLIE 2.1 BRUSHLESS', 20, mul(CYAN, .9), 'mono', 'lm')
    c.text((950, 630), 'GPS: NONE', 20, RED, 'mono', 'rm')
    c.text((950, 660), 'PILOT: NONE', 20, RED, 'mono', 'rm')


def s_radio(c, lt, dur):
    tip = laptop(c, 250, 930, 1.0, lt, seg(lt, 0, 1.2))
    dcx, dcy = 790, 760 + math.sin(lt * 3) * 10
    drone_side(c, dcx, dcy, 1.6, lt)
    target = (dcx - 40, dcy + 40)
    ang = math.atan2(target[1] - tip[1], target[0] - tip[0])
    for k in range(4):
        r = ((lt * 260 + k * 120) % 480) + 20
        a = 1 - r / 500
        c.d.arc([(tip[0] - r) * S, (tip[1] - r) * S, (tip[0] + r) * S, (tip[1] + r) * S],
                math.degrees(ang) - 22, math.degrees(ang) + 22, fill=mul(CYAN, a), width=4 * S)
    p = seg(lt, 0.9, 2.6)
    if 0 < p < 1:
        pos = lerp2(tip, target, p)
        c.circle(pos, 10, ORANGE, fill=ORANGE)
    if lt > 1.0:
        a = seg(lt, 1.0, 1.4)
        c.rect(505, 560, 965, 626, mul(ORANGE, a), 3, fill=DARK, r=14)
        c.text((735, 593), 'go_to(x, y, z)', 30, mul(ORANGE, a), 'mono')
    c.text((250, 1010), 'LAPTOP + CRAZYRADIO', 22, mul(CYAN, .9), 'mono')


def iso(x, y, z=0.0):
    k = 620
    return (540 + (x - y) * k * 0.87, 1000 + (x + y) * k * 0.5 - z * k * 0.6)


def s_square(c, lt, dur):
    for g in np.arange(-0.75, 0.76, 0.25):
        c.line([iso(g, -0.75), iso(g, 0.75)], mul(CYAN, .18), 2)
        c.line([iso(-0.75, g), iso(0.75, g)], mul(CYAN, .18), 2)
    corners = [(-.25, -.25), (.25, -.25), (.25, .25), (-.25, .25)]
    prog = seg(lt, 0.4, 2.6) * 4
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        f = clamp(prog - i)
        if f > 0:
            c.line([iso(*a), iso(*lerp2(a, b, f))], CYAN, 6)
    for i, p in enumerate(corners):
        if prog >= i:
            q = iso(*p)
            pop = seg(lt, 0.4 + i * 0.55, 0.7 + i * 0.55)
            c.circle(q, 26 * pop, ORANGE, 4, fill=DARK)
            c.text(q, str(i + 1), 26 * pop + 1, WHITE)
    mid = iso(0, -.25)
    c.text((mid[0] + 60, mid[1] - 40), '0.5 m', 30, ORANGE, 'mono')
    base = iso(-.25, -.25)
    top = iso(-.25, -.25, .5)
    a = seg(lt, 1.2, 1.8)
    c.dashed(base, (top[0], top[1] + 30), mul(WHITE, .7 * a), 2, offset=lt * 30)
    drone_side(c, top[0], top[1] + 10 * math.sin(lt * 3), 0.8, lt)
    c.text((top[0] - 70, (base[1] + top[1]) / 2 + 10), '0.5 m', 30, mul(ORANGE, a), 'mono', 'rm')


random.seed(3)
FLOOR = [(random.uniform(0, 2400), random.uniform(6, 60), random.uniform(3, 9)) for _ in range(140)]


def floor_texture(c, y_floor, scroll, cone=None):
    c.line([(60, y_floor), (1020, y_floor)], mul(CYAN, .6), 3)
    for x, dy, r in FLOOR:
        sx = (x - scroll) % 2400 - 300
        if not 60 < sx < 1020:
            continue
        inside = cone and cone[0] < sx < cone[1]
        col = ORANGE if inside else mul(CYAN, .35)
        c.ellipse((sx, y_floor + dy), r * 1.6, r * 0.6, col, 2)


def s_flow(c, lt, dur):
    y_floor = 1110
    dx, dy = 540, 700 + math.sin(lt * 2.5) * 6
    lens = drone_side(c, dx, dy, 2.0, lt)
    spread = 150
    floor_texture(c, y_floor, lt * 160, (dx - spread, dx + spread))
    a = seg(lt, 0.2, 0.8)
    c.poly([lens, (dx - spread, y_floor), (dx + spread, y_floor)], mul(ORANGE, .8 * a), mul(ORANGE, .10 * a), 2)
    for k in range(3):
        y = y_floor + 18 + k * 18
        off = (lt * 160) % 60
        c.arrow((dx + 60 - off, y), (dx - 20 - off, y), mul(ORANGE, a), 3, 10)
    # inset: what the sensor sees
    if lt > 1.2:
        b = seg(lt, 1.2, 1.6)
        x0, y0, x1, y1 = 620, 1190, 920, 1490
        c.rect(x0, y0, x1, y1, mul(ORANGE, b), 3, fill=DARK, r=10)
        random.seed(11)
        for _ in range(26):
            px = (random.uniform(0, 300) - lt * 90) % 300 + x0
            py = random.uniform(y0 + 20, y1 - 20)
            if px < x1 - 10:
                c.circle((px, py), random.uniform(4, 9), mul(ORANGE, .8 * b), 2)
        c.arrow((x1 - 60, y0 + 150), (x0 + 60, y0 + 150), mul(WHITE, b), 5, 20)
        c.text(((x0 + x1) / 2, y1 + 34), 'WHAT THE CAMERA SEES', 20, mul(ORANGE, b), 'mono')
    c.text((dx + 230, dy + 40), 'FLOW DECK', 22, ORANGE, 'mono', 'lm')
    c.line([(dx + 225, dy + 40), (dx + 40, dy + 34)], mul(ORANGE, .7), 2)


def s_laser(c, lt, dur):
    y_floor = 1110
    dx, dy = 540, 700
    lens = drone_side(c, dx, dy, 2.0, lt)
    floor_texture(c, y_floor, 0)
    a = seg(lt, 0.2, 0.6)
    c.line([lens, (dx, y_floor)], mul(RED, .5 * a), 10)
    c.line([lens, (dx, y_floor)], mul(RED, a), 3)
    for k in range(4):
        y = lens[1] + ((lt * 500 + k * 100) % (y_floor - lens[1]))
        c.circle((dx, y), 6, mul(WHITE, a), fill=mul(WHITE, a))
    for k in range(3):
        r = ((lt * 60 + k * 25) % 75) + 6
        c.ellipse((dx, y_floor), r * 1.8, r * 0.5, mul(RED, a * (1 - r / 81)), 3)
    h = 0.5 * seg(lt, 0.4, 2.2)
    x_dim = dx + 210
    c.arrow((x_dim, (lens[1] + y_floor) / 2), (x_dim, lens[1]), mul(WHITE, a), 3, 14)
    c.arrow((x_dim, (lens[1] + y_floor) / 2), (x_dim, y_floor), mul(WHITE, a), 3, 14)
    c.rect(x_dim + 25, 870, x_dim + 245, 950, mul(RED, a), 3, fill=DARK, r=12)
    c.text((x_dim + 135, 910), f'{h:.2f} m', 40, mul(WHITE, a), 'mono')
    c.text((dx - 40, 960), 'LASER', 24, mul(RED, a), 'mono', 'rm')


def s_imu(c, lt, dur):
    cx, cy, r = 540, 820, 230
    c.circle((cx, cy), r, mul(CYAN, .8), 3)
    c.ellipse((cx, cy), r * abs(math.cos(lt * 1.7)) + 2, r, ORANGE, 3)
    c.ellipse((cx, cy), r, r * abs(math.cos(lt * 1.2 + 1)) + 2, mul(CYAN, .6), 3)
    c.rect(cx - 70, cy - 70, cx + 70, cy + 70, CYAN, 4, fill=DARK, r=10)
    for i in range(5):
        o = -56 + i * 28
        for (ax, ay, bx, by) in ((cx + o, cy - 70, cx + o, cy - 88), (cx + o, cy + 70, cx + o, cy + 88),
                                 (cx - 70, cy + o, cx - 88, cy + o), (cx + 70, cy + o, cx + 88, cy + o)):
            c.line([(ax, ay), (bx, by)], mul(CYAN, .8), 4)
    c.text((cx, cy), 'IMU', 34, WHITE)
    # small tilting drone + bubble level
    tilt = math.sin(lt * 2.4) * 0.25
    drone_side(c, 760, 1180, 1.0, lt, tilt=tilt)
    c.d.arc([(760 - 140) * S, (1180 - 140) * S, (760 + 140) * S, (1180 + 140) * S],
            200, 250, fill=ORANGE, width=4 * S)
    c.d.arc([(760 - 140) * S, (1180 - 140) * S, (760 + 140) * S, (1180 + 140) * S],
            290, 340, fill=ORANGE, width=4 * S)
    c.text((760, 1290), f'tilt {math.degrees(tilt):+5.1f}°', 24, ORANGE, 'mono')
    c.text((cx, cy - r - 40), 'GYRO + ACCELEROMETER', 22, mul(CYAN, .9), 'mono')


def bez(p0, p1, p2, t):
    return ((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
            (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])


def s_kalman(c, lt, dur):
    hub = (540, 1000)
    srcs = [((190, 640), (200, 900), ORANGE, 'CAMERA'),
            ((540, 600), (540, 800), RED, 'LASER'),
            ((890, 640), (880, 900), CYAN, 'IMU')]
    for (p0, ctrl, col, name) in srcs:
        c.circle(p0, 56, col, 4, fill=DARK)
        c.text(p0, name[0], 40, col)
        c.text((p0[0], p0[1] - 84), name, 22, col, 'mono')
        prog = seg(lt, 0.3, 1.8)
        pts = [bez(p0, ctrl, hub, i / 40 * prog) for i in range(41)]
        c.line(pts, mul(col, .6), 4)
        for k in range(5):
            u = ((lt * 0.7 + k / 5) % 1.0)
            if u <= prog:
                c.circle(bez(p0, ctrl, hub, u), 7, col, fill=col)
    m = seg(lt, 2.0, 2.6)
    if m > 0:
        pulse = 1 + 0.12 * math.sin(lt * 8)
        c.circle(hub, 46 * m * pulse, WHITE, 5, fill=DARK)
        c.circle(hub, 16 * m, GREEN, fill=GREEN)
        for k in range(2):
            r = 46 + ((lt * 80 + k * 40) % 80)
            c.circle(hub, r * m, mul(GREEN, .7 * (1 - (r - 46) / 80)), 3)
        c.text((hub[0] + 80, hub[1] - 20), "I'M HERE", 44 * m + 1, GREEN, 'heavy', 'lm')
        c.text((hub[0] + 80, hub[1] + 28), 'x 0.25  y 0.00  z 0.50', 22, mul(WHITE, m), 'mono', 'lm')


def s_control(c, lt, dur):
    tgt = (700, 780)
    start = (360, 1000)
    # damped approach, like a real controller
    k = 1 - math.exp(-lt * 1.3) * math.cos(lt * 4.0)
    pos = lerp2(start, tgt, k)
    c.circle(tgt, 60, mul(GREEN, .8), 3)
    c.line([(tgt[0] - 85, tgt[1]), (tgt[0] + 85, tgt[1])], mul(GREEN, .8), 3)
    c.line([(tgt[0], tgt[1] - 85), (tgt[0], tgt[1] + 85)], mul(GREEN, .8), 3)
    c.text((tgt[0], tgt[1] - 110), 'WHERE IT SHOULD BE', 22, GREEN, 'mono')
    if math.dist(pos, tgt) > 30:
        c.arrow(pos, lerp2(pos, tgt, 0.8), ORANGE, 5, 22)
    drone_top(c, pos[0], pos[1], 0.75, lt)
    c.text((pos[0], pos[1] + 90), 'WHERE IT IS', 22, CYAN, 'mono')
    # motor bars
    x0, y0, x1, y1 = 590, 1180, 930, 1460
    c.rect(x0, y0, x1, y1, mul(CYAN, .6), 2, fill=DARK, r=10)
    for i in range(4):
        lvl = 0.55 + 0.35 * math.sin(lt * (7 + i * 1.7) + i) * math.exp(-lt * 0.25)
        bx = x0 + 30 + i * 78
        c.rect(bx, y1 - 40 - 170 * lvl, bx + 48, y1 - 40, None, fill=mul(ORANGE, .9))
        c.text((bx + 24, y1 - 18), f'M{i + 1}', 20, WHITE, 'mono')
    c.text(((x0 + x1) / 2, y0 - 26), 'MOTOR SPEEDS', 20, mul(CYAN, .9), 'mono')
    n = int(lt * 500)
    c.text((80, 1100), f'corrections: {n:,}', 28, WHITE, 'mono', 'lm')


SQ = [(300, 600), (780, 600), (780, 1060), (300, 1060)]


def s_corners(c, lt, dur):
    for i in range(4):
        c.dashed(SQ[i], SQ[(i + 1) % 4], mul(CYAN, .35), 2)
    legs = 4
    u = clamp(lt / 4.4) * legs
    leg = min(int(u), legs - 1)
    f = ease(u - leg) if u < legs else 1.0
    a, b = SQ[leg], SQ[(leg + 1) % 4]
    pos = lerp2(a, b, f)
    trail = [SQ[0]] + [SQ[(i + 1) % 4] for i in range(leg)] + [pos]
    c.line(trail, ORANGE, 5)
    for i in range(1, legs + 1):
        if u >= i:
            q = SQ[i % 4]
            pop = clamp((u - i) * 3)
            c.circle(q, 40 * pop + 1, GREEN, 3)
            c.line([(q[0] - 55, q[1]), (q[0] + 55, q[1])], mul(GREEN, pop), 2)
            c.line([(q[0], q[1] - 55), (q[0], q[1] + 55)], mul(GREEN, pop), 2)
            dx = 70 if q[0] > 540 else -70
            dy = -50 if q[1] < 800 else 50
            c.rect(q[0] + dx - 92, q[1] + dy - 24, q[0] + dx + 92, q[1] + dy + 24, mul(GREEN, pop), 2, fill=DARK, r=8)
            c.text((q[0] + dx, q[1] + dy), 'err ?.? cm', 24, mul(WHITE, pop), 'mono')
    drone_top(c, pos[0], pos[1], 0.6, lt)


def wobble(t, seed):
    return (14 * math.sin(t * 9 + seed) + 8 * math.sin(t * 23 + 2 * seed),
            14 * math.cos(t * 7 + seed * 1.3) + 8 * math.sin(t * 19 + seed))


def s_split(c, lt, dur):
    c.line([(540, 560), (540, 1130)], mul(WHITE, .4), 2)
    c.text((290, 600), 'WHAT IT THINKS', 26, CYAN, 'heavy')
    c.text((790, 600), 'REALITY?', 26, ORANGE, 'heavy')
    prog = seg(lt, 0.2, 2.6)
    L = [(120, 700), (460, 700), (460, 1040), (120, 1040)]
    R = [(620, 700), (960, 700), (960, 1040), (620, 1040)]
    for poly, col, wob in ((L, CYAN, False), (R, ORANGE, True)):
        pts = []
        N = 160
        for i in range(int(N * prog) + 1):
            t = i / N * 4
            k = int(t) % 4
            p = lerp2(poly[k], poly[(k + 1) % 4], t - int(t))
            if wob:
                w = wobble(t, 1.7)
                p = (p[0] + w[0], p[1] + w[1])
            pts.append(p)
        if len(pts) > 1:
            c.line(pts, col, 5)
    if lt > 2.6:
        b = seg(lt, 2.6, 3.0)
        c.line([(245, 870), (280, 910), (345, 825)], mul(GREEN, b), 14)
        for (x, y, s) in ((790, 870, 110), (700, 780, 50), (880, 960, 60)):
            c.text((x, y + math.sin(lt * 4 + x) * 6), '?', s, mul(ORANGE, b))


def s_tape(c, lt, dur):
    ext = seg(lt, 0.2, 1.6)
    x0, y = 330, 860
    c.rect(150, 790, x0, 950, ORANGE, 4, fill=DARK, r=24)
    c.circle((240, 870), 40, ORANGE, 3)
    L = 600 * ext
    c.rect(x0, y, x0 + L, y + 44, (255, 210, 60), 2, fill=mul((255, 210, 60), .18))
    for cm in range(0, 51):
        px = x0 + cm * 12
        if px > x0 + L:
            break
        h = 24 if cm % 5 == 0 else 12
        c.line([(px, y), (px, y + h)], (255, 210, 60), 2)
        if cm % 10 == 0:
            c.text((px, y + 72), f'{cm}', 22, (255, 210, 60), 'mono')
    if L > 0:
        c.rect(x0 + L - 6, y - 10, x0 + L + 6, y + 54, None, fill=(255, 210, 60))
    b = seg(lt, 1.6, 2.1)
    if b > 0:
        pulse = 1 + 0.04 * math.sin(lt * 6)
        c.text((510, 1060), 'PART 2', 64 * pulse * b + 1, mul(WHITE, b), 'heavy'); c.arrow((640, 1062), (700, 1062), mul(WHITE, b), 9, 26)


MAG = (255, 60, 200)
WIN = (70, 200, 1010, 1300)     # where your own clip goes (940 x 1100)
PANEL_BG = (6, 14, 34, 225)


def lower_third(c, lt):
    """Animated name card with a logo spot, slides in from the left."""
    e = seg(lt, 0.3, 0.9)
    x = lerp(-1000, 70, e)
    y0, y1 = 1345, 1535
    c.panels.append(lambda d, x=x: d.rounded_rectangle([x, y0, x + 940, y1], 18, fill=PANEL_BG))
    c.line([(x, y0 + 10), (x, y1 - 10)], ORANGE, 8)
    # logo spot: drop the official logo file here in your editor
    lx0, ly0 = x + 30, y0 + 35
    for (a, b) in (((lx0, ly0), (lx0 + 120, ly0)), ((lx0 + 120, ly0), (lx0 + 120, ly0 + 120)),
                   ((lx0 + 120, ly0 + 120), (lx0, ly0 + 120)), ((lx0, ly0 + 120), (lx0, ly0))):
        c.dashed(a, b, mul(WHITE, .6), 2, 10, 8, offset=lt * 20)
    c.text((lx0 + 60, ly0 + 60), 'LOGO', 22, mul(WHITE, .6), 'mono')
    tx = x + 185
    c.text((tx, y0 + 52), 'AARUSH MADHUKAR', 54, WHITE, 'heavy', 'lm')
    u = seg(lt, 0.8, 1.4)
    c.line([(tx, y0 + 88), (tx + 600 * u, y0 + 88)], ORANGE, 4)
    t2 = seg(lt, 1.0, 1.4)
    c.text((tx, y0 + 118), 'Aeronautical Engineering student', 30, mul(CYAN, t2), 'demi', 'lm')
    c.text((tx, y0 + 156), 'The University of Sydney', 30, mul(WHITE, t2), 'demi', 'lm')


def info_chip(c, lt, title, sub):
    e = seg(lt, 0.3, 0.8)
    x = lerp(-800, 70, e)
    y0, y1 = 1345, 1465
    c.panels.append(lambda d, x=x: d.rounded_rectangle([x, y0, x + 700, y1], 16, fill=PANEL_BG))
    c.line([(x, y0 + 10), (x, y1 - 10)], ORANGE, 8)
    c.text((x + 30, y0 + 40), title, 36, WHITE, 'heavy', 'lm')
    c.text((x + 30, y0 + 86), sub, 28, mul(CYAN, seg(lt, 0.6, 1.0)), 'demi', 'lm')


SLOTS = {
    'intro': ('MEET THE PILOT', 'you introducing yourself', None),
    'hand': ('THE DRONE', 'the drone in your hand', ('CRAZYFLIE 2.1 BRUSHLESS', 'fits in the palm of a hand')),
    'flight': ('REAL FLIGHT', 'you flying the drone', ('THE REAL THING', 'Flow deck holding position')),
}


def slot(kind):
    """Animated frame around a window where your own clip goes."""
    tag, placeholder, chip = SLOTS[kind]

    def s(c, lt, dur):
        x0, y0, x1, y1 = WIN
        if c.placeholder:
            c.rect(x0, y0, x1, y1, None, fill=(26, 6, 24))
            c.text((540, 700), 'YOUR CLIP HERE', 60, MAG)
            c.text((540, 780), placeholder, 36, WHITE, 'demi')
            c.text((540, 850), f'{dur:.1f} s', 30, mul(WHITE, .8), 'mono')
        # border traces itself around the window
        per = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        L = 2 * ((x1 - x0) + (y1 - y0)) * seg(lt, 0, 0.6)
        pts = [per[0]]
        for i in range(4):
            a, b = per[i], per[i + 1]
            d = math.dist(a, b)
            if L >= d:
                pts.append(b)
                L -= d
            else:
                pts.append(lerp2(a, b, L / d))
                break
        c.line(pts, mul(CYAN, .9), 3)
        o = 16 + 5 * math.sin(lt * 5)
        c.brackets(x0 - o, y0 - o, x1 + o, y1 + o, ORANGE, 70, 5)
        sy = y0 + (lt * 320) % (y1 - y0)
        c.line([(x0 + 4, sy), (x1 - 4, sy)], mul(CYAN, .3), 2)
        # REC tag + timer above the window
        a = seg(lt, 0.2, 0.6)
        tw = font(26 * S).getlength(tag) / S + 80
        c.rect(x0, y0 - 76, x0 + tw, y0 - 22, mul(CYAN, a), 3, fill=DARK, r=10)
        if int(lt * 2) % 2 == 0:
            c.circle((x0 + 28, y0 - 49), 10, RED, fill=RED)
        c.text((x0 + 50, y0 - 49), tag, 26, mul(WHITE, a), 'heavy', 'lm')
        c.text((x1, y0 - 49), f'REC {lt:04.1f}s', 24, mul(CYAN, a), 'mono', 'rm')
        if kind == 'intro':
            lower_third(c, lt)
        elif chip:
            info_chip(c, lt, *chip)
    s.slot_kind = kind
    return s


# (duration, scene, title, subtitle); start/end times are computed below
TIMELINE = [
    (4.0, s_hook, 'NO GPS. NO PILOT.', 'So how does it know where it is?'),
    (4.0, slot('intro'), '', ''),
    (3.0, slot('hand'), '', ''),
    (4.0, s_radio, 'LAPTOP TO DRONE', 'one order over radio: go to this point'),
    (4.0, s_square, 'THE TEST', 'fly a 0.5 m square, 0.5 m off the floor'),
    (5.0, s_flow, 'OPTICAL FLOW', 'a tiny camera watches the floor slide past'),
    (4.0, s_laser, 'LASER = HEIGHT', 'measures exactly how high it is'),
    (4.0, s_imu, 'MOTION SENSORS', 'feel every tilt and push'),
    (5.0, s_kalman, 'KALMAN FILTER', 'blends all three into one best guess'),
    (5.0, s_control, 'COMPARE. CORRECT.', 'and repeat, hundreds of times a second'),
    (4.0, slot('flight'), '', ''),
    (5.0, s_corners, 'SCORE EVERY CORNER', 'how far off was it?'),
    (4.0, s_split, "IT THINKS IT'S PERFECT…", "but it's grading its own homework"),
    (3.5, s_tape, 'IS IT?', 'checking with a tape measure'),
]
SCENES, _t = [], 0.0
for _d, _fn, _title, _sub in TIMELINE:
    SCENES.append((_t, _t + _d, _fn, _title, _sub))
    _t += _d
DURATION = SCENES[-1][1]


def make_bg():
    bg = Image.new('RGB', (W, H), NAVY)
    d = ImageDraw.Draw(bg)
    for x in range(0, W + 1, 60):
        d.line([(x, 0), (x, H)], fill=(14, 30, 62) if x % 300 else (20, 44, 86), width=1)
    for y in range(0, H + 1, 60):
        d.line([(0, y), (W, y)], fill=(14, 30, 62) if y % 300 else (20, 44, 86), width=1)
    # vignette
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.55 * (((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.7)) ** 2)
    arr = np.asarray(bg).astype(np.float32) * np.clip(v, 0.35, 1)[..., None]
    return arr


def draw_caption(img, title, sub, a):
    if a <= 0:
        return
    d = ImageDraw.Draw(img)
    ty = 330 - 20 * (1 - a)
    size = 76
    while d.textlength(title, font=font(size)) > 960:
        size -= 2
    col = tuple(int(255 * a) for _ in range(3))
    d.text((540, ty), title, font=font(size), fill=col, anchor='mm',
           stroke_width=5, stroke_fill=(int(4 * a), int(10 * a), int(25 * a)))
    ssize = 42
    while d.textlength(sub, font=font(ssize, 'demi')) > 960:
        ssize -= 2
    scol = (int(CYAN[0] * a), int(CYAN[1] * a), int(CYAN[2] * a))
    d.text((540, ty + 80), sub, font=font(ssize, 'demi'), fill=scol, anchor='mm',
           stroke_width=4, stroke_fill=(4, 10, 25))


def find_scene(t):
    for sc in SCENES:
        if sc[0] <= t < sc[1]:
            return sc
    return SCENES[-1]


def layers(fn, lt, dur, last, placeholder=True):
    c = Canvas()
    c.placeholder = placeholder
    fn(c, lt, dur)
    sharp = c.im.resize((W, H), Image.LANCZOS)
    glow = sharp.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(6)).resize((W, H), Image.BILINEAR)
    fade = seg(lt, 0, 0.25) if last else min(seg(lt, 0, 0.25), 1 - seg(lt, dur - 0.18, dur))
    neon = (np.asarray(sharp, np.float32) + 1.6 * np.asarray(glow, np.float32)) * fade
    panel = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    for f in c.panels:
        f(pd)
    pa = np.asarray(panel, np.float32)
    return neon, pa[..., :3], pa[..., 3:4] / 255 * fade


def render(t, bg):
    a, b, fn, title, sub = find_scene(t)
    lt, dur, last = t - a, b - a, b == DURATION
    neon, pc, pa = layers(fn, lt, dur, last)
    out = bg * (1 - pa) + pc * pa + neon
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    cap = seg(lt, 0.05, 0.35)
    if not last:
        cap = min(cap, 1 - seg(lt, dur - 0.12, dur))
    if title:
        draw_caption(img, title, sub, cap)
    return img


def render_overlay(fn, lt, dur):
    """Same frame and labels as the slot, but transparent everywhere else (RGBA)."""
    neon, pc, pa = layers(fn, lt, dur, False, placeholder=False)
    an = np.clip(neon.max(axis=2, keepdims=True) / 255 * 1.4, 0, 1)
    cn = np.clip(neon / np.maximum(an, 1e-3), 0, 255)
    ao = an + pa * (1 - an)
    co = (cn * an + pc * pa * (1 - an)) / np.maximum(ao, 1e-3)
    rgba = np.concatenate([co, ao * 255], axis=2)
    return np.clip(rgba, 0, 255).astype(np.uint8)


def main():
    bg = make_bg()
    if '--preview' in sys.argv:
        times = [2.5, 6.5, 10, 13, 17, 22, 26, 34, 43, 47, 52, 57]
        thumbs = [render(t, bg).resize((270, 480)) for t in times]
        sheet = Image.new('RGB', (270 * 6, 480 * 2))
        for i, th in enumerate(thumbs):
            sheet.paste(th, ((i % 6) * 270, (i // 6) * 480))
        sheet.save(os.path.join(HERE, 'preview.png'))
        for t in [float(x) for x in sys.argv[2:]]:
            render(t, bg).save(os.path.join(HERE, f'frame_{t:05.1f}.png'))
        return
    import imageio_ffmpeg
    path = os.path.join(HERE, 'explainer.mp4')
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=FPS, codec='libx264', pix_fmt_out='yuv420p',
                                    output_params=['-crf', '18', '-preset', 'medium', '-movflags', '+faststart'],
                                    macro_block_size=8)
    w.send(None)
    n = int(DURATION * FPS)
    for i in range(n):
        w.send(render(i / FPS, bg).tobytes())
        if i % 60 == 0:
            print(f'{i}/{n}', flush=True)
    w.close()
    print('saved', path)
    # transparent overlays (ProRes 4444 with alpha) for each clip slot
    for a, b, fn, _, _ in SCENES:
        kind = getattr(fn, 'slot_kind', None)
        if not kind:
            continue
        opath = os.path.join(HERE, f'overlay_{kind}.mov')
        ow = imageio_ffmpeg.write_frames(opath, (W, H), fps=FPS, pix_fmt_in='rgba', codec='prores_ks',
                                         pix_fmt_out='yuva444p10le',
                                         output_params=['-profile:v', '4444', '-vendor', 'apl0', '-qscale:v', '11'],
                                         macro_block_size=8)
        ow.send(None)
        for i in range(int(round((b - a) * FPS))):
            ow.send(render_overlay(fn, i / FPS, b - a).tobytes())
        ow.close()
        print('saved', opath)


if __name__ == '__main__':
    main()
