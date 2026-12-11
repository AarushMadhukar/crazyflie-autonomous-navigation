"""Build a labelled image dataset from recorded AI deck flights: every camera frame -> real distance
to the obstacle ahead (cm). Labels come from the drone's Flow-deck track, scaled so it ends at the
tape-measured stop distance (same method used to evaluate EdgeFlow). Later: OptiTrack labels.

  ~/crazyflie/nn-env/bin/python ~/crazyflie/nn/build_dataset.py
Writes nn/data/dataset.npz: images (N,122,162) uint8, dist_cm (N,), seq (N,) sequence index, names.
"""
import csv, json, os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SIZE = (162, 122)                       # half the camera resolution (w, h)


def load_video(v):
    T = np.array([float(r['time']) for r in csv.DictReader(open(v + '.csv'))])
    c = cv2.VideoCapture(v + '_raw.mp4'); F = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        F.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    n = min(len(T), len(F))
    return T[:n], F[:n]


def bench_truth(js, end_real, start=200):
    B = np.array(json.load(open(js))['rows_t_x_speed_div_cameracm'])
    k = (start - end_real) / (B[-1, 1] * 100)
    return lambda t: (start - np.interp(t, B[:, 0], B[:, 1]) * 100 * k) if B[0, 0] <= t <= B[-1, 0] else None


def flight_truth(js, v):
    r = json.load(open(js)); fl = np.array(r['flown']); rows = list(csv.DictReader(open(v + '.csv')))
    divs = {row['div']: float(row['time']) for row in rows if row['div']}
    tm = np.median([divs[str(x[2])] - x[0] for x in r['readings'] if str(x[2]) in divs])   # flight clock -> video clock
    ft = fl[:, 0] + tm
    obj = r['object_cm']; k = (obj - r['real_cm']) / r['hover_est_x_cm']
    air = fl[:, 3] > 0.3 if fl.shape[1] > 3 else np.ones(len(fl), bool)
    return lambda t: (obj - np.interp(t, ft, fl[:, 1]) * 100 * k) if ft[air][0] <= t <= ft[air][-1] else None


SEQS = [
    ('bench posters 1', 'look_stop_20261209_155232', lambda v: bench_truth('look_bench_20261209_155311.json', 50)),
    ('bench posters 2', 'look_stop_20261209_160235', lambda v: bench_truth('look_bench_20261209_160308.json', 45)),
    ('flight posters 1', 'look_stop_20261209_153057', lambda v: flight_truth('look_stop_20261209_153058.json', v)),
    ('flight posters 2', 'look_stop_20261209_162120', lambda v: flight_truth('look_stop_20261209_162122.json', v)),
    ('flight chair', 'look_stop_20261209_163130', lambda v: flight_truth('look_stop_20261209_163131.json', v)),
    ('flight gate', 'look_stop_20261209_165029', lambda v: flight_truth('look_stop_20261209_165030.json', v)),
]


def main():
    os.chdir(ROOT)
    imgs, dist, seq, names = [], [], [], []
    for si, (name, base, truth) in enumerate(SEQS):
        v = os.path.join('videos', base)
        T, F = load_video(v)
        f = truth(v)
        n0 = len(dist)
        for t, img in zip(T, F):
            d = f(t)
            if d is None or not 20 <= d <= 260:
                continue
            imgs.append(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)); dist.append(d); seq.append(si)
        names.append(name)
        dd = np.array(dist[n0:])
        print(f'{name:18s} {len(dd):4d} frames, distance {dd.min():.0f}-{dd.max():.0f} cm' if len(dd) else f'{name}: none')
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    out = os.path.join(HERE, 'data', 'dataset.npz')
    np.savez_compressed(out, images=np.array(imgs, np.uint8), dist_cm=np.array(dist, np.float32),
                        seq=np.array(seq, np.int16), names=np.array(names))
    print(f'{len(dist)} labelled frames -> {out}')


if __name__ == '__main__':
    main()
