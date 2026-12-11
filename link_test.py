"""Radio link test - the drone sits still on the floor, motors never spin.

Streams data from the drone 50 times a second and counts what goes missing.
Run it once with the AI deck attached and once without, to see if the deck's
Wi-Fi is what drops the link.

  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/link_test.py --label "AI deck on"
  ~/crazyflie/crazyflie-env/bin/python ~/crazyflie/link_test.py --label "AI deck off" -s 120
"""
import argparse
import json
import os
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig

HERE = os.path.dirname(os.path.abspath(__file__))
URI = 'radio://0/80/2M/E7E7E7E7E7'
RATE_HZ = 50
GAP_S = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-s', '--seconds', type=int, default=120)
    ap.add_argument('--label', default='')
    ap.add_argument('--uri', default=URI)
    args = ap.parse_args()

    cflib.crtp.init_drivers()
    cf = Crazyflie(rw_cache=os.path.join(HERE, 'cache'))
    connected, lost = threading.Event(), []
    times, quality, rssi = [], [], []
    cf.fully_connected.add_callback(lambda uri: connected.set())
    cf.connection_lost.add_callback(lambda uri, msg: lost.append((time.time(), msg)))
    cf.connection_failed.add_callback(lambda uri, msg: (lost.append((time.time(), msg)), connected.set()))
    cf.link_statistics.link_quality_updated.add_callback(lambda q: quality.append(q))
    cf.link_statistics.uplink_rssi_updated.add_callback(lambda r: rssi.append(r))

    print(f'Connecting to {args.uri} ...')
    cf.open_link(args.uri)
    if not connected.wait(15) or lost:
        print(f'Could not connect: {lost[-1][1] if lost else "timeout"}'); cf.close_link(); return
    ai = int(cf.param.get_value('deck.bcAI'))
    print(f'Connected. AI deck: {"attached" if ai else "not attached"}. '
          f'Testing for {args.seconds} s - leave everything still ...')

    cfg = LogConfig(name='link', period_in_ms=1000 // RATE_HZ)
    cfg.add_variable('pm.vbat', 'float')
    cf.log.add_config(cfg)
    cfg.data_received_cb.add_callback(lambda ts, d, c: times.append(time.time()))
    cfg.start()
    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds and not lost:
            time.sleep(10)
            n = sum(1 for t in times if t > time.time() - 10)
            q = f', link quality {quality[-1]:.0f}%' if quality else ''
            print(f'  {time.time() - t0:4.0f} s: {n / 10 / RATE_HZ * 100:5.1f}% of data received{q}', flush=True)
    except KeyboardInterrupt:
        print('Stopped early.')
    dur = time.time() - t0
    try:
        cfg.stop(); cf.close_link()
    except Exception:
        pass

    got = len(times)
    expected = dur * RATE_HZ
    gaps = [(round(a - t0, 1), round(b - a, 2)) for a, b in zip(times, times[1:]) if b - a > GAP_S]
    if times and time.time() - times[-1] > GAP_S and lost:
        gaps.append((round(times[-1] - t0, 1), round(lost[0][0] - times[-1], 2)))
    res = {'time': time.strftime('%Y-%m-%d %H:%M'), 'label': args.label, 'ai_deck': bool(ai),
           'seconds': round(dur), 'received_pct': round(100 * got / expected, 1) if expected else 0,
           'gaps_over_0.5s': gaps, 'link_lost': lost[0][1] if lost else None,
           'quality_min': min(quality) if quality else None,
           'quality_mean': round(sum(quality) / len(quality), 1) if quality else None,
           'rssi_mean': round(sum(rssi) / len(rssi), 1) if rssi else None}

    print(f'\nResult ({args.label or "no label"}, AI deck {"attached" if ai else "not attached"}):')
    print(f'  Data received:   {res["received_pct"]}% over {res["seconds"]} s')
    print(f'  Gaps over 0.5 s: {len(gaps)}' + (f'  {gaps[:8]}' if gaps else ''))
    if res['quality_mean'] is not None:
        print(f'  Link quality:    mean {res["quality_mean"]}%, worst {res["quality_min"]:.0f}%')
    if res['rssi_mean'] is not None:
        print(f'  Signal (RSSI):   {res["rssi_mean"]} (lower number = stronger signal)')
    print(f'  Link lost:       {"YES - " + str(res["link_lost"]) if lost else "no"}')
    print('  Healthy link: ~99-100% received, no gaps, never lost.')

    path = os.path.join(HERE, 'link_results.json')
    allres = json.load(open(path)) if os.path.exists(path) else []
    allres.append(res)
    json.dump(allres, open(path, 'w'), indent=2)
    print(f'Saved to {path}')


if __name__ == '__main__':
    main()
