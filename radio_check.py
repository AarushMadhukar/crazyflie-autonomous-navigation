"""Radio link check, with an optional arm/disarm test. Never takes off.

  ./crazyflie-env/bin/python radio_check.py          # link + battery + status only
  ./crazyflie-env/bin/python radio_check.py --arm    # also arm for 3 s, then disarm

WARNING for --arm: on the Brushless, arming may spin the motors slowly.
Keep hands clear of the propellers (or remove them) and the drone on a flat surface.
"""
import argparse
import sys
import time

import cf_common


def status(scf):
    sv = scf.cf.supervisor
    return (f'can be armed={sv.can_be_armed}  armed={sv.is_armed}  '
            f'can fly={sv.can_fly}  locked={sv.is_locked}  tumbled={sv.is_tumbled}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='store_true', help='arm for 3 seconds, then disarm')
    ap.add_argument('--uri', default=cf_common.DEFAULT_URI)
    args = ap.parse_args()

    cf_common.init()
    print(f'1. Connecting over radio to {args.uri} ...')
    t0 = time.time()
    try:
        scf = cf_common.connect(args.uri)
        scf.open_link()
    except Exception as e:
        sys.exit(f'   FAILED: {e}\n   Is the drone on and the Crazyradio plugged in?')
    print(f'   Connected in {time.time() - t0:.1f} s')

    try:
        vbat = cf_common.read_once(scf, [('pm.vbat', 'float')])['pm.vbat']
        print(f'2. Battery: {vbat:.2f} V')

        # Round-trip test: 20 parameter reads over the radio
        t0 = time.time()
        for _ in range(20):
            scf.cf.param.get_value('stabilizer.estimator')
        print(f'3. Radio round trips: 20 OK, {(time.time() - t0) / 20 * 1000:.0f} ms average')

        print(f'4. Status: {status(scf)}')

        if args.arm:
            print('5. ARMING for 3 seconds - keep clear of the propellers ...')
            scf.cf.supervisor.send_arming_request(True)
            time.sleep(1.0)
            print(f'   {status(scf)}')
            time.sleep(2.0)
            scf.cf.supervisor.send_arming_request(False)
            time.sleep(1.0)
            print(f'   Disarmed. {status(scf)}')
    finally:
        if args.arm:  # always leave the drone disarmed, even after Ctrl+C or an error
            scf.cf.supervisor.send_arming_request(False)
        scf.close_link()
    print('\nRadio link is working.')


if __name__ == '__main__':
    main()
