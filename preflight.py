"""Connect to the Crazyflie and run ground checks. Never spins the motors.

Usage:  ./crazyflie-env/bin/python preflight.py [--uri radio://0/80/2M/E7E7E7E7E7]
"""
import argparse
import sys

import cf_common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uri', help='Crazyflie URI (default: scan for one)')
    args = ap.parse_args()

    cf_common.init()
    uri = args.uri or cf_common.find_uri()
    if not uri:
        sys.exit('No Crazyflie found. Is the Crazyradio plugged in and the drone on?')

    print(f'Connecting to {uri} ...')
    with cf_common.connect(uri) as scf:
        problems = cf_common.preflight(scf)

    if problems:
        print('\nNOT READY:')
        for p in problems:
            print(f'  - {p}')
        sys.exit(1)
    print('\nREADY to fly.')


if __name__ == '__main__':
    main()
