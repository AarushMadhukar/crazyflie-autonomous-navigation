"""Shared helpers for Crazyflie + Flow deck v2 flights."""
import os
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger
from cflib.utils.reset_estimator import reset_estimator

DEFAULT_URI = 'radio://0/80/2M/E7E7E7E7E7'
MIN_BATTERY_V = 3.7


def init():
    cflib.crtp.init_drivers()


def find_uri():
    """Return the first Crazyflie found by the Crazyradio, or None."""
    found = cflib.crtp.scan_interfaces()
    return found[0][0] if found else None


def connect(uri):
    return SyncCrazyflie(uri, cf=Crazyflie(rw_cache=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')))


def read_once(scf, variables, period_ms=100):
    """Read a set of log variables once and return them as a dict."""
    cfg = LogConfig(name='once', period_in_ms=period_ms)
    for name, kind in variables:
        cfg.add_variable(name, kind)
    with SyncLogger(scf, cfg) as logger:
        for _, data, _ in logger:
            return data


def preflight(scf):
    """Check decks and battery, reset the estimator. Returns list of problems."""
    cf = scf.cf
    problems = []

    flow = int(cf.param.get_value('deck.bcFlow2'))
    ai = int(cf.param.get_value('deck.bcAI'))
    print(f'  Flow deck v2: {"found" if flow else "MISSING"}')
    print(f'  AI deck:      {"found" if ai else "not detected"}')
    if not flow:
        problems.append('Flow deck v2 not detected')

    vbat = read_once(scf, [('pm.vbat', 'float')])['pm.vbat']
    print(f'  Battery:      {vbat:.2f} V')
    if vbat < MIN_BATTERY_V:
        problems.append(f'Battery low ({vbat:.2f} V < {MIN_BATTERY_V} V)')

    if not problems:
        print('  Resetting Kalman estimator (keep the drone still on the floor)...')
        reset_estimator(scf)
        pos = read_once(scf, [('stateEstimate.x', 'float'),
                              ('stateEstimate.y', 'float'),
                              ('stateEstimate.z', 'float')])
        print(f'  Estimate:     x={pos["stateEstimate.x"]:+.3f}  '
              f'y={pos["stateEstimate.y"]:+.3f}  z={pos["stateEstimate.z"]:+.3f} m')
    return problems


def arm(scf, brushless):
    """The Crazyflie 2.1 Brushless must be armed before motors will spin."""
    if brushless:
        scf.cf.supervisor.send_arming_request(True)
        time.sleep(1.0)


class TakeoffFailed(Exception):
    pass


FLOW_ON_Z = 0.08  # m - Flow deck readings are ignored below this height during takeoff


def takeoff(scf, brushless, height, duration, current_z, poll=None, timeout=3.0):
    """Arm and take off with the Flow deck ignored until FLOW_ON_Z.

    Right at the floor, motor spin-up makes the Flow deck report fake sideways motion
    (~25 cm jump in the estimate), and the controller lurches to 'correct' it. Ignoring
    the Flow deck for the first few cm halved the tilt in tests on 2026-12-08.
    current_z: function returning the latest height estimate (m).
    poll: optional function called while waiting (e.g. a link-loss check).
    """
    p = scf.cf.param
    p.set_value('motion.disable', '1')
    time.sleep(0.2)
    try:
        arm(scf, brushless)
        scf.cf.high_level_commander.takeoff(height, duration)
        end = time.time() + timeout
        while current_z() < FLOW_ON_Z and time.time() < end:
            time.sleep(0.01)
            if poll:
                poll()
        lifted = current_z() >= FLOW_ON_Z
    finally:
        p.set_value('motion.disable', '0')
    if not lifted:
        raise TakeoffFailed(f'the drone did not lift off within {timeout:.0f} s '
                            f'(height {current_z()*100:.0f} cm) - landing/disarming. '
                            'Power-cycle it, check the battery and propellers, and try again.')
