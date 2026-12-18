import faulthandler
import signal

import mujoco
import pytest

from world_model.v2.nero import adapters as A
from world_model.v2.robots.nero_arm import config as C
from world_model.v2.nero import ik as IK


TIME_LIMIT_DEFAULT_S = 900      # ASSUMED (2026-12-15): wall limit of a test that asks for the `time_limit` fixture without a number; pytest-timeout is not installed in this env


def pytest_configure(config):
    config.addinivalue_line("markers", "time_limit(seconds): the test fails (does not hang) when it runs longer; needs the `time_limit` fixture (usefixtures)")


@pytest.fixture
def time_limit(request):
    """a hung test fails instead of running for hours (a shelf test hung 4 h in the hold tilt search).  SIGALRM raises a test failure in the main thread; faulthandler.dump_traceback_later is the
    backstop for a long call into C code that the signal cannot interrupt: it prints every thread's stack and ends the process 60 s later.  The limit is the number of @pytest.mark.time_limit(n)."""
    mk = request.node.get_closest_marker("time_limit")
    secs = int(mk.args[0]) if mk is not None and mk.args else TIME_LIMIT_DEFAULT_S

    def on_alarm(signum, frame):
        pytest.fail(f"time limit of {secs} s exceeded: {request.node.name}", pytrace=True)
    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(secs)
    faulthandler.dump_traceback_later(secs + 60, exit=True)
    try:
        yield secs
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(scope="module")
def hold():
    m = A.compose_scene(tau=C.tau_limits())
    d = mujoco.MjData(m)
    info = IK.set_hold_state(m, d)
    A.disable_arm_servos(m)
    return m, d, info
