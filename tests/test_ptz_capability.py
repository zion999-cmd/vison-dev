"""The capability contract between actuation and the visual environment.

The layering this pins down:

    Physical / Actuation Init
              ↓  capability contract
    Visual Environment Bootstrap
              ↓  viewpoint generation

Before this, `bootstrap.py` imported `PAN_MIN`/`PAN_MAX`/`TILT_MIN` straight out
of `runtime.perception.servo_ptz` and held the driver instance to read its live
pose. Both are the wrong direction: those constants encode *why* the range is
what it is (SG90 wear margins), and the live attribute's meaning is firmware-echo
semantics. The visual layer has no business knowing either.

What it must know is a logical PTZ workspace, and — critically — the provenance
of it. An SG90 has no externally observable position feedback, so every value
here is the actuation layer's *logical* view of itself: the configured workspace
and the commanded pose. None of it is measured physical travel or a measured
position. These tests exist as much to hold that wording still as to hold the
dependency direction still.
"""
import pathlib
import sys
from unittest.mock import MagicMock

sys.path.insert(0, '.')

from runtime.environment.bootstrap import EnvironmentBootstrap
from runtime.environment.viewpoint import bootstrap_viewpoints
from runtime.perception.ptz_capability import PtzCapability
from runtime.perception.servo_ptz import (PAN_MAX, PAN_MIN, TILT_MAX, TILT_MIN,
                                         ServoPTZ)
from runtime.perception.ptz_motion import PtzMotion

FOV_H = 55.0
# What the configured workspace must generate — the layout the hardware ran on
# 2026-09-26 (log: "6 viewpoints over 155° travel", poses 10,41,72,103,134,165).
CONFIGURED_POSES = [(10, 95), (41, 95), (72, 95), (103, 95), (134, 95), (165, 95)]


def servo(**state):
    """A driver without a serial port. Constructing one opens nothing — only
    `start()` touches hardware, and no test may reach it."""
    s = ServoPTZ(port="/dev/null")
    for k, v in state.items():
        setattr(s, k, v)
    return s


def capability(pan=(10, 165), tilt=(95, 170), pose=(90, 95), available=True):
    return PtzCapability(available=available, pan_limits=pan, tilt_limits=tilt,
                         pose=(lambda: pose) if pose is not None else None)


# ── The contract the driver offers ──

def test_the_driver_offers_a_contract_of_its_configured_workspace():
    cap = servo().capability()

    assert cap.pan_limits == (PAN_MIN, PAN_MAX)
    assert cap.tilt_limits == (TILT_MIN, TILT_MAX)


def test_the_contract_states_that_nothing_in_it_is_measured():
    """The one fact that must never be upgraded: there is no position feedback,
    so the workspace is configured and the pose is commanded."""
    assert PtzCapability.is_measured is False
    assert servo().capability().is_measured is False


def test_control_is_unavailable_before_the_driver_is_running():
    cap = servo().capability()

    assert cap.available is False, "a driver that never started offers no control"


def test_the_pose_is_unknown_when_control_is_unavailable():
    """With no port open, the board may have auto-reset to anywhere. The driver's
    centre value is where it *intends* to be, not where the camera is — so it
    must not be reported as a known pose."""
    assert servo(_running=False).capability().pose is None


def test_the_reported_pose_is_the_drivers_logical_pose():
    assert servo(_running=True, _pan=118, _tilt=127).capability().pose == (118, 127)


def test_the_contract_is_live_not_a_snapshot():
    """The survey asks "has the camera arrived?" *after* each move, so a pose
    frozen at construction would make every arrival test lie."""
    s = servo(_running=True, _pan=90, _tilt=95)
    cap = s.capability()

    s._pan, s._tilt = 44, 108

    assert cap.pose == (44, 108)


# ── Viewpoint generation consumes the contract ──

def test_the_bootstrap_builds_its_layout_from_the_contract():
    boot = EnvironmentBootstrap(MagicMock(), capability())

    assert [v.viewpoint.pose for v in boot.viewpoints] == CONFIGURED_POSES


def test_the_contract_reproduces_the_configured_layout_exactly():
    """The layout is the pure function's output for the configured workspace —
    so wiring the bootstrap to the contract changed no viewpoint."""
    boot = EnvironmentBootstrap(MagicMock(), capability())
    expected = bootstrap_viewpoints(PAN_MIN, PAN_MAX, TILT_MIN, FOV_H)

    assert [v.viewpoint.pose for v in boot.viewpoints] == [v.pose for v in expected]


def test_a_different_logical_workspace_changes_the_layout():
    """The evidence that the visual layer depends on the contract and not on the
    current hardware: a different workspace produces different viewpoints, with
    the actuator's own constants untouched."""
    before = (PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX)

    boot = EnvironmentBootstrap(MagicMock(), capability(pan=(40, 120)))

    poses = [v.viewpoint.pose for v in boot.viewpoints]
    assert poses != CONFIGURED_POSES
    assert poses[0][0] == 40 and poses[-1][0] == 120, \
        f"the layout must span the injected workspace: {poses}"
    assert (PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX) == before, \
        "generating viewpoints must not depend on the actuator's constants"


def test_the_survey_row_is_the_workspaces_low_tilt():
    boot = EnvironmentBootstrap(MagicMock(), capability(tilt=(100, 150)))

    assert all(v.viewpoint.tilt == 100 for v in boot.viewpoints)


def test_the_bootstrap_does_not_reach_into_the_actuator_module():
    """Source guard for the dependency direction. A re-import would be an
    innocent-looking line and would re-open exactly the leak this closes."""
    for path in ("runtime/environment/bootstrap.py",
                 "runtime/environment/viewpoint.py"):
        src = pathlib.Path(path).read_text(encoding="utf-8")
        for name in ("servo_ptz", "PAN_MIN", "PAN_MAX", "TILT_MIN", "TILT_MAX",
                     "ServoPTZ"):
            assert name not in src, f"{path} must not reference {name}"


def test_the_contract_does_not_depend_on_the_driver():
    """It carries a logical workspace; it does not import or restate the driver's
    implementation. It may *explain* why the values are logical — that the
    hardware has no position feedback — and it has to say so somewhere, so the
    guard is about names the driver owns, not about the word "servo"."""
    src = pathlib.Path("runtime/perception/ptz_capability.py").read_text(encoding="utf-8")
    for name in ("servo_ptz", "ServoPTZ", "PAN_MIN", "PAN_MAX", "TILT_MIN",
                 "TILT_MAX", "pyserial", "baud", "PWM"):
        assert name not in src, f"the contract must not reference {name}"


# ── Availability flows through the same object ──

def test_an_unavailable_contract_skips_the_survey():
    boot = EnvironmentBootstrap(MagicMock(), capability(available=False, pose=None))

    boot.start(physical_ok=False)

    assert boot.skipped is True
    assert boot.coverage().observed == 0


def test_main_feeds_availability_from_the_contract():
    """One source for "can we move?": the contract, not a separate boolean
    travelling alongside it."""
    src = pathlib.Path("runtime/main.py").read_text(encoding="utf-8")

    assert "physical_ok=ptz.available" in src, \
        "the lifecycle's input must come from the contract"
    for name in ("PAN_MIN", "PAN_MAX", "TILT_MIN", "TILT_MAX"):
        assert name not in src, \
            f"startup must not reach for the actuator's {name}"


# ── The motion layer is not part of this boundary ──

def test_the_motion_layers_own_bounds_default_to_the_same_workspace():
    """PtzMotion keeps its own bounds on purpose: bounding goals *is* actuator
    boundary enforcement (BI-21), a different job from describing the workspace
    to the visual layer. They must agree, but neither owns the other."""
    servo_ptz = MagicMock()
    servo_ptz.pan, servo_ptz.tilt = 90, 95
    servo_ptz.moving = False

    motion = PtzMotion(servo_ptz)
    cap = capability()

    assert motion._pan_limits == cap.pan_limits
    assert motion._tilt_limits == cap.tilt_limits
