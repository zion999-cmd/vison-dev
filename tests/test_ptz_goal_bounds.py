"""PTZ goals are bounded at the capability boundary, before the slew.

The physical contract first (audit, 2026-09-26): an SG90 has no position
feedback wire, so there is no external measurement of where the camera actually
points. `ServoPTZ` reports a *logical pose* — the angle it was commanded — and
`PtzMotion` drives goals expressed in that same logical space.

Given that, only the final command was bounded: `pan_to`/`tilt_to` clamped,
while the goal lived unbounded above them and the arrival test compared it back
against the logical pose. A goal outside the axis's travel therefore could
never be satisfied: the emitted step was clamped to the bound, the reported
pose stayed at the bound, the remaining error never shrank, and the goal was
never cleared. The axis was pursued forever.

That is not theoretical. `logs/runtime_20260925_074320.log`, 07:57 — the camera
sits at PAN_MAX while the framing loop asks for pan+15 every frame, producing
**62 identical `Pan → 165` commands in one minute** (and 62 identical
`Pan → 10` against the other stop). Every one was a no-op the runtime believed
had moved the camera, and each re-asserted `moving`/ego-motion.

The contract now:

    requested behavioral goal
        → capability-bounded motion goal
        → slew / rate limiting
        → ServoPTZ command

so a goal outside the travel is truncated *before* the slew, and an axis
already at its bound is asked for nothing at all. The limits themselves are
unchanged — this only stops the layer above from pursuing values the layer
below cannot represent.
"""
import sys

sys.path.insert(0, '.')

from runtime.perception.ptz_motion import MAX_STEP_DEG, PtzMotion
from runtime.perception.servo_ptz import PAN_MAX, PAN_MIN, TILT_MAX, TILT_MIN
from tests.ptz_harness import Anchor, AnchorManager
from tests.ptz_harness import build as build_controller
from tests.ptz_harness import face_at, open_session, tick

T0 = 1000.0
DT = 0.2                    # 5 FPS, the production observation rate
GUARD = 200                 # a walk longer than this never converged


class ClampingServo:
    """`ServoPTZ`'s actual contract, reproduced faithfully: clamp at the command
    boundary and report back exactly the value it was given — because with no
    external feedback the reported angle IS the command. Arrival is instant, so
    every `step()` that has something to say emits."""

    def __init__(self, pan=PAN_MIN, tilt=TILT_MIN):
        self.pan, self.tilt = pan, tilt
        self.moving = False
        self.commands = []

    def pan_to(self, angle):
        self.pan = max(PAN_MIN, min(PAN_MAX, int(angle)))
        self.commands.append(("pan", self.pan))

    def tilt_to(self, angle):
        self.tilt = max(TILT_MIN, min(TILT_MAX, int(angle)))
        self.commands.append(("tilt", self.tilt))


def build(pan=90, tilt=100):
    servo = ClampingServo(pan=pan, tilt=tilt)
    return PtzMotion(servo), servo


def drain(motion, servo, limit=GUARD):
    """Step until the layer has nothing left to emit.

    Returns (commands, converged). Convergence is the property under test: an
    unbounded goal never converges, because every step re-emits.
    """
    for _ in range(limit):
        if not motion.step(T0):
            return servo.commands, True
    return servo.commands, False


def reached(motion, servo, axis="pan"):
    """Drive the layer to rest and return the commands it emitted on `axis`,
    failing if it never stopped."""
    commands, converged = drain(motion, servo)
    assert converged, \
        f"the layer never stopped pursuing the goal: {len(commands)} commands emitted"
    return [v for a, v in commands if a == axis]


def walked_from(start, steps):
    """Every emitted step is bounded, i.e. no bang-bang move."""
    return all(abs(b - a) <= MAX_STEP_DEG for a, b in zip([start] + steps, steps))


# ── The goal is bounded before the slew ──

def test_a_goal_below_pan_min_stops_at_pan_min():
    motion, servo = build(pan=90)
    motion.explore(T0, pan=-40)

    steps = reached(motion, servo)

    assert steps == [70, 50, 30, 10], \
        f"the walk must follow the reachable goal, not the -40 requested: {steps}"
    assert steps[-1] == PAN_MIN
    assert walked_from(90, steps)


def test_a_goal_above_pan_max_stops_at_pan_max():
    motion, servo = build(pan=90)
    motion.explore(T0, pan=400)

    steps = reached(motion, servo)

    assert steps == [110, 130, 150, 165], \
        f"the walk must follow the reachable goal, not the 400 requested: {steps}"
    assert steps[-1] == PAN_MAX


def test_a_goal_below_tilt_min_stops_at_tilt_min():
    motion, servo = build(pan=90, tilt=140)
    motion.explore(T0, tilt=-100)

    steps = reached(motion, servo, axis="tilt")

    assert steps == [120, 100, 95]
    assert steps[-1] == TILT_MIN
    assert walked_from(140, steps)


def test_a_goal_above_tilt_max_stops_at_tilt_max():
    motion, servo = build(pan=90, tilt=100)
    motion.explore(T0, tilt=1000)

    steps = reached(motion, servo, axis="tilt")

    assert steps == [120, 140, 160, 170]
    assert steps[-1] == TILT_MAX
    assert walked_from(100, steps)


# ── A far goal is walked in bounded steps to the bound ──

def test_a_goal_far_past_the_bound_is_walked_in_bounded_steps():
    motion, servo = build(pan=90)
    motion.explore(T0, pan=1000)          # 910° of request

    steps = reached(motion, servo)

    assert walked_from(90, steps), f"no bang-bang move: {steps}"
    assert steps == [110, 130, 150, 165], \
        f"the walk length must follow the bounded goal, not the request: {steps}"


def test_two_requests_past_the_bound_walk_the_same_distance():
    """The truncation happens to the goal, so 175° and 1000° are the same goal."""
    a, servo_a = build(pan=90)
    b, servo_b = build(pan=90)
    a.explore(T0, pan=PAN_MAX + 10)
    b.explore(T0, pan=1000)

    assert reached(a, servo_a) == reached(b, servo_b) == [110, 130, 150, 165]


# ── Reaching the bound ends the request ──

def test_nothing_is_re_emitted_once_the_boundary_is_reached():
    motion, servo = build(pan=90)
    motion.explore(T0, pan=1000)
    reached(motion, servo)
    settled = list(servo.commands)

    for _ in range(50):
        assert motion.step(T0) is False, "a cleared goal must emit nothing"

    assert servo.commands == settled
    assert servo.commands[-1] == ("pan", PAN_MAX)


def test_repeated_outward_requests_at_the_boundary_emit_nothing():
    """The hardware signature: 5 FPS, the target outside the frame, the axis
    already at its stop. Previously one identical boundary command per frame."""
    motion, servo = build(pan=PAN_MAX)

    for i in range(60):
        now = T0 + i * DT
        motion.track(now, pan=PAN_MAX + 15)
        assert motion.step(now) is False

    assert servo.commands == [], \
        "an axis at its bound must be asked for nothing at all"


def test_the_same_at_the_other_stop():
    motion, servo = build(pan=PAN_MIN)

    for i in range(60):
        now = T0 + i * DT
        motion.track(now, pan=PAN_MIN - 15)
        assert motion.step(now) is False

    assert servo.commands == []


def test_an_axis_one_step_short_of_its_bound_moves_once_then_stops():
    motion, servo = build(pan=PAN_MAX - 8)

    for i in range(30):
        now = T0 + i * DT
        motion.track(now, pan=PAN_MAX + 15)
        motion.step(now)

    assert servo.commands == [("pan", PAN_MAX)], \
        "reach the bound once, then stop re-issuing it"


def test_the_axis_can_still_leave_the_boundary_inward():
    """Bounding must not strand the axis: a request back into the travel is
    still honoured in full."""
    motion, servo = build(pan=PAN_MAX)

    motion.track(T0, pan=PAN_MAX)                  # the request that does nothing
    assert motion.step(T0) is False

    motion.explore(T0 + 4.0, pan=100)              # and the way back
    assert reached(motion, servo) == [145, 125, 105, 100]


# ── In-range behaviour is untouched ──

def test_in_range_goals_are_not_truncated():
    motion, servo = build(pan=90, tilt=100)
    motion.explore(T0, pan=150)

    assert reached(motion, servo) == [110, 130, 150]
    assert motion.bounded_goals == 0, "an in-range request is not a truncation"


def test_an_in_range_goal_leaves_the_existing_ownership_rules_alone():
    motion, servo = build(pan=90, tilt=100)
    motion.track(T0, tilt=110)

    assert motion.explore(T0 + 0.5, tilt=95) is False, "tracking still owns the axis"
    motion.step(T0 + 0.5)
    assert servo.commands == [("tilt", 110)], \
        "the tracking goal must still drive the axis, not the dropped explore"
    assert motion.bounded_goals == 0


def test_the_latest_setpoint_still_supersedes_a_pending_one():
    motion, servo = build(pan=90)
    motion.explore(T0, pan=150)
    motion.explore(T0 + 0.1, pan=110)        # 90 -> 110 is one bounded step

    assert reached(motion, servo) == [110]


def test_a_truncation_is_visible_in_telemetry():
    """Silently discarding part of a request is the kind of thing that has to be
    countable from a hardware run."""
    motion, servo = build(pan=90)
    motion.explore(T0, pan=1000)
    motion.survey(T0, tilt=1000)

    assert motion.bounded_goals == 2


def test_a_survey_goal_is_bounded_like_any_other():
    """The startup survey is a movement writer too, so it gets no exemption."""
    motion, servo = build(pan=90)
    motion.survey(T0, pan=PAN_MAX + 50)

    assert reached(motion, servo) == [110, 130, 150, 165]
    assert motion.surveying is True, "bounding must not release the survey's claim"


# ── The real path from the log ──

def _drive_framing(pan, frames=40):
    """A tracking session opened the way the runtime opens one, then frames of a
    target sitting far to the left. Returns the controller and its servo mock."""
    ctrl, servo = build_controller()
    servo.pan = pan
    # The stay path only opens a session at an anchor the camera is near, so the
    # anchor has to sit where the axis does.
    ctrl._anchor_manager = AnchorManager([Anchor(pan=float(pan))])
    open_session(ctrl, servo, T0)
    for i in range(frames):
        tick(ctrl, servo, T0 + i * DT, face_at(-0.45))
    return ctrl, servo


def test_framing_engages_while_there_is_room_to_move():
    """The control for the test below: the identical target does command the
    servo when the axis has travel left, so a zero there means something."""
    _, servo = _drive_framing(pan=90)

    assert servo.pan_to.call_count > 0


def test_framing_at_the_boundary_does_not_command_the_servo():
    _, servo = _drive_framing(pan=PAN_MAX)

    assert servo.pan_to.call_count == 0, \
        f"a face further left of PAN_MAX has nowhere to go: {servo.pan_to.call_args_list}"
