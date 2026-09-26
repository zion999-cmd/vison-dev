"""
Perception - L1: the PTZ capability contract

The boundary between the actuation layer and everything above it:

    Physical / Actuation Init
              ↓  this contract
    Visual Environment Bootstrap
              ↓  viewpoint generation

What it is for. The visual environment bootstrap has to decide which directions
are worth surveying, and that decision needs to know what the PTZ can do. It does
not need to know *how* the PTZ does it. So the actuation layer describes itself
here, once, and the layers above consume that description instead of reaching
into the driver.

What it deliberately does not do. It does not abstract hardware, and it is not a
device framework: there is one producer (the servo driver), one consumer (the
bootstrap), and one small object. It has no fields for capabilities the current
hardware does not have — a later hardware revision that can genuinely measure
position would replace the producer, not add a speculative field here.

── Provenance: logical, not measured ──

Every value this contract carries is the actuation layer's **logical** view of
itself:

  * `pan_limits` / `tilt_limits` are the **configured logical workspace** — the
    range the runtime is allowed to command. They are not measured physical
    travel, and the current hardware cannot supply measured travel.
  * `pose` is the **current logical pose** — the angle the firmware was
    commanded, or reports back. It is not a measurement of where the camera
    actually points.

The reason is a hardware fact, recorded in the issue ledger as the physical
feedback contract: an SG90 is a 3-wire analogue servo whose position loop closes
inside the servo, across its own potentiometer, and that potentiometer is not
wired to the MCU. No measurement of the real pose can reach this process — not
from the firmware, not from the servo. So nothing here may be restated as
"physical travel" or "measured position", and a consumer must not conclude that
the camera physically reached an angle because this contract reports it. What it
can conclude is that the angle was commanded.

`is_measured` states this once, in a form code can check, so the distinction
cannot quietly erode into a comment nobody reads.
"""

from typing import Callable, Optional, Tuple

# The pose source a producer hands in: a live reader, not a value. Reading it
# must be cheap and side-effect free.
PoseReader = Callable[[], Optional[Tuple[int, int]]]


class PtzCapability:
    """What the PTZ actuation layer can offer the layers above it.

    Read-only, but not frozen: `pose` follows the actuator, because the consumer
    asks "has the camera arrived?" after each move it makes. A snapshot would
    answer that question with the pose from before the move.

    Every value is logical. See the module docstring.
    """

    #: Provenance of every value here. False = configured/commanded, never
    #: measured. Not a placeholder for a future sensor — a producer that could
    #: measure position would be a different producer.
    is_measured = False

    def __init__(self, available: bool,
                 pan_limits: Tuple[int, int],
                 tilt_limits: Tuple[int, int],
                 pose: Optional[PoseReader] = None):
        self._available = bool(available)
        self._pan_limits = (int(pan_limits[0]), int(pan_limits[1]))
        self._tilt_limits = (int(tilt_limits[0]), int(tilt_limits[1]))
        self._pose_source = pose

    # ── What is available ──

    @property
    def available(self) -> bool:
        """True when movement can actually be commanded — the serial link is up
        and the driver's worker is running. False is the existing degraded
        state: the axis keeps its configured workspace, but nothing can be
        driven, so there is nothing to survey."""
        return self._available

    # ── The configured logical workspace ──

    @property
    def pan_limits(self) -> Tuple[int, int]:
        """(low, high) logical pan the runtime may command. Configured, not
        measured."""
        return self._pan_limits

    @property
    def tilt_limits(self) -> Tuple[int, int]:
        """(low, high) logical tilt the runtime may command. Configured, not
        measured. On this mount the low end is the level horizon."""
        return self._tilt_limits

    # ── The current logical pose ──

    @property
    def pose(self) -> Optional[Tuple[int, int]]:
        """(pan, tilt) as the actuation layer currently believes it — or None
        when control is unavailable, which is not the same as "at the centre".

        A driver that never opened its port has not driven the servos, and the
        board may have reset them to anywhere, so its centre value is an
        intention rather than knowledge.
        """
        if not self._available or self._pose_source is None:
            return None
        return self._pose_source()
