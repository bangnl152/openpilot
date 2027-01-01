"""Let the red panda send a climate frame while openpilot drives (VinFast, 2026-12-31).

selfdrived wants every panda outside CP.safetyConfigs (here the red panda, InfoCAN) in silent / noOutput; anything
else is a safety mismatch -> controlsMismatch -> "TAKE CONTROL IMMEDIATELY". To send one climate frame pandad puts
the red panda on allOutput for ~0.5 s (selfdrive/pandad/vf_comfort_can.cc: 5 frames 0.1 s apart, then back), so
every climate request while engaged disengaged openpilot (route 00000126, 17:16:23 and 17:17:58 31/12, giờ VN).

This tolerates exactly that, nothing more:
  - only a panda outside CP.safetyConfigs (the main panda is checked as before),
  - only allOutput (any other unexpected mode is still a mismatch),
  - only with the switch "VinFast - Climate over CAN" on (/data/qmpilot/VfComfortCan = 1),
  - only for GRACE_S without a break: a red panda left on allOutput longer is a mismatch again.
openpilot sends nothing on the red panda's buses (sendcan in the logs: bus 0 only), and pandad only lets 0x405 /
0x220 out on bus 4 in that window, so no driving frame can go out through it.
"""
import time

from cereal import car
from openpilot.common.vf_switch import comfort_can_enabled

SafetyModel = car.CarParams.SafetyModel
GRACE_S = 1.0           # pandad keeps allOutput ~0.51 s per frame
SWITCH_CHECK_S = 1.0    # how often the switch file is read again (only while a panda is on allOutput)


class ComfortTxGrace:
  def __init__(self, enabled_fn=comfort_can_enabled, clock=time.monotonic):
    self._enabled_fn = enabled_fn
    self._clock = clock
    self._since = {}            # panda index -> when it was first seen on allOutput, this time
    self._enabled = False
    self._checked = -1e9

  def tolerated(self, index: int, safety_model) -> bool:
    """Call every cycle for each panda outside CP.safetyConfigs. True: its allOutput is a climate send, not a
    mismatch."""
    if safety_model != SafetyModel.allOutput:
      self._since.pop(index, None)
      return False
    now = self._clock()
    start = self._since.setdefault(index, now)
    if now - self._checked >= SWITCH_CHECK_S:
      try:
        self._enabled = bool(self._enabled_fn())
      except Exception:
        self._enabled = False
      self._checked = now
    return self._enabled and now - start <= GRACE_S
