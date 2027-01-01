"""Let the red panda send a climate frame while openpilot drives (VinFast, 2026-12-31).

selfdrived wants every panda outside CP.safetyConfigs (here the red panda, InfoCAN) in silent / noOutput; anything
else is a safety mismatch -> controlsMismatch -> "TAKE CONTROL IMMEDIATELY". To send one climate frame pandad puts
the red panda on allOutput for ~0.5 s (selfdrive/pandad/vf_comfort_can.cc: 5 frames 0.1 s apart, then back), so
every climate request while engaged disengaged openpilot (route 00000126, 17:16:23 and 17:17:58 31/12, giờ VN).

selfdrived and MADS also count every cycle a panda not in silent / noOutput is without controls allowed
(mismatch_counter, lateral_mismatch_counter; >= 200 -> controlsMismatch / controlsMismatchLateral). Those counters
never go down while engaged, so each send added ~50 and the 4th send in a row disengaged MADS ("Controls Mismatch:
Lateral", route 00000133 11:15:34 01/01/2027, giờ VN, /comfort test). excused() keeps the red panda out of them too.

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
GAP_S = 0.25            # not asked about for this long: it left allOutput in between (callers skip silent pandas)


class ComfortTxGrace:
  def __init__(self, enabled_fn=comfort_can_enabled, clock=time.monotonic):
    self._enabled_fn = enabled_fn
    self._clock = clock
    self._since = {}            # panda index -> when it was first seen on allOutput, this time
    self._last = {}             # panda index -> last time asked while on allOutput
    self._enabled = False
    self._checked = -1e9

  def tolerated(self, index: int, safety_model) -> bool:
    """Call every cycle for each panda outside CP.safetyConfigs. True: its allOutput is a climate send, not a
    mismatch."""
    if safety_model != SafetyModel.allOutput:
      self._since.pop(index, None)
      self._last.pop(index, None)
      return False
    now = self._clock()
    if index not in self._since or now - self._last.get(index, -1e9) > GAP_S:
      self._since[index] = now   # a new send (the counters only ask while it is on allOutput)
    self._last[index] = now
    start = self._since[index]
    if now - self._checked >= SWITCH_CHECK_S:
      try:
        self._enabled = bool(self._enabled_fn())
      except Exception:
        self._enabled = False
      self._checked = now
    return self._enabled and now - start <= GRACE_S

  def excused(self, index: int, panda_state, n_configs: int) -> bool:
    """For the controls-allowed counters: True for a panda outside CP.safetyConfigs while tolerated() (same cycle,
    same answer: it may be called more than once per cycle)."""
    return index >= n_configs and self.tolerated(index, panda_state.safetyModel)
