"""VinFast: keep the wheel straight when the car stops.

Near standstill the model's path is a few metres long, so a lateral offset of
10-60 cm reads as a large curvature, and VinFast steers by angle: the angle
does not shrink with speed. Route 000000d4 (19/12, a red light behind another
car, big model on the Jetson): at 4.5 -> 1 km/h the model's curvature went
from 0 to +0.011 and the wheel to -43 deg, it was held at -34.5 deg through
the stop, and pulling away at 2-4 km/h it asked for -91..-100 deg until the
driver took the wheel.

Only when the car is stopping or stopped, never while it is just driving slow
(a queue crawl, a turn): STOPPING is below APPROACH_KPH and braking (aEgo <
BRAKE_A), or below STOPPED_KPH / standstill. Then the final desired curvature
is scaled down to 0 at FACTOR_DOWN per second, so when lateral drops at the
stop (it does on VinFast, and the packaged controller then holds the wheel
where it was: -34.5 deg on 000000d4) the wheel is held straight. The hold
lets go when the car pulls away (aEgo > PULL_A above STOPPED_KPH) or passes
APPROACH_KPH, and the model's steering comes back at FACTOR_UP per second.

On unless /data/qmpilot/VfStopStraight is 0 (the switch "VinFast - Straight
wheel at stops"). Not /data/params/d: manager deletes unknown keys there.
"""
import os
from pathlib import Path

from openpilot.common.realtime import DT_CTRL

KPH = 1 / 3.6
APPROACH_KPH = 6.0        # below this, braking counts as stopping
STOPPED_KPH = 1.0         # below this (or standstill) the car is stopped
BRAKE_A = -0.15           # m/s^2: braking
PULL_A = 0.1              # m/s^2: pulling away
FACTOR_DOWN = 2.0         # 1/s: to straight
FACTOR_UP = 0.5           # 1/s: the model's steering back

PARAM = "VfStopStraight"
STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))
PARAM_PATH = None         # None: STORE_DIRS
PARAM_CHECK_FRAMES = 100


def _paths(path=None) -> list[Path]:
  if path is not None:
    return [Path(path)]
  return [d / PARAM for d in STORE_DIRS]


def stop_straight_enabled(path=PARAM_PATH) -> bool:
  """Default ON. The first readable 0/1 wins."""
  for p in _paths(path):
    try:
      text = p.read_text(encoding="utf-8").strip().lower()
    except OSError:
      continue
    if text in ("0", "false"):
      return False
    if text in ("1", "true"):
      return True
  return True


def set_stop_straight(on: bool, path=PARAM_PATH) -> None:
  text = "1" if on else "0"
  for dest in _paths(path):
    try:
      dest.parent.mkdir(parents=True, exist_ok=True)
      tmp = dest.with_name(dest.name + ".tmp")
      tmp.write_text(text, encoding="utf-8")
      os.replace(tmp, dest)
    except OSError:
      pass


class StopStraight:
  def __init__(self, param_path=PARAM_PATH):
    self.param_path = param_path
    self.enabled = stop_straight_enabled(param_path)
    self._check = 0
    self.factor = 1.0
    self.holding = False

  def _update_hold(self, v_ego: float, a_ego: float, standstill: bool) -> None:
    v = float(v_ego) / KPH
    stopped = standstill or v < STOPPED_KPH
    if stopped or (v < APPROACH_KPH and a_ego < BRAKE_A):
      self.holding = True
    elif v >= APPROACH_KPH or a_ego > PULL_A:
      self.holding = False

  def update(self, curvature: float, v_ego: float, a_ego: float, standstill: bool, lat_active: bool,
             dt: float = DT_CTRL) -> float:
    self._check += 1
    if self._check >= PARAM_CHECK_FRAMES:
      self._check = 0
      self.enabled = stop_straight_enabled(self.param_path)

    if not self.enabled:
      self.factor = 1.0
      self.holding = False
      return curvature

    self._update_hold(v_ego, a_ego, standstill)
    target = 0.0 if self.holding else 1.0
    if target < self.factor:
      # lat off: straight at once (re-engaging at a stop starts straight)
      self.factor = target if not lat_active else max(target, self.factor - FACTOR_DOWN * dt)
    else:
      self.factor = min(target, self.factor + FACTOR_UP * dt)   # pulling away: the model back over 2 s, lat on or off
    if not lat_active:
      return curvature        # controlsd passes the car's own curvature then
    return curvature * self.factor
