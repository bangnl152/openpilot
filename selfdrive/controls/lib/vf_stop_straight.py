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
only moves toward 0, at most STRAIGHT_RATE per second (about 35 deg/s, never
away from straight), so when lateral drops at the
stop (it does on VinFast, and the packaged controller then holds the wheel
where it was: -34.5 deg on 000000d4) the wheel is held straight.

Pulling away after a stop (aEgo > PULL_A for PULL_S, or past
APPROACH_KPH) the model's curvature comes back under rules, not at once
(000000d4 13:37:04 asked -85..-93 deg at 2-3 km/h): |k| is capped at PULL_CAP
(about 10 deg on VF9) up to PULL_CAP_KPH[0], the cap opens to PULL_CAP_OPEN at
PULL_CAP_KPH[1], and k moves at most PULL_RATE per second (about 20 deg/s), so
the wheel never jerks. A blinker (a turn from the stop line), or the driver
having taken the wheel while pulling away (they steer the turn themselves;
steeringPressed, not just lateral dropping: it drops by itself around a stop
too), lifts the cap and keeps only BLINKER_RATE,
starting from where the wheel is. The rules end above PULL_END_KPH once the output has
caught up with the model.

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
PULL_A = 0.25             # m/s^2: pulling away (a 1-2 km/h creep to the stop wobbles +-0.15: 000000bc 07:33:54)
PULL_S = 0.2              # s: ... held this long
STRAIGHT_RATE = 0.008     # 1/m per s: ~35 deg/s back to straight

PULL_CAP = 0.0025         # 1/m: ~10 deg of wheel on VF9 (4275 deg per 1/m on 000000d4)
PULL_CAP_KPH = (10.0, 20.0)
PULL_CAP_OPEN = 0.02      # 1/m: the cap at PULL_CAP_KPH[1], ~85 deg
PULL_RATE = 0.005         # 1/m per s: ~20 deg/s
BLINKER_RATE = 0.03       # 1/m per s: ~130 deg/s, a turn from the line
PULL_END_KPH = 20.0
PULL_END_GAP = 0.0002     # 1/m: output caught up with the model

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


def pull_cap(v_kph: float) -> float:
  lo, hi = PULL_CAP_KPH
  if v_kph <= lo:
    return PULL_CAP
  if v_kph >= hi:
    return PULL_CAP_OPEN
  return PULL_CAP + (PULL_CAP_OPEN - PULL_CAP) * (v_kph - lo) / (hi - lo)


class StopStraight:
  def __init__(self, param_path=PARAM_PATH):
    self.param_path = param_path
    self.enabled = stop_straight_enabled(param_path)
    self._check = 0
    self.holding = False
    self.pulling = False      # pulling away after a stop: cap + rate limit
    self.driver_turned = False  # the driver took the wheel while pulling away: no cap
    self.out = 0.0            # last curvature sent while lateral was on
    self._accel_t = 0.0       # how long aEgo has been above PULL_A

  def _update_hold(self, v_kph: float, a_ego: float, standstill: bool, dt: float) -> None:
    self._accel_t = self._accel_t + dt if a_ego > PULL_A else 0.0
    stopped = standstill or v_kph < STOPPED_KPH
    if (stopped and self._accel_t < PULL_S) or (v_kph < APPROACH_KPH and a_ego < BRAKE_A):
      self.holding = True
      self.pulling = False
      self.driver_turned = False
    elif self.holding and (v_kph >= APPROACH_KPH or self._accel_t >= PULL_S):
      self.holding = False
      self.pulling = True

  def update(self, curvature: float, v_ego: float, a_ego: float, standstill: bool, lat_active: bool,
             blinker: bool = False, steering_pressed: bool = False, dt: float = DT_CTRL) -> float:
    self._check += 1
    if self._check >= PARAM_CHECK_FRAMES:
      self._check = 0
      self.enabled = stop_straight_enabled(self.param_path)

    if not self.enabled:
      self.holding = self.pulling = self.driver_turned = False
      self.out = curvature
      return curvature

    v_kph = float(v_ego) / KPH
    self._update_hold(v_kph, a_ego, standstill, dt)
    if self.pulling and steering_pressed:
      self.driver_turned = True   # the driver steers this pull-away themselves (lateral also drops on VinFast)

    if not lat_active:
      # nothing is steered (controlsd passes the car's own curvature)
      if v_kph >= PULL_END_KPH:
        self.pulling = False  # the driver took it up to speed
      # start from where the wheel is: the driver may have turned it (taking the wheel drops lateral),
      # and snapping back to straight when they let go mid-turn would yank it
      self.out = curvature
      return curvature

    k = curvature
    if self.holding:
      # only toward straight, never faster than STRAIGHT_RATE
      step = STRAIGHT_RATE * dt
      k = self.out - min(step, abs(self.out)) * (1.0 if self.out > 0.0 else -1.0)
    if self.pulling:
      if blinker or self.driver_turned:
        rate = BLINKER_RATE
      else:
        cap = pull_cap(v_kph)
        k = min(cap, max(-cap, k))
        rate = PULL_RATE
      step = rate * dt
      k = self.out + min(step, max(-step, k - self.out))
      if v_kph >= PULL_END_KPH and abs(k - curvature) < PULL_END_GAP:
        self.pulling = False
    self.out = k
    return k
