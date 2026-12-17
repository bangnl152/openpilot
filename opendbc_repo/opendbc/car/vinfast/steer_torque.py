"""EPS LATE_CON torque factor. Interpolation from vf-dev-c3xl / origin/vf6.

Max angle for full factor:
  VF6 / VF7 Plus / VF8 Plus          180
  VF8 2023-24 production / VF9        90
  VF8 non-production only            470
"""
from pathlib import Path

_VF6_MAX_ANGLE = 180.0
_VF6_MIN_FACTOR = 0.5
_VF6_MAX_FACTOR = 1.0

# Production VF8/VF9: 0.5 at center, 0.9 at the 90° cap.
_VF8_MIN_FACTOR = 0.5
_VF8_MAX_FACTOR = 0.9
_VF8_VF9_PROD_MAX_ANGLE = 90.0
_VF8_NON_PROD_MAX_ANGLE = 470.0

_VF6_PLATFORMS = ("VINFAST_VF6", "VINFAST_VF7_PLUS", "VINFAST_VF8_PLUS")
# 2023-24 VF8 is the production car. 470° is not its torque-factor scale.
_VF8_NON_PROD = ()
_VF8_VF9_PROD = ("VINFAST_VF8", "VINFAST_VF9", "VINFAST_VF8_ECO")


def _fp(car_fingerprint) -> str:
  return getattr(car_fingerprint, "name", None) or str(car_fingerprint or "")


def is_vf6_platform(car_fingerprint) -> bool:
  fp = _fp(car_fingerprint)
  return fp in _VF6_PLATFORMS or fp.startswith("VINFAST_VF6") or fp.startswith("VINFAST_VF7")


def is_vf8_non_production(car_fingerprint) -> bool:
  return _fp(car_fingerprint) in _VF8_NON_PROD


def steer_angle_max(car_fingerprint) -> float:
  fp = _fp(car_fingerprint)
  if is_vf6_platform(fp):
    return _VF6_MAX_ANGLE
  if fp in _VF8_NON_PROD:
    return _VF8_NON_PROD_MAX_ANGLE
  return _VF8_VF9_PROD_MAX_ANGLE


def torque_factor(apply_angle, lat_active, car_fingerprint) -> float:
  abs_angle = abs(apply_angle) if lat_active else 0.0
  max_angle = steer_angle_max(car_fingerprint)
  if is_vf6_platform(car_fingerprint):
    min_tf, max_tf = _VF6_MIN_FACTOR, _VF6_MAX_FACTOR
  else:
    min_tf, max_tf = _VF8_MIN_FACTOR, _VF8_MAX_FACTOR
  if max_angle <= 0.0 or abs_angle >= max_angle:
    return max_tf
  return min_tf + (max_tf - min_tf) * (abs_angle / max_angle)


# Plan-driven Torq_Fact_Req boost for the VF6 platform.
#
# At the angle-keyed 0.5-0.55 floor the VF6 EPS reaches 24-48% of AOLReq below 35°
# and its motor torque sits near 0.1 Nm (36ee93bfc09fde71 00000063/0000014f/00000150/00000148),
# so curves at 55-85 km/h run at ~75-80% of the model's curvature. A flat 0.6 floor
# made lane changes harsh, so the boost follows the model plan instead:
#
#   ff    sustained one-sided planned a_lat 0.3-1.5 s ahead (controlsd, VfPlanLatAccel).
#         A lane change S-curve flips sign inside the window and reads 0.
#   fb    |cmd - actual| low-passed, only while the wheel lags the command and the plan holds a turn.
#   gate  no boost during a lane change / blinker above 25 km/h (VfLaneChange) or a driver press.
#
# The boost is rate limited and added on top of torque_factor().
# /data/params/d/VinFastAdaptiveTorque = 0 turns it off; missing stays on.
DT = 0.01

PLAN_ACCEL_BP = [0.25, 0.6, 1.0, 1.6]
PLAN_ACCEL_BOOST = [0.0, 0.08, 0.18, 0.28]

ERR_MIN_CMD_DEG = 4.0
ERR_TAU_S = 0.4
ERR_BP = [3.0, 6.0, 12.0, 20.0]
ERR_BOOST = [0.0, 0.04, 0.10, 0.15]
# Below 30 km/h the wheel trails a 6-7° straight-road command by 3°+ for more than half
# the time, so the error term only counts once the plan holds a turn.
ERR_GATE_BP = [0.15, 0.4]

MAX_BOOST = 0.35
BOOST_MAX_FACTOR = 0.85
RATE_UP = 0.5
RATE_DOWN = 0.3
RATE_DOWN_LANE_CHANGE = 0.8

PARAM_PATH = Path("/data/params/d/VinFastAdaptiveTorque")
PARAM_CHECK_FRAMES = 100


def _interp(x, xp, fp):
  if x <= xp[0]:
    return fp[0]
  for i in range(1, len(xp)):
    if x <= xp[i]:
      return fp[i - 1] + (fp[i] - fp[i - 1]) * (x - xp[i - 1]) / (xp[i] - xp[i - 1])
  return fp[-1]


def _read_enabled() -> bool:
  try:
    return PARAM_PATH.read_text(encoding="utf-8").strip().lower() not in ("0", "false")
  except OSError:
    return True


def hint_from_params(params) -> tuple[float, bool]:
  plan_accel, lane_change = 0.0, False
  for p in params or ():
    key = p.get("key") if isinstance(p, dict) else getattr(p, "key", None)
    value = p.get("value") if isinstance(p, dict) else getattr(p, "value", None)
    if isinstance(value, (bytes, bytearray)):
      value = value.decode("utf-8", "ignore")
    try:
      if key == "VfPlanLatAccel":
        plan_accel = float(value)
      elif key == "VfLaneChange":
        lane_change = str(value).strip().lower() in ("1", "true")
    except (TypeError, ValueError):
      pass
  return plan_accel, lane_change


class AdaptiveTorque:
  def __init__(self):
    self.boost = 0.0
    self.err_f = 0.0
    self.enabled = _read_enabled()
    self._check = 0

  def update(self, lat_active: bool, cmd_deg: float, actual_deg: float, plan_accel: float,
             lane_change: bool, steering_pressed: bool) -> float:
    self._check += 1
    if self._check >= PARAM_CHECK_FRAMES:
      self._check = 0
      self.enabled = _read_enabled()

    err = cmd_deg - actual_deg
    lagging = abs(cmd_deg) > ERR_MIN_CMD_DEG and err * cmd_deg > 0.0
    self.err_f += ((abs(err) if lagging else 0.0) - self.err_f) * DT / ERR_TAU_S

    target = 0.0
    if self.enabled and lat_active and not lane_change and not steering_pressed:
      ff = _interp(plan_accel, PLAN_ACCEL_BP, PLAN_ACCEL_BOOST)
      fb = _interp(self.err_f, ERR_BP, ERR_BOOST) * _interp(plan_accel, ERR_GATE_BP, [0.0, 1.0])
      target = min(ff + fb, MAX_BOOST)

    if target > self.boost:
      self.boost = min(target, self.boost + RATE_UP * DT)
    else:
      down = RATE_DOWN_LANE_CHANGE if lane_change or not lat_active else RATE_DOWN
      self.boost = max(target, self.boost - down * DT)
    return self.boost


def apply_boost(factor: float, boost: float) -> float:
  if boost <= 0.0:
    return factor
  return max(factor, min(factor + boost, BOOST_MAX_FACTOR))


ADAPTIVE_TORQUE = AdaptiveTorque()
