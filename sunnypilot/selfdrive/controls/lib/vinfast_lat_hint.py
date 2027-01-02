"""Model lateral hints for the VinFast VF6 torque factor (opendbc vinfast/steer_torque.py)."""
import math

from cereal import custom, log

LaneChangeState = log.LaneChangeState

PLAN_T_MIN = 0.3
PLAN_T_MAX = 1.5
BLINKER_MIN_SPEED = 25 / 3.6


def plan_sustained_accel(model_v2) -> float:
  """Smallest planned |a_lat| 0.3-1.5 s ahead while the turn keeps one side.

  A lane change S-curve flips sign inside the window and reads 0."""
  t, yaw, vx = model_v2.position.t, model_v2.orientationRate.z, model_v2.velocity.x
  if not len(t) or len(t) != len(yaw) or len(t) != len(vx):
    return 0.0
  side = 0
  a_min = math.inf
  for ti, w, v in zip(t, yaw, vx, strict=True):
    if ti < PLAN_T_MIN or ti > PLAN_T_MAX:
      continue
    s = (w > 0.0) - (w < 0.0)
    if s == 0 or (side and s != side):
      return 0.0
    side = s
    a_min = min(a_min, abs(w * v))
  return 0.0 if a_min == math.inf else a_min


def lane_change_active(model_v2, car_state) -> bool:
  if model_v2.meta.laneChangeState in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing):
    return True
  return (car_state.leftBlinker or car_state.rightBlinker) and car_state.vEgo > BLINKER_MIN_SPEED


def fill_params(CC_SP, model_v2, car_state) -> None:
  params = CC_SP.init('params', 2)
  params[0].key = "VfPlanLatAccel"
  params[0].type = custom.CarControlSP.ParamType.float
  params[0].value = f"{plan_sustained_accel(model_v2):.3f}".encode()
  params[1].key = "VfLaneChange"
  params[1].type = custom.CarControlSP.ParamType.bool
  params[1].value = b"1" if lane_change_active(model_v2, car_state) else b"0"
