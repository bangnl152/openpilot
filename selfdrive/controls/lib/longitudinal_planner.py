#!/usr/bin/env python3
import math
import numpy as np

import cereal.messaging as messaging
from cereal import log
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource, STOP_DISTANCE, get_T_FOLLOW
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.selfdrive.controls.lib.vn_follow import effective_t_follow, vn_follow_enabled, vn_min_follow_m
from openpilot.selfdrive.controls.lib.vf_departure import DEPART_FINGERPRINTS, VfDeparture
from openpilot.selfdrive.controls.lib.vf_stop_follow import FOLLOW_FINGERPRINTS, VfStopFollow
from openpilot.selfdrive.controls.lib.vf_brake_shaping import VfBrakeShaper, brake_floor_gain
from openpilot.selfdrive.controls.lib.vf_cut_in import VfCutIn
from openpilot.selfdrive.controls.lib.vf_roll_to_gap import VfRollToGap
from openpilot.selfdrive.controls.lib.vf_steady_follow import (GAP_ACCEL_MAX, OPEN_ROAD_ACCEL_MAX, VfSteadyFollow, open_road,
                                                              set_speed_brake_floor)
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP

A_CRUISE_MAX_VALS = [1.6, 1.2, 0.8, 0.6]
A_CRUISE_MAX_BP = [0., 10.0, 25., 40.]
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
ALLOW_THROTTLE_THRESHOLD = 0.4
MIN_ALLOW_THROTTLE_SPEED = 2.5

# Lookup table for turns
_A_TOTAL_MAX_V = [1.7, 3.2]
_A_TOTAL_MAX_BP = [20., 40.]

# VF8/VF9: when model looks like a red-light stop, request ~3% more deceleration
# during the approach, then fade the boost near stop so the final lead/stop gap
# stays at the normal VinFast standstill distance (not inflated by hard braking).
# Thresholds still need committed stop intent so green/coast approaches do not
# brake early, but they must trigger during the approach: while this reads False
# the softening below is what is applied instead.
VF_REDLIGHT_FINGERPRINTS = {"VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF8_PLUS", "VINFAST_VF9"}
VF_REDLIGHT_ACCEL_SCALE = 1.03
VF_REDLIGHT_BRAKE_PROB = 0.60
# The model path is "short" relative to where a free-driving prediction would end,
# so the stop is recognized during the approach instead of in the last few meters.
VF_REDLIGHT_PATH_SHORT_FRAC = 0.55
VF_REDLIGHT_PATH_X_MAX = 60.0      # [m] cap on the short-path threshold
VF_REDLIGHT_PATH_X_MIN = 20.0      # [m] floor on the short-path threshold
VF_REDLIGHT_LEAD_DREL_MIN = 18.0   # [m] a lead past this is not ordinary following
VF_REDLIGHT_LEAD_MOVING_V = 2.0    # [m/s] a lead slower than this is part of the stop
VF_REDLIGHT_MIN_VEGO = 0.8         # [m/s]
# Full +3% above this speed; taper to no boost by the low end (gap control).
VF_REDLIGHT_BOOST_FULL_KPH = 25.0
VF_REDLIGHT_BOOST_FADE_KPH = 8.0
# Debounce the heuristic so the applied scale cannot chatter on noisy model probs.
VF_REDLIGHT_ENGAGE_FRAMES = 3   # ~0.15 s of agreement before committing
VF_REDLIGHT_HOLD_FRAMES = 20    # ~1.0 s of hold once committed

# VF8/VF9: soften the onset of braking so approaches don't start too early, then
# fade the softening back to full authority as the request grows. The fade is what
# keeps a real stop from arriving 22% deeper than the planner intended.
VF_MILD_DECEL_SCALE = 0.93
VF_MILD_SOFTEN_START = 0.4  # [m/s²] full softening below this decel
VF_MILD_DECEL_FLOOR = -1.6  # [m/s²] no softening at or beyond this decel

# VinFast ACC standstill gap behind a stopped lead (radar range), by personality. The MPC keeps
# STOP_DISTANCE 6.0 m and the planner shifts the stopped lead so it settles here; it lets go
# once the lead is past it, so a long gap is also a late launch. 4 m sat on a moto at a red
# light. Over 84 clean stops the MPC raised the stop at 7.1-7.7 m on VF6/VF8/VF9 (the
# personality never reached the table: see vf_stop_lead_gap_m), while after creep the cars
# already rested under 5 m in 38/100 (VF6), 27/104 (VF8) and 8/48 (VF9) stops. 5.5 m on
# aggressive is the VF8/VF9 creep gap; at 5 m a VF8 Plus braking from 90 km/h onto a stopped
# car bottomed out at 3.9 m in the closed-loop test, under the 4 m that sat on a moto.
VF_STOP_LEAD_GAP_M = {
  int(log.LongitudinalPersonality.aggressive): 5.5,
  int(log.LongitudinalPersonality.standard): 6.5,
  int(log.LongitudinalPersonality.relaxed): 7.5,
}

# VinFast: above ~70 km/h the car delivers ~0.3-0.35 m/s² of a larger request and surges around it
# (VF6 00000069 70-100 km/h: +0.90 asked, +0.33 delivered, 0.2 s accel std 0.59-0.74 against 0.12
# when +0.35 is asked). Request only what it tracks; the clip rate limit ramps the cap in.
VF_HIGHWAY_ACCEL_BP = [65. * CV.KPH_TO_MS, 72. * CV.KPH_TO_MS]
VF_HIGHWAY_ACCEL_V = [1.0, 0.4]
VF89_HIGHWAY_ACCEL_V = [1.0, 0.55]
VF89_HIGHWAY_FINGERPRINTS = {"VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF8_PLUS", "VINFAST_VF9"}
# Cruise-only brake. A lead, a stop, or FCW still uses the full decel limit.
# -1.2 matches CRUISE_MIN_ACCEL at 65 km/h. Above 72 km/h a set-speed correction
# stays at a light brake. Below 65 km/h the floor eases to the full limit at 30 km/h
# instead of ending: ending it let a held -3 through (VF6 567ee85c1955eff0 000003fd
# seg 77 at 64.7 km/h, and an engage at 64 km/h with a 35 km/h set speed in seg 12).
VF_HIGHWAY_DECEL_BP = [30. * CV.KPH_TO_MS, *VF_HIGHWAY_ACCEL_BP]
VF_HIGHWAY_DECEL_V = [ACCEL_MIN, -1.2, -0.8]

# Set False to restore personality-only T_FOLLOW (no Thông tư 38/2024 floor).
VN_LEGAL_FOLLOW = True


def vf_stop_lead_gap_m(personality, fingerprint=None) -> float:
  # selfdriveState.personality is a capnp enum: int() raises on it, so read .raw. Before, every
  # car on the road fell back to standard here.
  try:
    key = int(getattr(personality, "raw", personality))
  except (TypeError, ValueError):
    key = int(log.LongitudinalPersonality.standard)
  return VF_STOP_LEAD_GAP_M.get(key, VF_STOP_LEAD_GAP_M[int(log.LongitudinalPersonality.standard)])


def vf_stop_lead_adjust_m(personality, fingerprint=None) -> float:
  """How far to shift a stopped lead so the standstill gap matches personality.

  The MPC subtracts this from the obstacle position and settles where
  `obstacle - x_ego == STOP_DISTANCE`, so the gap it holds is
  `STOP_DISTANCE + adjust`. The sign therefore follows the room wanted beyond
  STOP_DISTANCE: -0.5 m on aggressive, +1.5 m on relaxed.
  """
  return vf_stop_lead_gap_m(personality, fingerprint) - STOP_DISTANCE


def get_max_accel(v_ego, vinfast=False, fingerprint=None):
  a_max = np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS)
  if vinfast and v_ego > VF_HIGHWAY_ACCEL_BP[0]:
    vals = VF89_HIGHWAY_ACCEL_V if fingerprint in VF89_HIGHWAY_FINGERPRINTS else VF_HIGHWAY_ACCEL_V
    a_max = min(a_max, np.interp(v_ego, VF_HIGHWAY_ACCEL_BP, vals))
  return a_max


def limit_vf_highway_cruise_brake(a_target: float, v_ego: float, *, vinfast: bool, cruise: bool,
                                  should_stop: bool, fcw: bool, red_light: bool,
                                  prev_a: float | None = None, dt: float = DT_MDL) -> float:
  """Keep a VinFast set-speed brake from becoming a hard stop on the highway.

  Lead following, a stop request, FCW, and a committed red light are unchanged.
  When raising a deeper brake (e.g. a brief lead dropout mid-brake) up to the
  cruise floor, ease out at HIGHWAY_BRAKE_RELEASE_SLEW instead of snapping.
  """
  if not vinfast or not cruise or should_stop or fcw or red_light or a_target >= 0.0:
    return float(a_target)
  floor = float(np.interp(v_ego, VF_HIGHWAY_DECEL_BP, VF_HIGHWAY_DECEL_V))
  if a_target >= floor:
    return float(a_target)
  if prev_a is not None and prev_a < floor:
    return float(max(a_target, min(floor, prev_a + HIGHWAY_BRAKE_RELEASE_SLEW * dt)))
  return float(floor)


def is_vf_red_light_slowdown(sm, CP) -> bool:
  """Heuristic red-light stop intent for VF8/VF9 (no dedicated cereal flag)."""
  if CP.carFingerprint not in VF_REDLIGHT_FINGERPRINTS:
    return False

  CS = sm['carState']
  if CS.standstill or CS.vEgo < VF_REDLIGHT_MIN_VEGO:
    return False

  model = sm['modelV2']
  action = model.action
  lead = sm['radarState'].leadOne
  # A stopped or crawling lead is part of the stop (a queue at a light), not an
  # ordinary follow target, so it must not disqualify the committed-stop path.
  ordinary_following = (lead.status and float(lead.dRel) <= VF_REDLIGHT_LEAD_DREL_MIN
                        and float(lead.vLead) > VF_REDLIGHT_LEAD_MOVING_V)

  brake_probs = model.meta.disengagePredictions.brakePressProbs
  brake_prob = float(brake_probs[1]) if len(brake_probs) > 1 else 0.0
  desired_a = float(action.desiredAcceleration)
  should_stop = bool(action.shouldStop)

  model_x = model.position.x
  free_path = CS.vEgo * ModelConstants.T_IDXS[-1] * VF_REDLIGHT_PATH_SHORT_FRAC
  path_limit = np.clip(free_path, VF_REDLIGHT_PATH_X_MIN, VF_REDLIGHT_PATH_X_MAX)
  path_short = len(model_x) > 0 and float(model_x[-1]) < path_limit

  # Red-light-like: committed stop intent with a path much shorter than free driving.
  # Keep thresholds high so green/coast approaches do not brake early.
  if ordinary_following:
    return False
  if should_stop and desired_a < -0.5 and path_short:
    return True
  if brake_prob > VF_REDLIGHT_BRAKE_PROB and desired_a < -0.5 and path_short:
    return True
  if path_short and desired_a < -0.7 and brake_prob > 0.45:
    return True
  return False


def vf_red_light_accel_scale(v_ego: float) -> float:
  """Speed-dependent red-light decel scale.

  Full +3% above ``VF_REDLIGHT_BOOST_FULL_KPH``, linearly fades to 1.0 by
  ``VF_REDLIGHT_BOOST_FADE_KPH`` so the final standstill gap matches normal ACC.
  """
  v_kph = max(float(v_ego), 0.0) * 3.6
  if v_kph >= VF_REDLIGHT_BOOST_FULL_KPH:
    return VF_REDLIGHT_ACCEL_SCALE
  if v_kph <= VF_REDLIGHT_BOOST_FADE_KPH:
    return 1.0
  # Linear fade from full scale → 1.0 between full and fade speeds.
  x = (v_kph - VF_REDLIGHT_BOOST_FADE_KPH) / (VF_REDLIGHT_BOOST_FULL_KPH - VF_REDLIGHT_BOOST_FADE_KPH)
  return 1.0 + (VF_REDLIGHT_ACCEL_SCALE - 1.0) * x


def vf_mild_decel_scale(a_target: float) -> float:
  """Soften the first bit of braking, fading to full authority by the floor.

  There is no step at the floor: a request just under it is scaled almost as
  little as one just past it.
  """
  return float(np.interp(-a_target, [VF_MILD_SOFTEN_START, -VF_MILD_DECEL_FLOOR],
                         [VF_MILD_DECEL_SCALE, 1.0]))


def apply_vf_late_brake(sm, CP, a_target: float, red_light: bool) -> float:
  """VF8/VF9: delay the onset of braking; keep committed stops authoritative."""
  if CP.carFingerprint not in VF_REDLIGHT_FINGERPRINTS or a_target >= 0.0:
    return a_target

  if red_light:
    return float(a_target * vf_red_light_accel_scale(sm['carState'].vEgo))

  scale = vf_mild_decel_scale(a_target)
  lead = sm['radarState'].leadOne
  if lead.status and float(lead.vLead) < 0.5:
    # Finishing a stop behind a stopped car is not braking onset: fade softening out by 10 m.
    scale = float(np.interp(float(lead.dRel), [10.0, 18.0], [1.0, scale]))
  return float(a_target * scale)


# popv2 levels off short of the set speed once the road is a highway.
HIGHWAY_EXPERIMENTAL_V = 60. * CV.KPH_TO_MS
# A model request above this is the leveled-off plan, not a brake. Segment 45
# chatters between about -0.09 and +0.08, and snapping to the cruise cap on
# each zero crossing is the jerk.
HIGHWAY_MODEL_BRAKE = -0.15
HIGHWAY_MODEL_BRAKE_RELEASE = -0.08
HIGHWAY_HARD_MODEL_BRAKE = -0.35
VN_RECEDING_VREL = 1.0     # [m/s] faster lead pulling away does not force timid e2e clamp
# Rise toward the cruise plan, and ease off it, without a step.
HIGHWAY_CLIMB_SLEW = 0.5   # m/s^2 per second
HIGHWAY_RELEASE_SLEW = 1.0
# Letting go of a brake. At the climb rate a four-frame -3.5 took 7 s to clear and
# braked an open road (VF6 567ee85c1955eff0 000003fd segs 51, 77). ISO 15622 jerk at 20 m/s.
HIGHWAY_BRAKE_RELEASE_SLEW = 2.5


def blend_experimental_accel(e2e_accel: float, mpc_accel: float, *, v_ego: float,
                             should_stop: bool, lead_limiting: bool, open_road: bool = False) -> float:
  """Below 60 km/h the model keeps the pedal, including when it is timid.

  At highway speed the cruise plan is the target while the model is not actually
  braking and a lead or a stop is not limiting. The caller slews up to it.
  VinFast: on an open straight road (see vf_steady_follow.open_road) the same holds
  from 35 km/h, or the car never reaches a set speed of 60 or below.
  """
  if (v_ego < HIGHWAY_EXPERIMENTAL_V and not open_road) or should_stop or lead_limiting or float(e2e_accel) < HIGHWAY_MODEL_BRAKE:
    return float(min(e2e_accel, mpc_accel))
  return float(mpc_accel)


def slew_highway_accel(previous: float, target: float, dt: float, *, snap: bool) -> float:
  """Move toward the highway target. A real brake or a city plan is applied at once."""
  if snap:
    return float(target)
  if target >= previous:
    rate = HIGHWAY_BRAKE_RELEASE_SLEW if previous < 0.0 else HIGHWAY_CLIMB_SLEW
    return float(min(target, previous + rate * dt))
  return float(max(target, previous - HIGHWAY_RELEASE_SLEW * dt))


# VF8/VF9: the model keeps shouldStop long after a stopped lead pulls away
# (683068420a0d15ba 00000012/18: green light, lead rolled at 46 s, MRR had it 3 m out and
# at 1.2 m/s by 52 s, the model released at 56.3 s). Once MRR confirms the same track has
# left and the MPC is not stopping, the model gets this long to agree before the MPC goes.
VF_RADAR_LAUNCH_FINGERPRINTS = {"VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF9"}
VF_RADAR_LAUNCH_MOVED_M = 3.0      # [m] same track, from the closest range seen at this stop
VF_RADAR_LAUNCH_VLEAD = 0.8        # [m/s]
VF_RADAR_LAUNCH_HOLD_S = 1.5       # [s] model still stopping after that
VF_RADAR_LAUNCH_MAX_LAT = 1.0      # [m]
VF_RADAR_LAUNCH_DROP_VLEAD = 0.3   # [m/s] the lead stopped again
VF_RADAR_LAUNCH_RELEASE_V = 3.0    # [m/s] rolling past this the model plan owns it again


class VfRadarLaunch:
  def __init__(self):
    self.base = None    # (radarTrackId, closest dRel at this stop)
    self.held = 0.0
    self.active = False

  def update(self, standstill: bool, v_ego: float, lead, e2e_stop: bool, mpc_stop: bool, dt: float) -> bool:
    radar = bool(lead.status) and bool(lead.radar) and abs(float(lead.yRel)) <= VF_RADAR_LAUNCH_MAX_LAT
    if self.active:
      if (not e2e_stop or mpc_stop or not radar or float(lead.vLeadK) < VF_RADAR_LAUNCH_DROP_VLEAD
              or v_ego > VF_RADAR_LAUNCH_RELEASE_V):
        self.active = False
        self.held = 0.0
      return self.active
    if not standstill:
      self.base = None
      self.held = 0.0
      return False
    if not radar:
      self.held = 0.0
      return False
    tid, d = int(lead.radarTrackId), float(lead.dRel)
    if self.base is None or self.base[0] != tid or d < self.base[1]:
      self.base = (tid, d)
    leaving = d - self.base[1] >= VF_RADAR_LAUNCH_MOVED_M and float(lead.vLeadK) >= VF_RADAR_LAUNCH_VLEAD
    self.held = self.held + dt if (leaving and e2e_stop and not mpc_stop) else 0.0
    self.active = self.held >= VF_RADAR_LAUNCH_HOLD_S
    return self.active


def get_coast_accel(pitch):
  return np.sin(pitch) * -5.65 - 0.3  # fitted from data using xx/projects/allow_throttle/compute_coast_accel.py


def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  """
  This function returns a limited long acceleration allowed, depending on the existing lateral acceleration
  this should avoid accelerating when losing the target in turns
  """
  # FIXME: This function to calculate lateral accel is incorrect and should use the VehicleModel
  # The lookup table for turns should also be updated if we do this
  a_total_max = np.interp(v_ego, _A_TOTAL_MAX_BP, _A_TOTAL_MAX_V)
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))

  return [a_target[0], min(a_target[1], a_x_allowed)]


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    # VinFast standstill gap behind a stopped lead (ACC / e2e-off).
    # VF6–VF9: 6 / 7 / 8 m from personality. Recomputed each frame below.
    # Tests can pin vf_stop_lead_adjust_override.
    self.vf_stop_lead_adjust_override = None
    self.mpc.stop_lead_obstacle_adjust_m = (
      vf_stop_lead_adjust_m(log.LongitudinalPersonality.standard, CP.carFingerprint) if CP.brand == "vinfast" else 0.0
    )
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.allow_throttle = True

    self.a_desired = init_a
    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.prev_accel_clip = [ACCEL_MIN, ACCEL_MAX]
    self.output_a_target = 0.0
    self.highway_accel = 0.0
    self.highway_model_braking = False
    self.output_should_stop = False
    self.vf_redlight_count = 0
    self.vf_redlight_hold = 0
    self.vn_follow_m = None
    self.vf_radar_launch = VfRadarLaunch() if CP.carFingerprint in VF_RADAR_LAUNCH_FINGERPRINTS else None
    self.vf_departure = VfDeparture(dt) if CP.carFingerprint in DEPART_FINGERPRINTS else None
    self.vf_follow = VfStopFollow(dt, CP.carFingerprint) if CP.carFingerprint in FOLLOW_FINGERPRINTS else None
    self.vf_brake = VfBrakeShaper() if CP.brand == "vinfast" else None
    self.vf_cut_in = VfCutIn(dt) if CP.brand == "vinfast" else None
    self.vf_roll = VfRollToGap(dt) if CP.brand == "vinfast" else None
    self.vf_steady = VfSteadyFollow(dt) if CP.brand == "vinfast" else None

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def vf_red_light_committed(self, sm) -> bool:
    """Debounced red-light stop intent, held briefly so the scale cannot chatter."""
    if sm['carState'].standstill:
      self.vf_redlight_count = 0
      self.vf_redlight_hold = 0
      return False

    if is_vf_red_light_slowdown(sm, self.CP):
      self.vf_redlight_count = min(self.vf_redlight_count + 1, VF_REDLIGHT_ENGAGE_FRAMES)
    else:
      self.vf_redlight_count = 0

    if self.vf_redlight_count >= VF_REDLIGHT_ENGAGE_FRAMES:
      self.vf_redlight_hold = VF_REDLIGHT_HOLD_FRAMES
    else:
      self.vf_redlight_hold = max(0, self.vf_redlight_hold - 1)

    return self.vf_redlight_hold > 0

  @staticmethod
  def parse_model(model_msg):
    if (len(model_msg.position.x) == ModelConstants.IDX_N and
      len(model_msg.velocity.x) == ModelConstants.IDX_N and
      len(model_msg.acceleration.x) == ModelConstants.IDX_N):
      x = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.position.x)
      v = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.velocity.x)
      a = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.acceleration.x)
      j = np.zeros(len(T_IDXS_MPC))
    else:
      x = np.zeros(len(T_IDXS_MPC))
      v = np.zeros(len(T_IDXS_MPC))
      a = np.zeros(len(T_IDXS_MPC))
      j = np.zeros(len(T_IDXS_MPC))
    if len(model_msg.meta.disengagePredictions.gasPressProbs) > 1:
      throttle_prob = model_msg.meta.disengagePredictions.gasPressProbs[1]
    else:
      throttle_prob = 1.0
    return x, v, a, j, throttle_prob

  def update(self, sm):
    LongitudinalPlannerSP.update(self, sm)

    if len(sm['carControl'].orientationNED) == 3:
      accel_coast = get_coast_accel(sm['carControl'].orientationNED[1])
    else:
      accel_coast = ACCEL_MAX

    v_ego = sm['carState'].vEgo
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    force_slow_decel = sm['controlsState'].forceDecel

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    reset_state = reset_state or not v_cruise_initialized

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    accel_clip = [ACCEL_MIN, get_max_accel(v_ego, self.CP.brand == "vinfast", self.CP.carFingerprint)]
    steer_angle_without_offset = sm['carState'].steeringAngleDeg - sm['liveParameters'].angleOffsetDeg
    accel_clip = limit_accel_in_turns(v_ego, steer_angle_without_offset, accel_clip, self.CP)

    if reset_state:
      self.v_desired_filter.x = v_ego
      # Clip aEgo to cruise limits to prevent large accelerations when becoming active
      self.a_desired = np.clip(sm['carState'].aEgo, accel_clip[0], accel_clip[1])
      self.highway_accel = float(self.a_desired)
      self.highway_model_braking = False
      if self.vf_brake is not None:
        self.vf_brake.reset(self.a_desired)
      if self.vf_cut_in is not None:
        self.vf_cut_in.reset()
      if self.vf_roll is not None:
        self.vf_roll.reset()
      if self.vf_steady is not None:
        self.vf_steady.reset(self.a_desired)

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))
    _, _, _, _, throttle_prob = self.parse_model(sm['modelV2'])
    # Don't clip at low speeds since throttle_prob doesn't account for creep;
    # on an open highway climb, do not let timid gasPressProbs crush the cruise climb.
    _lead1 = sm['radarState'].leadOne
    _open_hw_climb = (
      self.is_e2e(sm)
      and v_ego >= HIGHWAY_EXPERIMENTAL_V
      and not bool(sm['modelV2'].action.shouldStop)
      and float(sm['modelV2'].action.desiredAcceleration) >= HIGHWAY_MODEL_BRAKE
      and not (_lead1.status and float(_lead1.dRel) < max(float(self.vn_follow_m or 0.0), 80.0))
    )
    self.allow_throttle = throttle_prob > ALLOW_THROTTLE_THRESHOLD or v_ego <= MIN_ALLOW_THROTTLE_SPEED or _open_hw_climb

    if not self.allow_throttle:
      clipped_accel_coast = max(accel_coast, accel_clip[0])
      clipped_accel_coast_interp = np.interp(v_ego, [MIN_ALLOW_THROTTLE_SPEED, MIN_ALLOW_THROTTLE_SPEED*2], [accel_clip[1], clipped_accel_coast])
      accel_clip[1] = min(accel_clip[1], clipped_accel_coast_interp)

    # Get new v_cruise and a_desired from Smart Cruise Control and Speed Limit Assist
    v_cruise, self.a_desired = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, self.a_desired, v_cruise)

    if force_slow_decel:
      v_cruise = 0.0

    t_personality = get_T_FOLLOW(sm['selfdriveState'].personality)
    t_follow = None
    t_danger = None
    if self.CP.brand == "vinfast":
      if self.vf_stop_lead_adjust_override is not None:
        self.mpc.stop_lead_obstacle_adjust_m = float(self.vf_stop_lead_adjust_override)
      else:
        self.mpc.stop_lead_obstacle_adjust_m = vf_stop_lead_adjust_m(
          sm['selfdriveState'].personality, self.CP.carFingerprint)
      if VN_LEGAL_FOLLOW and vn_follow_enabled():
        # Smooth highway floor anchored at Thông tư 38/2024 (35/55/70/100 m).
        # Keep MPC's danger-zone constraint on personality T_FOLLOW so far leads approach gently.
        self.vn_follow_m = vn_min_follow_m(v_ego, self.vn_follow_m)
        t_follow = effective_t_follow(v_ego, t_personality, self.vn_follow_m)
        t_danger = t_personality
      else:
        self.vn_follow_m = None
    else:
      self.vn_follow_m = None

    self.mpc.set_weights(prev_accel_constraint, personality=sm['selfdriveState'].personality)
    self.mpc.set_cur_state(self.v_desired_filter.x, self.a_desired)
    mpc_a_max = None
    if self.CP.brand == "vinfast":
      eff_clip_hi = float(np.clip(accel_clip[1], self.prev_accel_clip[1] - 0.05, self.prev_accel_clip[1] + 0.05))
      if eff_clip_hi > 0.1:
        mpc_a_max = eff_clip_hi
    self.mpc.update(sm['radarState'], v_cruise, personality=sm['selfdriveState'].personality,
                    t_follow=t_follow, t_danger=t_danger, a_max=mpc_a_max)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Interpolate 0.05 seconds and save as starting point for next iteration
    a_prev = self.a_desired
    self.a_desired = float(np.interp(self.dt, CONTROL_N_T_IDX, self.a_desired_trajectory))
    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.a_desired + a_prev) / 2.0

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc, output_should_stop_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                                                        action_t=action_t, vEgoStopping=self.CP.vEgoStopping)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    if self.is_e2e(sm):
      lead = sm['radarState'].leadOne
      departing = False
      if self.vf_departure is not None:
        departing = self.vf_departure.update(
          long_active=not long_control_off, standstill=sm['carState'].standstill, v_ego=v_ego, lead=lead,
          model_should_stop=output_should_stop_e2e, model_accel=float(output_a_target_e2e))
      # Inside the legal gap, and whenever the model is braking, keep the lower
      # accel. On an open highway the cruise plan is what reaches the set speed.
      self.output_should_stop = (output_should_stop_e2e and not departing) or output_should_stop_mpc
      mpc_lead = self.mpc.source in (LongitudinalPlanSource.lead0, LongitudinalPlanSource.lead1)
      # qmpilot 2026.12.19-05: a lead inside the legal gap that is pulling away (vRel > +1 m/s)
      # no longer forces the timid e2e clamp.
      vn_lead = (self.vn_follow_m is not None and lead.status
                 and float(lead.dRel) < self.vn_follow_m
                 and float(lead.vRel) <= VN_RECEDING_VREL)
      lead_limiting = mpc_lead or vn_lead
      # VinFast: straight road, no lead in reach, under the set speed: the cruise plan climbs.
      vf_red = is_vf_red_light_slowdown(sm, self.CP)
      vf_open = self.vf_steady is not None and open_road(v_ego, v_cruise, lead, steer_angle_without_offset, vf_red)
      # VinFast: a radar lead the model hangs too far behind: the MPC closes the gap (see vf_steady_follow).
      vf_gap = self.vf_steady is not None and self.vf_steady.update_gap_close(
        v_ego=v_ego, lead=lead, d_des=(t_follow if t_follow is not None else t_personality) * v_ego + STOP_DISTANCE,
        steer_deg=steer_angle_without_offset, red_light=vf_red, should_stop=self.output_should_stop,
        model_accel=float(output_a_target_e2e), vn_follow_m=self.vn_follow_m)
      # qmpilot 2026.12.19-05: on the highway a mild model dip (-0.15) latches "model braking" until the
      # model is back above -0.08, so the climb does not snap on and off around -0.15.
      e2e_a = float(output_a_target_e2e)
      if v_ego < HIGHWAY_EXPERIMENTAL_V or self.output_should_stop or lead_limiting:
        self.highway_model_braking = e2e_a < HIGHWAY_MODEL_BRAKE
      elif self.highway_model_braking:
        if e2e_a >= HIGHWAY_MODEL_BRAKE_RELEASE:
          self.highway_model_braking = False
      elif e2e_a < HIGHWAY_MODEL_BRAKE:
        self.highway_model_braking = True
      effective_e2e_for_blend = min(e2e_a, HIGHWAY_MODEL_BRAKE - 0.01) if self.highway_model_braking else e2e_a
      target = blend_experimental_accel(
        effective_e2e_for_blend, output_a_target_mpc, v_ego=v_ego,
        should_stop=self.output_should_stop, lead_limiting=lead_limiting and not vf_gap, open_road=vf_open or vf_gap)
      if self.highway_model_braking and target == min(effective_e2e_for_blend, output_a_target_mpc):
        target = float(min(e2e_a, output_a_target_mpc))
      if self.vf_departure is not None and self.vf_departure.weight > 0.0:
        w = self.vf_departure.weight
        target = w * float(output_a_target_mpc) + (1.0 - w) * target
      # VinFast: the model stops 7-8 m behind a stopped car and the car then creeps on its own.
      # Roll on with the MPC to the standstill gap instead, and stop once (see vf_roll_to_gap).
      if self.vf_roll is not None:
        model_leads = sm['modelV2'].leadsV3
        seen = len(model_leads) > 0 and len(model_leads[0].x) > 0 and len(model_leads[0].v) > 0
        if self.vf_roll.update(
            v_ego=v_ego, standstill=sm['carState'].standstill,
            long_pid=sm['controlsState'].longControlState == LongCtrlState.pid, lead=lead,
            model_lead_prob=float(model_leads[0].prob) if seen else 0.0,
            model_lead_x=float(model_leads[0].x[0]) if seen else 0.0,
            model_lead_v=float(model_leads[0].v[0]) if seen else 99.0,
            stop_gap=vf_stop_lead_gap_m(sm['selfdriveState'].personality, self.CP.carFingerprint),
            mpc_accel=float(output_a_target_mpc), fcw=self.fcw):
          self.output_should_stop = False
          target = self.vf_roll.accel(v_ego, float(self.output_a_target))
      # A timid model still climbs. A lead, a stop, city speed, or a real brake snaps.
      climbing = ((v_ego >= HIGHWAY_EXPERIMENTAL_V or vf_open or vf_gap) and not self.output_should_stop
                  and (not lead_limiting or vf_gap) and not self.highway_model_braking)
      if climbing and v_ego < HIGHWAY_EXPERIMENTAL_V:
        # Gentle, but never less than the model itself asks for.
        cap = GAP_ACCEL_MAX if vf_gap else OPEN_ROAD_ACCEL_MAX
        target = min(target, max(cap, float(output_a_target_e2e)))
      if v_ego < HIGHWAY_EXPERIMENTAL_V:
        # Behind a lead, a brake from the MPC goes out at once; only the climb is slewed.
        snap = not climbing or (vf_gap and target < self.highway_accel)
      else:
        # qmpilot 2026.12.19-05: on the highway only a stop, an MPC lead (not while closing the gap)
        # or a hard model brake (< -0.35) snaps; mild dips and soft vn_follow edges are eased.
        snap = (self.output_should_stop or (mpc_lead and not vf_gap) or e2e_a < HIGHWAY_HARD_MODEL_BRAKE
                or (vf_gap and target < self.highway_accel))
      output_a_target = slew_highway_accel(self.highway_accel, target, self.dt, snap=snap)
      self.highway_accel = output_a_target
      if not climbing and output_a_target < output_a_target_mpc:
        self.mpc.source = LongitudinalPlanSource.e2e
      if self.vf_radar_launch is not None and self.vf_radar_launch.update(
          sm['carState'].standstill, v_ego, lead, output_should_stop_e2e, output_should_stop_mpc, self.dt):
        self.output_should_stop = False
        output_a_target = output_a_target_mpc
        self.highway_accel = output_a_target
    else:
      output_a_target = output_a_target_mpc
      self.highway_accel = output_a_target
      self.output_should_stop = output_should_stop_mpc

    if self.vf_follow is not None:
      following = self.vf_follow.update(
        long_active=not long_control_off, standstill=sm['carState'].standstill, v_ego=v_ego,
        lead=sm['radarState'].leadOne, model_should_stop=bool(sm['modelV2'].action.shouldStop),
        model_accel=float(sm['modelV2'].action.desiredAcceleration),
        personality=sm['selfdriveState'].personality,
        mpc_gap=vf_stop_lead_gap_m(sm['selfdriveState'].personality, self.CP.carFingerprint))
      if following:
        self.output_should_stop = False
      if self.vf_follow.weight > 0.0:
        w = self.vf_follow.weight
        output_a_target = w * self.vf_follow.accel + (1.0 - w) * output_a_target
        self.highway_accel = output_a_target

    # VF8/VF9: delay the onset of braking; small boost only on committed red-light stops.
    red_light = self.vf_red_light_committed(sm)
    output_a_target = apply_vf_late_brake(sm, self.CP, output_a_target, red_light)
    output_a_target = limit_vf_highway_cruise_brake(
      output_a_target, v_ego, vinfast=self.CP.brand == "vinfast",
      cruise=self.mpc.source == LongitudinalPlanSource.cruise,
      should_stop=self.output_should_stop, fcw=self.fcw, red_light=red_light,
      prev_a=(self.vf_brake.prev if self.vf_brake is not None else None), dt=self.dt)
    if self.vf_steady is not None:
      # VinFast: lowering the set speed with nothing ahead brakes gently (see vf_steady_follow).
      floored = set_speed_brake_floor(
        output_a_target, v_ego=v_ego, v_set=v_cruise_kph * CV.KPH_TO_MS, v_cruise=v_cruise,
        cruise_source=self.mpc.source == LongitudinalPlanSource.cruise, lead=sm['radarState'].leadOne,
        fcw=self.fcw, should_stop=self.output_should_stop, red_light=red_light)
      if floored > output_a_target:
        self.a_desired = max(self.a_desired, floored)
      output_a_target = floored
    if self.vf_brake is not None:
      shaped = self.vf_brake.update(
        output_a_target, v_ego=v_ego, source=self.mpc.source,
        lead_one=sm['radarState'].leadOne, lead_two=sm['radarState'].leadTwo,
        vn_active=(t_follow is not None and t_follow > t_personality), t_follow=t_personality,
        fcw=self.fcw, should_stop=self.output_should_stop, dt=self.dt,
        floor_gain=brake_floor_gain(sm['selfdriveState'].personality, self.CP.carFingerprint),
        stop_gap=vf_stop_lead_gap_m(sm['selfdriveState'].personality, self.CP.carFingerprint))
      if shaped > output_a_target:
        # The MPC carries its own accel forward. Keep it on what is published, or a
        # brake that was never applied comes back on the next frames.
        self.a_desired = max(self.a_desired, shaped)
      output_a_target = shaped

    # VinFast: a car that cut in close and is not closing gets a soft brake, not the MPC's
    # hard one (see vf_cut_in). FCW, a stop, a closing or braking car keep the full brake.
    if self.vf_cut_in is not None:
      softened = self.vf_cut_in.update(output_a_target, v_ego=v_ego, lead=sm['radarState'].leadOne,
                                       fcw=self.fcw, should_stop=self.output_should_stop)
      if softened > output_a_target:
        # Same as the brake shaper: keep the MPC on the brake actually published.
        self.a_desired = max(self.a_desired, softened)
      output_a_target = softened

    # VinFast: hold the pedal steady behind a lead at about our speed, lift early when it
    # slows and there is room, keep braking through a short lead dropout (see vf_steady_follow).
    if self.vf_steady is not None:
      t_gap = t_follow if t_follow is not None else t_personality
      steady = self.vf_steady.update(output_a_target, v_ego=v_ego, lead=sm['radarState'].leadOne,
                                     d_des=t_gap * v_ego + STOP_DISTANCE, fcw=self.fcw,
                                     should_stop=self.output_should_stop, standstill=sm['carState'].standstill,
                                     steer_deg=steer_angle_without_offset, red_light=red_light,
                                     model_accel=float(output_a_target_e2e) if self.is_e2e(sm) else 0.0)
      # Keep the MPC on the accel actually published, both ways.
      if steady > output_a_target:
        self.a_desired = max(self.a_desired, steady)
      elif steady < output_a_target:
        self.a_desired = min(self.a_desired, steady)
      output_a_target = steady

    for idx in range(2):
      accel_clip[idx] = np.clip(accel_clip[idx], self.prev_accel_clip[idx] - 0.05, self.prev_accel_clip[idx] + 0.05)
    self.output_a_target = np.clip(output_a_target, accel_clip[0], accel_clip[1])
    if math.isfinite(self.output_a_target):
      self.highway_accel = float(self.output_a_target)
      if self.vf_brake is not None:
        self.vf_brake.commit(self.output_a_target)
    self.prev_accel_clip = accel_clip

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks(service_list=['carState', 'controlsState', 'selfdriveState', 'radarState'])

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime / 1e9) - sm.logMonoTime['modelV2']
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.status
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True
    longitudinalPlan.allowThrottle = bool(self.allow_throttle)

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
