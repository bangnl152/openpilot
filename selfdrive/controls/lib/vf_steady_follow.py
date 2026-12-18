"""VinFast: follow a lead like a driver who holds the pedal steady.

VF9 logs 2026-12-11 20:11-20:31 (Experimental, aggressive), following at 1.5-2.6 s:
- The plan switched between throttle and regen 5-6 times a minute, swinging
  about -0.5 to +0.4 m/s² every 10-20 s. The ego car copied every small change
  in the lead's speed, 2-3 s late, and moved about as much as the lead did.
- The radar reports vRel = 0 whenever |vRel| < 0.5 m/s (liveTracks only holds 0
  or |vRel| >= 0.5 in 0.05 steps). For 64-73 % of the time the planner saw the
  lead at exactly our speed while it was 1-1.8 km/h faster or slower.
- Braking for a stopped car (r5, 20:21), the lead dropped out for 1 s at 45 m:
  the plan released from -1.5 to -1.2 and then had to brake again to -1.8.

This runs after the other VinFast shapers and does four things:
1. Fill the radar dead band: when a radar lead reports vRel = 0, take the slope
   of dRel over the last second, clipped to the dead band.
2. Own follow law in the calm zone (gap error -20 %..+50 %, plan asking for no
   more than -0.8, model not braking past -0.3, straight road, no red light): a = 0.35 vRel + 0.03 (d - d_des),
   - hold the pedal (0) while |vRel| < 0.4 m/s and the gap is within -12 %..+25 %;
   - lift early when the lead is slower, braking no harder than a soft floor that
     is deep enough by kinematics that the gap never falls under the minimum if
     the lead keeps its speed;
   - never more throttle than the plan, and no throttle while the plan brakes.
   Kinematic sim on the logged leads: throttle/regen flips 5-6 -> 0-3 a minute.
4. Keep braking through a short lead dropout: if the lead closing on us vanishes
   while braking, hold the brake flat for 1.5 s, then release at most 0.5 m/s³
   (up to 3 s after the lead was last seen). While closing on a lead faster
   than 1 m/s, a brake releases no faster than 0.25 m/s³.

Behind a lead, shaping changes the request at no more than 0.4 m/s³ up and
0.8 m/s³ down, with the corners rounded (0.35 s) and the hold faded out at the
band edges, so the request has no kinks. Without a lead a brake goes out at once. Anything that looks like danger (FCW, a stop, a braking lead, a gap under the
minimum, a hard request, a hard closing) passes the plan through at once, and
below 18 km/h the stop-and-go modules own the request.
"""
from collections import deque

import numpy as np

ENABLED = True

MIN_V = 5.0                # [m/s] below this the stop modules own the request

# 1. Radar dead band fill
RADAR_DEADBAND = 0.5       # [m/s] radar reports 0 inside this
SLOPE_WINDOW_S = 1.0       # [s] dRel history for the slope
SLOPE_MIN_SPAN_S = 0.6     # [s] needed before the slope is trusted
NEW_LEAD_JUMP_M = 3.0      # [m] dRel jump that means a different car
VREL_FILTER_S = 0.3        # [s]

# 2. Hold steady
HOLD_VREL = 0.4            # [m/s]
HOLD_GAP_LO = -0.12        # gap error (d - d_des) / d_des
HOLD_GAP_HI = 0.10         # 12/12 drive: +25 % let the gap sit too far back

# 3. Lift early / soft floor while closing
LIFT_FLOOR = -0.35         # [m/s²] softest brake while closing with room
FLOOR_MARGIN = 1.3         # times the kinematic brake to keep the minimum gap
FOLLOW_ACCEL_MAX = 0.4     # [m/s²] lead pulling away: climb gently
KV = 0.35                  # [1/s] own follow law: a = KV * vRel + KD * (d - d_des)
KD = 0.03                  # [1/s²]
OWN_GAP_LO = -0.2          # own law only inside this gap error window
OWN_IN_MIN = -0.8          # [m/s²] and only while the plan asks for no more brake than this
OWN_MODEL_BRAKE = -0.3     # [m/s²] and the model (Experimental) is not braking for something
                           # we cannot see here (bump, crossing, curve ahead)
NEAR_GAP_HI = 0.5          # lift / gentle climb only while the gap error is under this;
                           # farther back the plan closes in on its own

# Danger: pass the plan through
MIN_GAP_FRAC = 0.75        # minimum gap is max(this * d_des, MIN_GAP_T * v + MIN_GAP_M)
MIN_GAP_T = 0.9
MIN_GAP_M = 4.0
A_REQ_MAX = 0.6            # [m/s²] kinematic brake needed beyond this is danger
LEAD_BRAKING = -0.7        # [m/s²] lead braking harder than this is danger
HARD_REQUEST = -1.2        # [m/s²] plan asking for this or harder is danger

# 4. Lead dropout
DROPOUT_HOLD_S = 2.0
DROPOUT_BRAKING = -0.3     # [m/s²] only when we were braking at least this much
DROPOUT_CLOSING = -0.5     # [m/s] and the lead was closing at least this fast
DROPOUT_FLAT_S = 1.5       # [s] hold the brake flat this long
DROPOUT_RELEASE = 0.5      # [m/s³] then release no faster than this
DROPOUT_SLOW_S = 3.0       # [s] without a lead, a brake still releases this slowly
CLOSING_SLOW = -1.0        # [m/s] closing faster than this (cut-in is off past it): a brake
CLOSING_RELEASE = 0.25     # [m/s³] releases no faster than this, so braking stays one-way
OVERBRAKE_MARGIN = 1.0     # [m/s²] ... unless the brake held is this much past what the gap needs
OVERBRAKE_PLAN_GAP = 0.5   # [m/s²] ... and the plan already asks this much less
OVERBRAKE_RELEASE = 1.5    # [m/s³] then it goes out at this (18/12 06:53: -3.4 held while the plan was at -2.8...-1.2)
HANDOVER_RELEASE = 1.5     # [m/s³] under MIN_V a brake still held hands over at this, not in one step

# Rates
RATE_UP = 0.4              # [m/s³] while shaping
RATE_UP_ACCEL = 0.5        # [m/s³] behind a lead, outside the calm zone, toward a throttle
SMOOTH_S = 0.35            # [s] round the corners of the rate-limited request (not in danger)
HOLD_EDGE_V = 0.15         # [m/s] the hold fades out over this much |vRel| past HOLD_VREL - edge
HOLD_EDGE_E = 0.05         # gap error over which the hold fades out at each band edge
RATE_UP_PASS = 1.5         # [m/s³] leaving the shaping, e.g. a cut-in release
RATE_DOWN = 0.8            # [m/s³] unless danger

# Open road below 60 km/h (planner side)
OPEN_ROAD_MIN_V = 35.0 / 3.6     # [m/s]
OPEN_ROAD_LEAD_T = 4.0           # [s] a lead farther than this does not count
OPEN_ROAD_STEER_DEG = 10.0       # [deg] steering wheel, about R 300 m on a VF9
OPEN_ROAD_CRUISE_MARGIN = 1.0 / 3.6
OPEN_ROAD_ACCEL_MAX = 0.3        # [m/s²] gentle: +5 km/h in about 6 s; never below the model's own

# Close a gap the model leaves too long (Experimental, below 60 km/h).
# VF9 drive 2026-12-12 (aggressive): following at 45-57 km/h the gap sat at +33..+60 %
# of the desired gap (2.3-3.1 s, 29-49 m) for 40+ s per minute. The MPC asked for
# +0.2..+0.3 m/s² to close it, but min(e2e, mpc) kept the model's ~0, so the car hung back.
GAP_ENTER = 0.15                 # gap error to hand the pedal to the MPC
GAP_EXIT = -0.05                 # back to min(e2e, mpc) once the gap is this short
GAP_MIN_V = 30.0 / 3.6           # [m/s]
GAP_CLOSING_ENTER = -0.5         # [m/s] not while closing faster than this
GAP_CLOSING_EXIT = -1.5          # [m/s]
GAP_MODEL_BRAKE = -0.15          # [m/s²] the model braking for something takes over (as HIGHWAY_MODEL_BRAKE)
GAP_ACCEL_MAX = 0.5              # [m/s²] closing the gap, never below the model's own

# Lowering the set speed with nothing ahead: brake gently, not -1.0 (12/12 drive, 65 -> 50 km/h).
SET_SPEED_BRAKE = -0.6           # [m/s²]
SET_SPEED_MARGIN = 1.0 / 3.6     # [m/s] only while above the driver's set speed by this


def open_road(v_ego: float, v_cruise: float, lead, steer_deg: float, red_light: bool) -> bool:
  """Straight road, no lead in reach, below the set speed: the cruise plan may climb."""
  if not ENABLED or red_light or v_ego < OPEN_ROAD_MIN_V or v_ego > v_cruise - OPEN_ROAD_CRUISE_MARGIN:
    return False
  if abs(steer_deg) > OPEN_ROAD_STEER_DEG:
    return False
  return not lead.status or float(lead.dRel) > OPEN_ROAD_LEAD_T * v_ego


def set_speed_brake_floor(a_target: float, *, v_ego: float, v_set: float, v_cruise: float, cruise_source: bool,
                          lead, fcw: bool, should_stop: bool, red_light: bool) -> float:
  """Cap the cruise brake after the driver lowers the set speed with nothing ahead.

  Only when the cruise plan is the source, the car is above the driver's own set speed,
  and the planner's cruise speed is that set speed (no turn or speed-limit control lowering it).
  """
  if not ENABLED or not cruise_source or fcw or should_stop or red_light:
    return a_target
  if v_ego < v_set + SET_SPEED_MARGIN or v_cruise < v_set - 0.5 / 3.6:
    return a_target
  if lead.status and float(lead.dRel) < OPEN_ROAD_LEAD_T * v_ego:
    return a_target
  return max(float(a_target), SET_SPEED_BRAKE)


def ls_slope(ts, ds) -> float:
  t = np.asarray(ts) - ts[-1]
  d = np.asarray(ds)
  tm = t.mean()
  den = float(np.sum((t - tm) ** 2))
  return float(np.sum((t - tm) * (d - d.mean())) / den) if den > 0 else 0.0


class VfSteadyFollow:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self, a: float = 0.0):
    self.t = 0.0
    self.hist = deque()
    self.prev_d = None
    self.vrel = None
    self.since_lead = 99.0
    self.prev = float(a)
    self.out = float(a)
    self.state = 'off'
    self.gap_close = False

  def update_gap_close(self, *, v_ego: float, lead, d_des: float, steer_deg: float, red_light: bool,
                       should_stop: bool, model_accel: float, vn_follow_m=None) -> bool:
    """True while the MPC, not min(e2e, mpc), should drive the gap to a radar lead."""
    ok = (ENABLED and bool(lead.status) and bool(getattr(lead, 'radar', True)) and v_ego >= GAP_MIN_V
          and not red_light and not should_stop and abs(steer_deg) < OPEN_ROAD_STEER_DEG
          and model_accel >= GAP_MODEL_BRAKE)
    if ok:
      d = float(lead.dRel)
      e = (d - d_des) / max(d_des, 1.0)
      vrel = self.vrel if self.vrel is not None else float(lead.vRel)
      if vn_follow_m is not None and d < vn_follow_m:
        ok = False
      elif self.gap_close:
        ok = e > GAP_EXIT and vrel > GAP_CLOSING_EXIT
      else:
        ok = e > GAP_ENTER and vrel > GAP_CLOSING_ENTER
    self.gap_close = bool(ok)
    return self.gap_close

  def _lead_vrel(self, lead, v_ego: float) -> float:
    d = float(lead.dRel)
    if self.prev_d is not None and abs(d - self.prev_d) > NEW_LEAD_JUMP_M:
      self.hist.clear()
      self.vrel = None
    self.prev_d = d
    self.hist.append((self.t, d))
    while self.hist and self.t - self.hist[0][0] > SLOPE_WINDOW_S:
      self.hist.popleft()

    vr = float(lead.vRel)
    if bool(getattr(lead, 'radar', True)) and abs(vr) < 1e-3 and self.hist[-1][0] - self.hist[0][0] >= SLOPE_MIN_SPAN_S:
      ts, ds = zip(*self.hist)
      vr = float(np.clip(ls_slope(ts, ds), -RADAR_DEADBAND, RADAR_DEADBAND))
    self.vrel = vr if self.vrel is None else self.vrel + (vr - self.vrel) * min(1.0, self.dt / VREL_FILTER_S)
    return self.vrel

  def update(self, a_target: float, *, v_ego: float, lead, d_des: float, fcw: bool,
             should_stop: bool, standstill: bool, steer_deg: float = 0.0, red_light: bool = False,
             model_accel: float = 0.0) -> float:
    """Return the request to publish."""
    self.t += self.dt
    a_target = float(a_target)

    lead_on = bool(lead.status)
    if lead_on:
      vrel = self._lead_vrel(lead, v_ego)
      self.since_lead = 0.0
    else:
      self.hist.clear()
      self.prev_d = None
      self.since_lead += self.dt

    if ENABLED and not (fcw or should_stop or standstill) and v_ego < MIN_V and self.state != 'off' and self.out < a_target:
      # Under MIN_V the stop modules own the request, but a brake still held hands over
      # at a fixed rate: -2.1 to -0.4 in one frame was a jolt (18/12 06:53:04).
      out = min(a_target, self.out + HANDOVER_RELEASE * self.dt)
      self.state = 'handover' if out < a_target else 'off'
      self.prev = self.out = out
      return out
    if not ENABLED or fcw or should_stop or standstill or v_ego < MIN_V:
      self.state = 'off'
      self.prev = self.out = a_target
      return a_target

    target = a_target
    danger = a_target < HARD_REQUEST
    state = 'pass'
    if lead_on:
      d = float(lead.dRel)
      d_des = max(float(d_des), 1.0)
      e = (d - d_des) / d_des
      d_min = max(MIN_GAP_FRAC * d_des, MIN_GAP_T * v_ego + MIN_GAP_M)
      a_req = vrel * vrel / (2.0 * max(d - d_min, 0.5)) if vrel < 0.0 else 0.0
      danger = (danger or d < d_min or a_req > A_REQ_MAX or float(lead.aLeadK) < LEAD_BRAKING)
      own = (not danger and not red_light and abs(steer_deg) < OPEN_ROAD_STEER_DEG and model_accel >= OWN_MODEL_BRAKE
             and OWN_GAP_LO < e < NEAR_GAP_HI and a_target > OWN_IN_MIN)
      if own:
        # Drive the gap like a person: hold the pedal inside the band, lift early when the
        # lead is slower, never more throttle than the plan and never a throttle while it brakes.
        a_own = KV * vrel + KD * (d - d_des)
        state = 'own'
        # Hold the pedal inside the band; fade the hold out at its edges so there is no kink.
        w = max(float(np.clip((abs(vrel) - (HOLD_VREL - HOLD_EDGE_V)) / HOLD_EDGE_V, 0.0, 1.0)),
                float(np.clip((e - HOLD_GAP_HI) / HOLD_EDGE_E + 0.5, 0.0, 1.0)),
                float(np.clip((HOLD_GAP_LO - e) / HOLD_EDGE_E + 0.5, 0.0, 1.0)))
        if w < 1.0:
          a_own *= w
          if w < 0.5:
            state = 'hold'
        if a_own < 0.0:
          floor = -max(-LIFT_FLOOR, FLOOR_MARGIN * a_req)
          if a_own < floor and e > HOLD_GAP_LO:
            state = 'lift'
          a_own = max(a_own, floor) if e > HOLD_GAP_LO else a_own
        a_own = min(a_own, FOLLOW_ACCEL_MAX, max(a_target, 0.0))
        target = float(a_own)
    elif (self.since_lead < DROPOUT_HOLD_S and self.out < DROPOUT_BRAKING
          and self.vrel is not None and self.vrel < DROPOUT_CLOSING):
      rate = 0.0 if self.since_lead < DROPOUT_FLAT_S else DROPOUT_RELEASE
      self.prev = self.out
      target, state = min(a_target, self.out + rate * self.dt), 'dropout'

    if danger or (state == 'pass' and not lead_on):
      # Danger, or open road: any brake goes out at once; only the release is rate limited.
      up = RATE_UP_PASS
      if not lead_on and self.since_lead < DROPOUT_SLOW_S and self.out < 0.0:
        up = DROPOUT_RELEASE
      if lead_on and vrel < CLOSING_SLOW and self.out < DROPOUT_BRAKING:
        up = CLOSING_RELEASE
        # A brake far past what the gap needs (kinematics, with the minimum gap) goes out
        # faster: the plan already let go, and holding it only drops us behind the lead.
        if self.out < -(FLOOR_MARGIN * a_req + OVERBRAKE_MARGIN) and a_target > self.out + OVERBRAKE_PLAN_GAP:
          up = OVERBRAKE_RELEASE
      out = min(a_target, self.out + up * self.dt)
      state = 'danger' if danger else 'pass'
      self.prev = self.out = out
    else:
      up = RATE_UP if state != 'pass' else RATE_UP_PASS
      if state == 'pass' and target > 0.0:
        up = RATE_UP_ACCEL
      if state == 'dropout':
        up = 0.0 if self.since_lead < DROPOUT_FLAT_S else DROPOUT_RELEASE
      self.prev = float(np.clip(target, self.prev - RATE_DOWN * self.dt, self.prev + up * self.dt))
      # Round the corners of the rate limit inside the calm zone.
      self.out += (self.prev - self.out) * min(1.0, self.dt / SMOOTH_S)
      if state == 'dropout' or (state == 'pass' and self.prev < self.out):
        self.out = self.prev   # outside the calm zone a brake only waits for the rate limit
      out = self.out
    self.state = state
    return out
