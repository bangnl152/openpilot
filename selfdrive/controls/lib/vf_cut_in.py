"""VinFast: don't brake hard behind a car that cut in and is not closing.

When a car cuts in a few meters ahead at about our speed, the MPC sees a gap far
under `T_FOLLOW * v + STOP_DISTANCE` and brakes hard to open it, even as the car
pulls away. The model, which drives with the camera, asks for much less.

VF9 log 2026-12-11 06:59:41: radar picked up the cut-in car at 4.9 m at 39 km/h,
both cars at the same speed, the car ahead braking about -1.2 m/s². The MPC asked
for -2.3 m/s² for 1.5 s while the car ahead went on at 35-37 km/h, and ego fell to
23.7 km/h. The large model asked
for at most -0.64 and was already accelerating again 1.5 s after the cut-in.

While a cut-in is fresh and the car ahead is not closing, brake no harder than a
floor that depends on the closing speed, and never softer than the car ahead
brakes plus a margin. The gap then opens as the car pulls away.
The floor fades in over a short ramp and is dropped at once as soon as the car
closes, brakes, gets too near, or FCW or a stop takes over.
"""
import numpy as np

# A lead this much nearer than the previous frame's lead is a new car in front.
CUT_IN_JUMP_M = 6.0
# How long a cut-in stays fresh after the last jump.
CUT_IN_WINDOW_S = 6.0

# Closing speed (vLead - vEgo, m/s) -> softest allowed brake (m/s²).
FLOOR_VREL_BP = [-1.0, 0.0, 1.0]
FLOOR_ACCEL_V = [-1.5, -1.0, -0.6]

# Drop the floor when the car ahead is any of these.
MIN_GAP_M = 3.0          # nearer than this
MIN_GAP_S = 0.3          # or nearer than this headway
MAX_CLOSING = -1.0       # closing faster than this (m/s)
LEAD_BRAKING = -2.0      # braking harder than this (m/s²)
# Brake at least this much harder than the car ahead, so the gap never shrinks.
LEAD_MARGIN = 0.3

RAMP_IN = 3.0            # weight per second, fade the floor in
RAMP_OUT = 20.0          # weight per second, drop it (one frame at 20 Hz)


def cut_in_floor(v_rel: float, a_lead: float = 0.0) -> float:
  return float(min(np.interp(v_rel, FLOOR_VREL_BP, FLOOR_ACCEL_V), a_lead - LEAD_MARGIN))


class VfCutIn:
  def __init__(self, dt: float):
    self.dt = dt
    self.prev_d = None
    self.fresh = 0.0     # seconds of cut-in window left
    self.weight = 0.0
    self.floor = 0.0

  def reset(self):
    self.prev_d = None
    self.fresh = 0.0
    self.weight = 0.0

  def update(self, a_target: float, *, v_ego: float, lead, fcw: bool, should_stop: bool) -> float:
    """Return a_target, raised toward the cut-in floor while it applies."""
    status = bool(lead.status)
    d = float(lead.dRel) if status else None

    if d is not None and self.prev_d is not None and d < self.prev_d - CUT_IN_JUMP_M:
      self.fresh = CUT_IN_WINDOW_S
    else:
      self.fresh = max(0.0, self.fresh - self.dt)
    self.prev_d = d

    active = False
    if status and self.fresh > 0.0 and not fcw and not should_stop:
      v_rel = float(lead.vLead) - v_ego
      too_near = d < max(MIN_GAP_M, MIN_GAP_S * v_ego)
      if v_rel >= MAX_CLOSING and float(lead.aLeadK) >= LEAD_BRAKING and not too_near:
        active = True
        self.floor = cut_in_floor(v_rel, float(lead.aLeadK))

    if active:
      self.weight = min(1.0, self.weight + RAMP_IN * self.dt)
    else:
      self.weight = max(0.0, self.weight - RAMP_OUT * self.dt)

    if self.weight <= 0.0 or a_target >= self.floor:
      return float(a_target)
    return float(self.weight * self.floor + (1.0 - self.weight) * a_target)
