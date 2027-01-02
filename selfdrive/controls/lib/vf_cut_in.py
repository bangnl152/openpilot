"""VinFast: don't brake hard behind a car that cut in and is not closing.

When a car cuts in a few meters ahead at about our speed, the MPC sees a gap far
under `T_FOLLOW * v + STOP_DISTANCE` and brakes hard to open it, even as the car
pulls away. The model, which drives with the camera, asks for much less.

VF9 log 2026-12-11 06:59:41: radar picked up the cut-in car at 4.9 m at 39 km/h,
both cars at the same speed, the car ahead braking about -1.2 m/s². The MPC asked
for -2.3 m/s² for 1.5 s while the car ahead went on at 35-37 km/h, and ego fell to
23.7 km/h. The large model asked for at most -0.64 and was already accelerating
again 1.5 s after the cut-in.

While a cut-in is fresh and the car ahead is not closing, brake only as hard as
it takes for the gap 3 s from now to be no smaller than it is now, with the car
ahead keeping its current brake. A lead pulling away needs no brake at all. The
lead's speed and brake are filtered and the limit relaxes at a bounded rate, so
the request has no steps. The limit is dropped at once as soon as the car closes,
brakes hard, gets too near, or FCW or a stop takes over.
"""
import numpy as np

# A lead this much nearer than the previous frame's lead is a new car in front.
CUT_IN_JUMP_M = 6.0
# How long a cut-in stays fresh after the last jump.
CUT_IN_WINDOW_S = 6.0

# Hardest brake the limit ever allows, by closing speed (vLead - vEgo, m/s).
FLOOR_VREL_BP = [-1.0, 0.0, 1.0, 2.0]
FLOOR_ACCEL_V = [-1.5, -1.0, -0.4, 0.0]
# The gap this far ahead must be no smaller than now.
GAP_HORIZON_S = 3.0
# Filter on the lead's relative speed and brake, so radar noise is not a jerk.
LEAD_FILTER_S = 0.3
# The limit relaxes no faster than this (m/s³); it tightens at once.
SOFTEN_RATE = 1.5

# Drop the limit when the car ahead is any of these.
MIN_GAP_M = 3.0          # nearer than this
MIN_GAP_S = 0.3          # or nearer than this headway
MAX_CLOSING = -1.0       # closing faster than this (m/s)
LEAD_BRAKING = -2.0      # braking harder than this (m/s²)

RAMP_IN = 3.0            # weight per second, fade the limit in
RAMP_OUT = 20.0          # weight per second, safety drop (one frame at 20 Hz)
RAMP_EXPIRE = 1.0        # weight per second, when the window just runs out


def cut_in_floor(v_rel: float, a_lead: float) -> float:
  """Hardest brake needed so the gap in GAP_HORIZON_S is no smaller than now."""
  keep_gap = a_lead + 2.0 * max(v_rel, 0.0) / GAP_HORIZON_S
  return float(min(np.interp(v_rel, FLOOR_VREL_BP, FLOOR_ACCEL_V), keep_gap))


class VfCutIn:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self):
    self.prev_d = None
    self.fresh = 0.0     # seconds of cut-in window left
    self.weight = 0.0
    self.floor = 0.0
    self.v_rel = None
    self.a_lead = None

  def _filter(self, prev, x):
    return x if prev is None else prev + (x - prev) * min(1.0, self.dt / LEAD_FILTER_S)

  def update(self, a_target: float, *, v_ego: float, lead, fcw: bool, should_stop: bool) -> float:
    """Return a_target, raised toward the cut-in limit while it applies."""
    status = bool(lead.status)
    d = float(lead.dRel) if status else None

    if d is not None and self.prev_d is not None and d < self.prev_d - CUT_IN_JUMP_M:
      self.fresh = CUT_IN_WINDOW_S
    else:
      self.fresh = max(0.0, self.fresh - self.dt)
    self.prev_d = d

    if not status:
      self.v_rel = self.a_lead = None
      self.weight = max(0.0, self.weight - RAMP_OUT * self.dt)
      return float(a_target)

    v_rel = float(lead.vLead) - v_ego
    a_lead = float(lead.aLeadK)
    self.v_rel = self._filter(self.v_rel, v_rel)
    self.a_lead = self._filter(self.a_lead, a_lead)

    unsafe = (fcw or should_stop or v_rel < MAX_CLOSING or a_lead < LEAD_BRAKING
              or d < max(MIN_GAP_M, MIN_GAP_S * v_ego))
    if unsafe:
      self.weight = max(0.0, self.weight - RAMP_OUT * self.dt)
    elif self.fresh > 0.0:
      floor = cut_in_floor(self.v_rel, self.a_lead)
      if self.weight > 0.0:
        floor = min(floor, self.floor + SOFTEN_RATE * self.dt)
      self.floor = floor
      self.weight = min(1.0, self.weight + RAMP_IN * self.dt)
    else:
      self.weight = max(0.0, self.weight - RAMP_EXPIRE * self.dt)

    if self.weight <= 0.0 or a_target >= self.floor:
      return float(a_target)
    return float(self.weight * self.floor + (1.0 - self.weight) * a_target)
