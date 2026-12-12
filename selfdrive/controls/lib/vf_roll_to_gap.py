"""VinFast: stop once, at the standstill gap, behind a car that has stopped.

In experimental mode under 60 km/h the planner takes min(model, MPC), and the
model tends to stop 7-8 m behind a stopped car in a queue. The car then stands,
and after about 2 s the VinFast car controller creeps the rest of the way on its
own: +0.3 then +0.5 m/s² requested, a lurch of +0.65 to +0.86 m/s² on the IMU,
and a second stop on its own -0.5 that does not go through the limo stop.

VF9 2026-12-11 20:16-20:25, four red-light stops: three first stops at 7.6-8.4 m
and a creep after each. Each time the radar lead had stopped and the model's lead
was the same car within 0.8 m at prob 1.0.

While the radar lead has stopped, the model's own lead is that same car, the car
crawls, and the gap is still more than GAP_EXCESS past the standstill gap, the
model's stop is held off and the car rolls on at a crawl that shrinks with the
gap left, so it can always stop gently. Throttle stays at +0.1 or under and
climbs at ROLL_RISE at most, so the roll-on starts without a nudge. Under GAP_EXCESS_END past the gap the
normal stop takes over and the limo stop finishes it: one stop, at the gap.

It only takes over while longcontrol is in pid. If the stopping state had begun,
clearing the stop would send a VinFast into its starting state (+1.0 m/s²), so
then the stop stands and the car's own creep closes the gap as before. A hard
MPC brake or FCW drops it at once.
"""
import math

ROLL_V_MAX = 8.0 / 3.6         # [m/s] only from a crawl
CRAWL_V = 2.2 / 3.6            # [m/s] crawl speed while rolling on
CRAWL_DECEL = 0.3              # [m/s²] the crawl always stops within the gap left at this
CRAWL_GAIN = 1.0               # [1/s] speed error to accel
ROLL_ACCEL_MAX = 0.1           # [m/s²] the most throttle while rolling on: a VF9 at a crawl tracks
                               # +0.05..0.15 (+0.14 seen) but answers +0.15..0.30 with +0.35, up to +0.73
ROLL_RISE = 0.3                # [m/s³] the rolling request climbs no faster than this
ROLL_DECEL_MAX = -0.5          # [m/s²] the most brake it asks itself
BRAKE_EASE = 1.0               # [m/s³] taking over from a harder brake, ease off at this, not in one step
                               # (VF9 2026-12-12 13:12:17: -0.86 to -0.52 in one frame, IMU jerk 1.1)
LEAD_STOPPED_V = 0.5           # [m/s] radar lead speed that counts as stopped
MODEL_PROB = 0.5               # the model must see a lead
MODEL_MATCH_M = 2.0            # [m] and that lead within this of the radar lead
GAP_EXCESS = 1.5               # [m] start only when the gap is this much past the standstill gap
GAP_EXCESS_END = 0.6           # [m] hand back to the normal stop under this (lag and the limo stop use the rest)
MPC_HARD = -0.8                # [m/s²] an MPC brake harder than this ends it


class VfRollToGap:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self):
    self.active = False
    self.excess = 0.0

  def update(self, *, v_ego: float, standstill: bool, long_pid: bool, lead, model_lead_prob: float,
             model_lead_x: float, model_lead_v: float, stop_gap: float, mpc_accel: float, fcw: bool) -> bool:
    """True while the model's early stop should give way to a crawl to the standstill gap."""
    ok = (long_pid and not standstill and not fcw and mpc_accel > MPC_HARD and v_ego < ROLL_V_MAX
          and bool(lead.status) and bool(lead.radar)
          and float(lead.vLead) < LEAD_STOPPED_V and model_lead_v < LEAD_STOPPED_V
          and model_lead_prob > MODEL_PROB and abs(model_lead_x - float(lead.dRel)) < MODEL_MATCH_M)
    self.excess = float(lead.dRel) - stop_gap if lead.status else 0.0
    if not ok or self.excess < GAP_EXCESS_END:
      self.active = False
    elif self.excess > GAP_EXCESS:
      self.active = True
    return self.active

  def crawl_speed(self) -> float:
    room = max(self.excess - GAP_EXCESS_END, 0.0)
    return min(CRAWL_V, math.sqrt(2.0 * CRAWL_DECEL * room))

  def accel(self, v_ego: float, a_prev: float) -> float:
    """Request while rolling on; a_prev is the planner's last published accel."""
    a = CRAWL_GAIN * (self.crawl_speed() - v_ego)
    a = min(max(a, ROLL_DECEL_MAX), ROLL_ACCEL_MAX)
    rate = ROLL_RISE if a_prev >= ROLL_DECEL_MAX else BRAKE_EASE
    return float(min(a, a_prev + rate * self.dt))
