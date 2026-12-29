"""VinFast: a limo start. Pull away from a stop the way the owner drives with Creep mode on.

The owner's own launches (IMU, VF9 18-19/12): the brake comes off 1-1.5 s before the wheels
turn, the car creeps at +0.25..0.65 m/s² for 1-2 s, and only then the throttle takes it to
+0.8..1.2. Nothing brakes again right after it rolls.

openpilot's launches in the same logs (07:34:56 18/12, 13:36:31 19/12, 16:52:44 19/12, VN time):
the packaged car controller steps the -1.47 standstill hold straight to +0.33..0.35 (the first
kick, about the same as the owner's, is the car's own), then the plan steps to +0.60 or brakes
-0.4..-1.1 a second later behind a lead that is only crawling (jerk -5.9 at 13:36:31): go, stop,
go. longcontrol's starting state also asks startAccel 1.0 for a frame or a few.

Four pieces, all behind one switch:

1. Release (longcontrol, still at standstill): once the plan no longer wants to stop, the
   hold walks up to RELEASE_A at RELEASE_RATE instead of sitting at stopAccel, like lifting
   off the brake pedal. A stop asked again goes back to the hold at REHOLD_RATE. Only on a
   road flatter than FLAT_GRADE: on a hill the stock hold stays until the car itself goes.
2. startAccel: START_ACCEL instead of 1.0 (flat roads; a hill keeps the stock value).
3. Creep, then throttle (planner, after the car leaves standstill): the accel is capped at
   CREEP_A for up to CREEP_S, until CREEP_END_V, or until the lead is CREEP_EXCESS past the
   wanted gap (the car behind is not kept waiting), then the cap climbs at RISE_JERK to
   cap_accel(v) (CAP_FAR when the gap is already FAR_EXCESS past the wanted one). A positive accel never rises faster than RISE_JERK. Uphill
   past FLAT_GRADE there is no creep cap; the climb starts at START_ACCEL.
3b. Still standing when the plan goes (flat road): aTarget is kept to STAND_A. The packaged
   controller sends max(~0.33, aTarget) as it lets the brake go and holds it ~1.3 s: 0.60 in
   the logs, 0.83 m/s² on the IMU in one step (16:34:19 29/12; the owner creeps at 0.15..0.22).
4. No go-stop-go: with TTC to spare (PUMP_TTC; no lead counts) a brake comes on no faster
   than PUMP_JERK, from where the throttle was; behind a lead still moving away with room
   past the standstill gap it is held to PUMP_FLOOR at most. In the logs the brake after the
   roll came in one step (jerk 4-6) behind a lead that had crawled a metre and stopped.

It only ever asks less throttle than the plan, or a lighter brake while a lead pulls away.
FCW, a plan harder than URGENT, a lead inside the standstill gap, or the plan stopping:
the plan goes out as is. The window ends at END_V, after END_S, or at a standstill.

Measured on 46 000 frames of VF9 log while moving (grades -5..+4 %): aEgo = 1.05 x command,
the grade term -0.06: the car's longitudinal control takes out the slope itself. No launch on
a grade past 1.8 % is in the logs, so standstill on a hill is left to the stock hold.

Off unless /data/qmpilot/VfLimoStart is 1 (the switch "VinFast - Limo start").
"""
import math
import os
from pathlib import Path

KPH = 1 / 3.6
G = 9.81

# 1. release at standstill (longcontrol, 100 Hz)
RELEASE_A = -0.15        # [m/s²] the hold eases to this once the plan goes
RELEASE_RATE = 2.2       # [m/s³] -1.47 to -0.15 in 0.6 s
REHOLD_RATE = 3.0        # [m/s³] the plan stops again: back to the hold
FLAT_GRADE = 0.02        # [-] steeper than 2 % up or down: no release, stock startAccel
# 2.
START_ACCEL = 0.30       # [m/s²] the packaged controller's own first step is +0.33..0.35
# 3. creep, then throttle (planner, 20 Hz)
CREEP_A = 0.15           # [m/s²] a VF9 at a crawl answers +0.10..0.15 with ~+0.14..0.35
STAND_A = CREEP_A        # [m/s²] the most the plan asks while the car still stands and goes
CREEP_S = 1.5            # [s]
CREEP_END_V = 4.0 * KPH  # [m/s]
RISE_JERK = 0.8          # [m/s³]
CAP_BP = (0.0, 10.0 * KPH, 18.0 * KPH)
CAP_V = (0.8, 0.8, 1.0)  # [m/s²] the owner: +0.6..1.2
CAP_FAR = 1.2            # [m/s²]
FAR_EXCESS = 4.0         # [m] gap past the wanted one that counts as falling behind
CREEP_EXCESS = 2.0       # [m] the lead already this far past the wanted gap: no more creeping
# 4. no go-stop-go
PUMP_FLOOR = -0.3        # [m/s²]
PUMP_JERK = 1.5          # [m/s³]
LEAD_MOVING = 0.3        # [m/s] lead speed that counts as still pulling away
PUMP_GAP = 1.0           # [m] room past the standstill gap
PUMP_TTC = 4.0           # [s]
# safety / window
URGENT = -1.0            # [m/s²]
END_V = 18.0 * KPH       # [m/s]
END_S = 6.0              # [s]

PARAM = "VfLimoStart"
STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))
PARAM_PATH = None        # None: STORE_DIRS


def _paths(path=None) -> list[Path]:
  if path is not None:
    return [Path(path)]
  return [d / PARAM for d in STORE_DIRS]


def limo_start_enabled(path=PARAM_PATH) -> bool:
  """Default OFF. The first readable 0/1 wins."""
  for p in _paths(path):
    try:
      text = p.read_text(encoding="utf-8").strip().lower()
    except OSError:
      continue
    if text in ("1", "true"):
      return True
    if text in ("0", "false"):
      return False
  return False


def set_limo_start(on: bool, path=PARAM_PATH) -> None:
  text = "1" if on else "0"
  for dest in _paths(path):
    try:
      dest.parent.mkdir(parents=True, exist_ok=True)
      tmp = dest.with_name(dest.name + ".tmp")
      tmp.write_text(text, encoding="utf-8")
      os.replace(tmp, dest)
    except OSError:
      pass


def grade_of(pitch) -> float | None:
  """Road grade (+ uphill) from the calibrated pitch, None when not known."""
  if pitch is None:
    return None
  try:
    p = float(pitch)
  except (TypeError, ValueError):
    return None
  return math.tan(p) if math.isfinite(p) else None


def is_flat(grade: float | None) -> bool:
  return grade is not None and abs(grade) <= FLAT_GRADE


def cap_accel(v_ego: float) -> float:
  bp, vals = CAP_BP, CAP_V
  if v_ego <= bp[0]:
    return vals[0]
  for i in range(1, len(bp)):
    if v_ego <= bp[i]:
      f = (v_ego - bp[i - 1]) / (bp[i] - bp[i - 1])
      return vals[i - 1] + f * (vals[i] - vals[i - 1])
  return vals[-1]


class _Switch:
  def __init__(self, dt: float, path=PARAM_PATH):
    self.path = path
    self.every = max(1, round(1.0 / dt))
    self.n = 0
    self.on = limo_start_enabled(path)

  def poll(self) -> bool:
    self.n += 1
    if self.n >= self.every:
      self.n = 0
      self.on = limo_start_enabled(self.path)
    return self.on


class VfLimoRelease:
  """longcontrol side: the brake release at standstill and startAccel."""

  def __init__(self, dt: float, path=PARAM_PATH):
    self.dt = dt
    self.switch = _Switch(dt, path)
    self.released = False

  def reset(self):
    self.released = False

  def poll(self) -> bool:
    on = self.switch.poll()
    if not on:
      self.released = False
    return on

  def start_accel(self, stock: float, grade: float | None) -> float:
    return START_ACCEL if (self.switch.on and is_flat(grade)) else stock

  def hold(self, last_output: float, *, should_stop: bool, standstill: bool, grade: float | None,
           stop_accel: float) -> float | None:
    """Output while longcontrol is stopping, or None to leave it to the stock hold / limo stop.

    Released and the car creeps off on its own while the car's ACC still reports standstill:
    stay on the light release, or the stock stopping ramp brakes the creep back (go-stop-go).
    """
    if not self.switch.on:
      self.released = False
      return None
    if should_stop:
      if self.released and standstill:
        out = max(min(last_output, 0.0) - REHOLD_RATE * self.dt, stop_accel)
        if out <= stop_accel:
          self.released = False
        return float(out)
      self.released = False   # rolling: the limo stop takes it
      return None
    if is_flat(grade) and (standstill or self.released):
      self.released = True
      return float(min(last_output + RELEASE_RATE * self.dt, max(last_output, RELEASE_A), 0.0))
    self.released = False
    return None


class VfLimoStart:
  """Planner side: creep, then a jerk-limited climb, and no go-stop-go behind a lead pulling away."""

  def __init__(self, dt: float, path=PARAM_PATH):
    self.dt = dt
    self.switch = _Switch(dt, path)
    self.reset()

  def reset(self):
    self.stood = False
    self.active = False
    self.t = 0.0
    self.cap = CREEP_A
    self.prev = 0.0

  def update(self, a_target: float, *, v_ego: float, standstill: bool, lead, should_stop: bool, fcw: bool,
             stop_gap: float, d_des: float, grade: float | None) -> float:
    if not self.switch.poll():
      self.reset()
      return float(a_target)
    if standstill:
      self.stood = True
      self.active = False
      self.t = 0.0
      self.prev = 0.0
      # Still standing and the plan goes: the packaged controller sends max(~0.33, aTarget) as
      # it lets the brake go (0.60 at 16:34:19 29/12: 0.83 m/s² on the IMU in one step). Keep the
      # plan to the creep, so it sends its own floor. Flat road only; a hill keeps the plan.
      if self.switch.on and not should_stop and not fcw and is_flat(grade) and a_target > STAND_A:
        return STAND_A
      return float(a_target)
    if self.stood:
      self.stood = False
      self.active = True
      self.t = 0.0
      uphill = grade is not None and grade > FLAT_GRADE
      self.cap = START_ACCEL if uphill else CREEP_A
      self.prev = self.cap   # the car already rolls on the packaged controller's +0.33: start from the creep
    if not self.active:
      return float(a_target)
    self.t += self.dt
    if v_ego > END_V or self.t > END_S:
      self.active = False
      return float(a_target)

    has_lead = bool(lead.status)
    d = float(lead.dRel) if has_lead else math.inf
    if fcw or should_stop or a_target < URGENT or (has_lead and d < stop_gap):
      self.prev = float(a_target)
      return float(a_target)

    uphill = grade is not None and grade > FLAT_GRADE
    far = has_lead and d > d_des + FAR_EXCESS and float(lead.vLeadK) > v_ego
    behind = has_lead and d > d_des + CREEP_EXCESS
    creeping = not uphill and not behind and self.t < CREEP_S and v_ego < CREEP_END_V
    goal = CREEP_A if creeping else (CAP_FAR if far else cap_accel(v_ego))
    self.cap = goal if goal < self.cap else min(goal, self.cap + RISE_JERK * self.dt)

    out = float(a_target)
    if out > 0.0:
      out = min(out, self.cap, max(self.prev, 0.0) + RISE_JERK * self.dt)
    else:
      v_lead = float(lead.vLeadK) if has_lead else 0.0
      closing = v_ego - v_lead
      ttc = d / closing if closing > 0.01 else math.inf
      if ttc > PUMP_TTC:
        # time to spare: the brake comes on gradually, off the throttle first
        out = max(out, min(self.prev, 0.0) - PUMP_JERK * self.dt)
        if has_lead and v_lead > LEAD_MOVING and d > stop_gap + PUMP_GAP:
          out = max(out, PUMP_FLOOR)   # a lead still pulling away: coast, do not brake again
    self.prev = out
    return out
