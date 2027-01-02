"""VinFast: a limo stop. Ease the brake off as the car rolls to a stop, then hold.

Stock longcontrol, once the plan's speed drops under vEgoStopping (0.5 m/s), takes
the last output and walks it down at stoppingDecelRate (0.56 m/s³) to stopAccel
(-1.4) while the car is still rolling. The brake grows just as the car stops: it
dips and rocks back.

VF9 log 2026-12-11, a stop behind a stopped car from 80 km/h: stopping began at
1.7 km/h with -0.54 asked. The plan eased to -0.05 by the stop, but the command
went to -1.26 at standstill. The IMU went from -0.68 m/s² to +0.38 in 0.2 s at
the stop and rocked ±0.2 for about a second.

While the car still rolls, ask for the plan's brake clipped to a light band,
moving at a bounded jerk, so it arrives at the stop on a light brake. Once
standstill, ramp to stopAccel as stock does, to hold. An urgent plan (harder than
URGENT) or a roll that does not end in time goes straight back to stock.

Soft end (switch "VinFast - Soft stop end", /data/qmpilot/VfLimoStopSoft, on unless 0):
- The last metres took longer than MAX_ROLL_S in both logged limo stops (3.53 s at 16:52:41
  19/12, 2.96 s at 16:33:31 29/12, VN time), so the stock ramp came back just before the car
  stood: -0.76 and -0.49 at the stop, the car dipped and rocked back (0.60 / 0.44 m/s² on the
  IMU). The soft end allows SOFT_MAX_ROLL_S.
- The lightest brake also eases with speed, to SOFT_LIGHT under SOFT_V[0], as the owner does
  (13:48:00 02/01: -0.12 over the last 0.5 s, 0.21 m/s² of rock, jerk 0.6).
A roll still not over after SOFT_MAX_ROLL_S goes back to stock as before.
"""
import os
from pathlib import Path

ROLL_V = 0.02         # [m/s] under this, or standstill, the car has stopped
ROLL_LIGHT = -0.2     # [m/s²] lightest brake asked while rolling, so it still stops
URGENT = -0.8         # [m/s²] a plan harder than this is followed as is
JERK = 1.0            # [m/s³] how fast the rolling brake may change
MAX_ROLL_S = 2.5      # [s] a stop still rolling after this falls back to stock
SOFT_MAX_ROLL_S = 4.5  # [s] the same with the soft end
SOFT_LIGHT = -0.12     # [m/s²] lightest brake at the very end with the soft end
SOFT_V = (0.1, 0.4)    # [m/s] ROLL_LIGHT above SOFT_V[1], SOFT_LIGHT under SOFT_V[0]

PARAM = "VfLimoStopSoft"
STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))
CHECK_S = 1.0


def soft_end_enabled() -> bool:
  """Default ON. The first readable 0/1 wins."""
  for d in STORE_DIRS:
    try:
      text = (d / PARAM).read_text(encoding="utf-8").strip().lower()
    except OSError:
      continue
    if text in ("0", "false"):
      return False
    if text in ("1", "true"):
      return True
  return True


def set_soft_end(on: bool) -> None:
  for d in STORE_DIRS:
    try:
      d.mkdir(parents=True, exist_ok=True)
      tmp = d / (PARAM + ".tmp")
      tmp.write_text("1" if on else "0", encoding="utf-8")
      os.replace(tmp, d / PARAM)
    except OSError:
      pass


def light_brake(v_ego: float) -> float:
  lo, hi = SOFT_V
  if v_ego >= hi:
    return ROLL_LIGHT
  if v_ego <= lo:
    return SOFT_LIGHT
  return SOFT_LIGHT + (ROLL_LIGHT - SOFT_LIGHT) * (v_ego - lo) / (hi - lo)


class VfLimoStop:
  def __init__(self, dt: float):
    self.dt = dt
    self.soft = soft_end_enabled()
    self._check = 0
    self._every = max(1, round(CHECK_S / dt))
    self.reset()

  def reset(self):
    self.rolled = 0.0
    self.held = False

  def update(self, last_output: float, a_target: float, *, v_ego: float, standstill: bool,
             stop_accel: float, stopping_decel_rate: float) -> float:
    """Output for one frame of longcontrol's stopping state."""
    self._check += 1
    if self._check >= self._every:
      self._check = 0
      self.soft = soft_end_enabled()
    rolling = not standstill and v_ego > ROLL_V
    if not rolling:
      self.held = True
    else:
      self.rolled += self.dt

    max_roll = SOFT_MAX_ROLL_S if self.soft else MAX_ROLL_S
    light = light_brake(v_ego) if self.soft else ROLL_LIGHT
    if rolling and not self.held and self.rolled <= max_roll and a_target >= URGENT:
      target = min(a_target, light, 0.0)
      step = JERK * self.dt
      return float(min(max(target, last_output - step), last_output + step, 0.0))

    # stopped, urgent, or too long: stock, walk down to stopAccel to hold
    output = min(last_output, 0.0)
    if output > stop_accel:
      output = max(output - stopping_decel_rate * self.dt, stop_accel)
    if a_target < URGENT:
      output = min(output, a_target)
    return float(output)
