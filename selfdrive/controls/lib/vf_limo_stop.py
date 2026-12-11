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
"""

ROLL_V = 0.02         # [m/s] under this, or standstill, the car has stopped
ROLL_LIGHT = -0.2     # [m/s²] lightest brake asked while rolling, so it still stops
URGENT = -0.8         # [m/s²] a plan harder than this is followed as is
JERK = 1.0            # [m/s³] how fast the rolling brake may change
MAX_ROLL_S = 2.5      # [s] a stop still rolling after this falls back to stock


class VfLimoStop:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self):
    self.rolled = 0.0
    self.held = False

  def update(self, last_output: float, a_target: float, *, v_ego: float, standstill: bool,
             stop_accel: float, stopping_decel_rate: float) -> float:
    """Output for one frame of longcontrol's stopping state."""
    rolling = not standstill and v_ego > ROLL_V
    if not rolling:
      self.held = True
    else:
      self.rolled += self.dt

    if rolling and not self.held and self.rolled <= MAX_ROLL_S and a_target >= URGENT:
      target = min(a_target, ROLL_LIGHT, 0.0)
      step = JERK * self.dt
      return float(min(max(target, last_output - step), last_output + step, 0.0))

    # stopped, urgent, or too long: stock, walk down to stopAccel to hold
    output = min(last_output, 0.0)
    if output > stop_accel:
      output = max(output - stopping_decel_rate * self.dt, stop_accel)
    if a_target < URGENT:
      output = min(output, a_target)
    return float(output)
