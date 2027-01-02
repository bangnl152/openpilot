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

The last metres can take a while: 3.53 s at 16:52:41 19/12 and 2.96 s at 16:33:31 29/12
(VN time). With a 2.5 s limit the stock ramp came back just before the car stood: -0.76 and
-0.49 at the stop, 0.60 / 0.44 m/s² of dip and rock on the IMU. So MAX_ROLL_S is 4.5 s, and
the lightest brake eases with speed, from ROLL_LIGHT above LIGHT_V[1] to END_LIGHT under
LIGHT_V[0], as the owner does (13:48:00 02/01: -0.12 over the last 0.5 s, 0.21 m/s² of rock).
"""

ROLL_V = 0.02         # [m/s] under this, or standstill, the car has stopped
ROLL_LIGHT = -0.2     # [m/s²] lightest brake asked while rolling above LIGHT_V[1]
URGENT = -0.8         # [m/s²] a plan harder than this is followed as is
JERK = 1.0            # [m/s³] how fast the rolling brake may change
MAX_ROLL_S = 4.5      # [s] a stop still rolling after this falls back to stock
END_LIGHT = -0.12     # [m/s²] lightest brake at the very end, so it still stops
LIGHT_V = (0.1, 0.4)  # [m/s] END_LIGHT under LIGHT_V[0], ROLL_LIGHT above LIGHT_V[1]


def light_brake(v_ego: float) -> float:
  lo, hi = LIGHT_V
  if v_ego >= hi:
    return ROLL_LIGHT
  if v_ego <= lo:
    return END_LIGHT
  return END_LIGHT + (ROLL_LIGHT - END_LIGHT) * (v_ego - lo) / (hi - lo)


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
      target = min(a_target, light_brake(v_ego), 0.0)
      step = JERK * self.dt
      return float(min(max(target, last_output - step), last_output + step, 0.0))

    # stopped, urgent, or too long: stock, walk down to stopAccel to hold
    output = min(last_output, 0.0)
    if output > stop_accel:
      output = max(output - stopping_decel_rate * self.dt, stop_accel)
    if a_target < URGENT:
      output = min(output, a_target)
    return float(output)
