"""VinFast: keep the body off the inside lane line in curves.

The big driving models cut curves: on 2026-12-17 (route 000000b7) the model's
path sat 0.8-1.6 m inside the lane centre in a left and a right bend, the car
followed it to within a few degrees and its body crossed the inside line; the
driver took over. LaneCentering does not catch this: with E2E authority 1.0 it
lets the model win once the model is more than 0.75 m off the centre.

CurveGuard looks about 1.2 s ahead along the model's path, and at where the
car is now. When the body (half width + margin) would come within the margin
of the inside line, it eases the curvature off just enough to move the path
outward: never past the lane centre, never inward, and never straightening
the car by more than a share of the bend.

Smoothness comes first, since it rides on every curve:
- the target is low-passed, so the model's 20 Hz frame-to-frame noise and a
  lane line flickering around its probability gate do not reach the wheel;
- the correction moves at a fixed lateral jerk (m/s^3), not a fixed curvature
  rate, so it is as gentle at 80 km/h as at 30;
- the correction is capped in lateral acceleration and as a share of the
  model's own curvature;
- when the lines flicker out of confidence mid-correction, the target is held
  for HOLD_S instead of dropping; a blinker or a lane change lets go at the
  same jerk limit rather than at once. Only a driver override (lateral
  inactive) drops the correction at once: the driver has the wheel then.

It only acts in real curves with a confident inside line, and never during a
lane change, with a blinker on or with lateral inactive (a driver override
drops latActive).

Model frame: y is positive to the right, and a positive curvature turns right
(the same convention lane_centering.py uses), so moving the path by dy at
lookahead L takes 2 * dy / L**2 of curvature.

/data/params/d/VfCurveGuard = 0 turns it off; missing stays on.
"""
from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_CTRL

HALF_WIDTH = 1.0          # VF8/VF9 ~2.0 m wide
MARGIN = 0.4              # keep the body this far off the line, ahead (0.25 left it 0.05-0.08 m off in the 17/12 replay)
MARGIN_NOW = 0.2          # ... and where the car is now
NOW_X = 2.0               # m: "now", just ahead of the bumper where the lines are reliable
MIN_V = 15.0 / 3.6
MAX_V = 90.0 / 3.6
CURVE_START = 0.003       # 1/m (R ~330 m): the guard starts to count
CURVE_FULL = 0.005        # 1/m (R 200 m): full authority
MIN_INSIDE_PROB = 0.5
MAX_INSIDE_STD = 0.4
MIN_WIDTH, MAX_WIDTH = 2.6, 4.8
DEFAULT_WIDTH = 3.4       # when the outside line is not confident
LOOKAHEAD_S = 1.2
MIN_LOOKAHEAD = 8.0

MAX_CORRECTION = 0.008    # 1/m
MAX_LAT_ACCEL = 0.8       # m/s^2 the correction may take off the bend
MAX_SHARE = 0.6           # of the model's curvature: it eases a bend, never straightens it
TARGET_TAU = 0.4          # s, low-pass on the target
JERK_UP = 0.6             # m/s^3 lateral jerk while building up
JERK_DOWN = 0.4           # m/s^3 while letting go
HOLD_S = 0.8              # s: keep the target through a lane line flickering under its gate

# LaneCenterOffset: full on straights, none in a curve (an offset toward the
# inside of a bend pushes the car over the line)
OFFSET_FADE_START = 0.002
OFFSET_FADE_END = 0.004

PARAM_PATH = Path("/data/params/d/VfCurveGuard")
PARAM_CHECK_FRAMES = 100


def curve_offset_fade(curvature: float) -> float:
  """1 on a straight, 0 in a curve: the share of LaneCenterOffset to keep."""
  k = abs(float(curvature))
  if not np.isfinite(k):
    return 0.0
  return float(np.clip((OFFSET_FADE_END - k) / (OFFSET_FADE_END - OFFSET_FADE_START), 0.0, 1.0))


def _read_enabled(path: Path = PARAM_PATH) -> bool:
  try:
    return path.read_text(encoding="utf-8").strip().lower() not in ("0", "false")
  except OSError:
    return True


def _line(lines, i):
  x = np.asarray(lines[i].x, dtype=float)
  y = np.asarray(lines[i].y, dtype=float)
  if x.size < 2 or x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
    return None
  return x, y


def _at(line, x):
  lx, ly = line
  if not lx[0] <= x <= lx[-1]:
    return None
  return float(np.interp(x, lx, ly))


class CurveGuard:
  def __init__(self, param_path: Path = PARAM_PATH):
    self.param_path = param_path
    self.enabled = _read_enabled(param_path)
    self._check = 0
    self.correction = 0.0   # 1/m, added to the desired curvature
    self.target = 0.0       # low-passed target
    self.raw_target = 0.0
    self.active = False
    self._held = 0.0

  def reset(self) -> None:
    self.correction = 0.0
    self.target = 0.0
    self.raw_target = 0.0
    self.active = False
    self._held = 0.0

  def _target(self, model_curvature: float, model_v2, v_ego: float) -> tuple[float, bool]:
    """The correction this frame calls for (before smoothing), and whether the lines were good enough to tell.

    (0, True): no correction needed. (0, False): could not tell (a line missing or unsure)."""
    k = abs(model_curvature)
    if not (MIN_V <= v_ego <= MAX_V) or not np.isfinite(k) or k < CURVE_START:
      return 0.0, True
    try:
      lines = model_v2.laneLines
      probs = np.asarray(model_v2.laneLineProbs, dtype=float)
      stds = np.asarray(model_v2.laneLineStds, dtype=float)
      if len(lines) < 3 or probs.size < 3:
        return 0.0, False
      left, right = _line(lines, 1), _line(lines, 2)
      path = _line([None, model_v2.position], 1)
      if left is None or right is None or path is None:
        return 0.0, False

      lookahead = max(MIN_LOOKAHEAD, LOOKAHEAD_S * v_ego)
      # the inside of the bend is the side the curvature turns to (y+ = right)
      inside_left = model_curvature < 0
      i_in, i_out = (1, 2) if inside_left else (2, 1)
      if not (np.isfinite(probs[i_in]) and probs[i_in] >= MIN_INSIDE_PROB):
        return 0.0, False
      if stds.size >= 3 and np.isfinite(stds[i_in]) and stds[i_in] > MAX_INSIDE_STD:
        return 0.0, False
      inside, outside = (left, right) if inside_left else (right, left)
      outward = 1.0 if inside_left else -1.0          # +y is outward in a left bend
      out_ok = np.isfinite(probs[i_out]) and probs[i_out] >= MIN_INSIDE_PROB

      def lane(x):
        """(inside line y, lane centre y) at x, or None."""
        y_in = _at(inside, x)
        if y_in is None:
          return None
        y_out = _at(outside, x) if out_ok else None
        width = (y_out - y_in) * outward if y_out is not None else DEFAULT_WIDTH
        if not MIN_WIDTH <= width <= MAX_WIDTH:
          return None
        return y_in, y_in + outward * width / 2

      ahead, now = lane(lookahead), lane(NOW_X)
      y_path = _at(path, lookahead)
      if ahead is None or y_path is None:
        return 0.0, False
      y_in, y_centre = ahead
      need = MARGIN - ((y_path - y_in) * outward - HALF_WIDTH)
      if now is not None:
        # the car itself (y = 0) already too close: move out at least that much
        need = max(need, MARGIN_NOW - ((0.0 - now[0]) * outward - HALF_WIDTH))
      room = (y_centre - y_path) * outward                     # how far the path may move out
      shift = min(need, room)
      if shift <= 0.0:
        return 0.0, True
      # nothing on near-straights, full once in a real curve
      w = float(np.clip((k - CURVE_START) / (CURVE_FULL - CURVE_START), 0.0, 1.0))
      cap = min(MAX_CORRECTION, MAX_LAT_ACCEL / max(v_ego, 1.0) ** 2, MAX_SHARE * k)
      return outward * w * min(cap, 2.0 * shift / lookahead ** 2), True
    except (AttributeError, IndexError, TypeError, ValueError):
      return 0.0, False

  def update(self, model_curvature, model_v2, v_ego, lat_active, blinker=False, dt=DT_CTRL) -> float:
    """The desired curvature with the guard's correction added."""
    model_curvature = float(model_curvature)
    self._check += 1
    if self._check >= PARAM_CHECK_FRAMES:
      self._check = 0
      self.enabled = _read_enabled(self.param_path)

    try:
      lcs = model_v2.meta.laneChangeState
      lane_change = str(lcs) != "off" and lcs not in (0, "off")   # a cereal enum or a plain int
    except (AttributeError, TypeError, ValueError):
      lane_change = True

    if not self.enabled or not lat_active:
      self.reset()
      return model_curvature

    v = max(float(v_ego), 1.0)
    if blinker or lane_change:
      # the driver asked for the lane change: let go, gently
      raw, certain = 0.0, True
    else:
      raw, certain = self._target(model_curvature, model_v2, float(v_ego))
    if not certain and self.raw_target != 0.0 and self._held < HOLD_S:
      self._held += dt                    # a line flickered: keep what we had for a moment
    else:
      self._held = 0.0
      self.raw_target = raw
    self.target += (self.raw_target - self.target) * min(1.0, dt / TARGET_TAU)
    self.active = self.raw_target != 0.0

    # move toward the target at a fixed lateral jerk: faster away from zero, slower back
    growing = abs(self.target) > abs(self.correction) and self.target * self.correction >= 0.0
    step = (JERK_UP if growing else JERK_DOWN) / v ** 2 * dt
    self.correction += float(np.clip(self.target - self.correction, -step, step))
    return model_curvature + self.correction
