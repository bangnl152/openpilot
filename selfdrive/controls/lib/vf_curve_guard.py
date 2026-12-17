"""VinFast: keep the body off the inside lane line in curves.

The big driving models cut curves: on 2026-12-17 (route 000000b7) the model's
path sat 0.8-1.6 m inside the lane centre in a left and a right bend, the car
followed it to within a few degrees and its body crossed the inside line; the
driver took over. LaneCentering does not catch this: with E2E authority 1.0 it
lets the model win once the model is more than 0.75 m off the centre.

CurveGuard looks about 1.2 s ahead along the model's path. When the body
(half width + margin) would come within the margin of the inside line, it
eases the curvature off just enough to move the path outward, never past the
lane centre and never inward. It only acts in real curves with a confident
inside line, and never during a lane change, with a blinker on or with lateral
inactive (a driver override drops latActive).

Model frame: y is positive to the right, and a positive curvature turns right
(the same convention lane_centering.py uses), so moving the path by dy at
lookahead L takes 2 * dy / L**2 of curvature.

/data/params/d/VfCurveGuard = 0 turns it off; missing stays on.
"""
from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_CTRL

HALF_WIDTH = 1.0          # VF8/VF9 ~2.0 m wide
MARGIN = 0.4              # keep the body this far inside the line (0.25 left it 0.05-0.08 m off the line in the 17/12 replay)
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
RATE_UP = 0.010           # 1/m per s
RATE_DOWN = 0.006         # 1/m per s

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
    self.target = 0.0
    self.active = False

  def reset(self) -> None:
    self.correction = 0.0
    self.target = 0.0
    self.active = False

  def _target(self, model_curvature: float, model_v2, v_ego: float) -> float:
    """The correction this frame calls for (before rate limits), 0 when the guard stays out."""
    k = abs(model_curvature)
    if not (MIN_V <= v_ego <= MAX_V) or not np.isfinite(k) or k < CURVE_START:
      return 0.0
    try:
      lines = model_v2.laneLines
      probs = np.asarray(model_v2.laneLineProbs, dtype=float)
      stds = np.asarray(model_v2.laneLineStds, dtype=float)
      if len(lines) < 3 or probs.size < 3:
        return 0.0
      left, right = _line(lines, 1), _line(lines, 2)
      path = _line([None, model_v2.position], 1)
      if left is None or right is None or path is None:
        return 0.0

      lookahead = max(MIN_LOOKAHEAD, LOOKAHEAD_S * v_ego)
      # the inside of the bend is the side the curvature turns to (y+ = right)
      inside_left = model_curvature < 0
      i_in, i_out = (1, 2) if inside_left else (2, 1)
      if not (np.isfinite(probs[i_in]) and probs[i_in] >= MIN_INSIDE_PROB):
        return 0.0
      if stds.size >= 3 and np.isfinite(stds[i_in]) and stds[i_in] > MAX_INSIDE_STD:
        return 0.0

      y_in = _at(left if inside_left else right, lookahead)
      y_out = _at(right if inside_left else left, lookahead)
      y_path = _at(path, lookahead)
      if y_in is None or y_path is None:
        return 0.0
      outward = 1.0 if inside_left else -1.0          # +y is outward in a left bend
      out_ok = y_out is not None and np.isfinite(probs[i_out]) and probs[i_out] >= MIN_INSIDE_PROB
      width = (y_out - y_in) * outward if out_ok else DEFAULT_WIDTH
      if not MIN_WIDTH <= width <= MAX_WIDTH:
        return 0.0
      y_centre = y_in + outward * width / 2

      body_to_line = (y_path - y_in) * outward - HALF_WIDTH   # > 0: the body is inside the lane
      need = MARGIN - body_to_line
      room = (y_centre - y_path) * outward                     # how far the path may move out
      shift = min(need, room)
      if shift <= 0.0:
        return 0.0
      # transition weight: nothing on near-straights, full once in a real curve
      w = float(np.clip((k - CURVE_START) / (CURVE_FULL - CURVE_START), 0.0, 1.0))
      return outward * w * min(MAX_CORRECTION, 2.0 * shift / lookahead ** 2)
    except (AttributeError, IndexError, TypeError, ValueError):
      return 0.0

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

    if not self.enabled or not lat_active or blinker or lane_change:
      self.reset()
      return model_curvature

    self.target = self._target(model_curvature, model_v2, float(v_ego))
    self.active = self.target != 0.0
    # rate limit: build up fast enough to catch a cut, let go a bit slower
    step_up, step_down = RATE_UP * dt, RATE_DOWN * dt
    if abs(self.target) > abs(self.correction) and np.sign(self.target) == np.sign(self.correction or self.target):
      self.correction += float(np.clip(self.target - self.correction, -step_up, step_up))
    else:
      self.correction += float(np.clip(self.target - self.correction, -step_down, step_down))
    return model_curvature + self.correction
