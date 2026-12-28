"""VinFast: keep the body off both lane lines in curves.

The big driving models cut curves: on 2026-12-17 (route 000000b7) the model's
path sat 0.8-1.6 m inside the lane centre in a left and a right bend, the car
followed it to within a few degrees and its body crossed the inside line; the
driver took over. A model that runs wide does the same to the outside line.
LaneCentering does not catch either: with E2E authority 1.0 it lets the model
win once the model is more than 0.75 m off the centre.

CurveGuard looks about 1.2 s ahead along the model's path, and at where the
car is now. When the body (half width + margin) would come within the margin
of either line, it moves the path back toward the lane centre just enough:
easing the bend off for the inside line, tightening it for the outside one.
Never past the lane centre, and each line only counts when the model is sure
of it. A lane too narrow for both margins is aimed at its centre.

Smoothness comes first, since it rides on every curve:
- the target is low-passed, so the model's 20 Hz frame-to-frame noise and a
  lane line flickering around its probability gate do not reach the wheel;
- the correction moves at a fixed lateral jerk (m/s^3), not a fixed curvature
  rate, so it is as gentle at 80 km/h as at 30;
- the correction is capped in lateral acceleration and as a share of the
  model's own curvature, both ways;
- when the lines flicker out of confidence mid-correction, the target is held
  for HOLD_S instead of dropping; a blinker or a lane change lets go at the
  same jerk limit rather than at once. Only a driver override (lateral
  inactive) drops the correction at once: the driver has the wheel then.

Room on the side it pushes toward (route 000000bc, 18/12, a left bend R 43 m):
the model kept cutting, so the guard kept easing the bend while the car itself
drifted past the lane centre; then the lines faded (prob 0.1-0.3), the hold
and the slow let-go kept pushing outward and the body came within 0.1 m of
the outside line before the driver took over. So the correction is scaled by
the room the car has right now, from any line seen at all (prob >= SEEN_PROB):
none once the body is ROOM_PAST_CENTRE past the lane centre toward the push or
within ROOM_MIN of that line. With no line seen on the push side, that line is
put UNSEEN_WIDTH from the other one; with no line seen at all, no push. The
scale drops fast (ROOM_RATE_DOWN) and comes back slowly.

It only acts in real curves, and never during a lane change, with a blinker
on or with lateral inactive (a driver override drops latActive).

Model frame: y is positive to the right, and a positive curvature turns right
(the same convention lane_centering.py uses), so moving the path by dy at
lookahead L takes 2 * dy / L**2 of curvature.

/data/qmpilot/VfCurveGuard = 0 turns it off; missing stays on. The switch is
"VinFast - Curve guard" on the vehicle settings page, next to VN follow. It is
not kept in /data/params/d: manager deletes unknown keys there on every start,
so a 0 written there only lasted until the next drive. That old file is still
read as a last fallback.
"""
import os
from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_CTRL

HALF_WIDTH = 1.0          # VF8/VF9 ~2.0 m wide
MARGIN = 0.3              # keep the body this far off the line, ahead (0.25 left it 0.05-0.08 m off in the 17/12 replay;
                          # 0.4 kept nudging in mild bends: 0.3 cuts guard time ~20 % in the logs, sharp bends unchanged)
MARGIN_NOW = 0.15         # ... and where the car is now
NOW_X = 2.0               # m: "now", just ahead of the bumper where the lines are reliable
MIN_V = 15.0 / 3.6
MAX_V = 90.0 / 3.6
CURVE_START = 0.003       # 1/m (R ~330 m): the guard starts to count
CURVE_FULL = 0.005        # 1/m (R 200 m): full authority
MIN_LINE_PROB = 0.5
MAX_LINE_STD = 0.4
MIN_WIDTH, MAX_WIDTH = 2.6, 4.8
DEFAULT_WIDTH = 3.4       # when only one line is confident
LOOKAHEAD_S = 1.2
MIN_LOOKAHEAD = 8.0

MAX_CORRECTION = 0.008    # 1/m
MAX_LAT_ACCEL = 0.8       # m/s^2 the correction may take off or add to the bend
MAX_SHARE = 0.6           # of the model's curvature: it eases or tightens a bend, never straightens it
TARGET_TAU = 0.4          # s, low-pass on the target
JERK_UP = 0.6             # m/s^3 lateral jerk while building up
JERK_DOWN = 0.4           # m/s^3 while letting go
HOLD_S = 0.8              # s: keep the target through a lane line flickering under its gate

# LaneCenterOffset: full on straights, none in a curve (an offset toward the
# inside of a bend pushes the car over the line)
OFFSET_FADE_START = 0.002
OFFSET_FADE_END = 0.004

# room on the side the correction pushes toward, at NOW_X, from lines seen at all
SEEN_PROB = 0.3
ROOM_CENTRE_START = 0.05  # m past the lane centre toward the push: the push starts to shrink
ROOM_PAST_CENTRE = 0.2    # ... and is gone
ROOM_MIN = 0.3            # m from that line: no push left
ROOM_FULL = 0.6           # m from that line: full push
ROOM_RATE_DOWN = 2.0      # 1/s
ROOM_RATE_UP = 1.0        # 1/s
UNSEEN_WIDTH = 3.0        # m: a lane narrower than DEFAULT_WIDTH, to be safe, when the push side's line is not seen

# leaving a bend (000000e3 14:16:56-14:17:00 20/12): the lines jumped as the lane was picked up again,
# room fell 1 -> 0 in ~1 s and the 0.8 m/s^2 push went with it (2 m/s^3, past JERK_DOWN), then 1.5 s
# later the guard pushed the other way (+0.36 m/s^2): one swing back and forth the driver feels.
ROOM_JERK = 1.0           # m/s^3: the most room may take the push off per second (it cut at ~2)
REVERSE_HOLD_S = 2.0      # s the push must have been gone before it may push the other way
QUIET_ACCEL = 0.02        # m/s^2: below this the push counts as gone

PARAM = "VfCurveGuard"
# /data/qmpilot is writable and survives manager start, like VinFastVnFollow.
STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))
LEGACY_PATH = Path("/data/params/d") / PARAM
PARAM_PATH = None         # None: STORE_DIRS, then LEGACY_PATH
PARAM_CHECK_FRAMES = 100


def curve_offset_fade(curvature: float) -> float:
  """1 on a straight, 0 in a curve: the share of LaneCenterOffset to keep."""
  k = abs(float(curvature))
  if not np.isfinite(k):
    return 0.0
  return float(np.clip((OFFSET_FADE_END - k) / (OFFSET_FADE_END - OFFSET_FADE_START), 0.0, 1.0))


def _paths(path=None) -> list[Path]:
  if path is not None:
    return [Path(path)]
  return [d / PARAM for d in STORE_DIRS] + [LEGACY_PATH]


def _read_enabled(path=PARAM_PATH) -> bool:
  """Default on. The first readable 0/1 wins."""
  for p in _paths(path):
    try:
      text = p.read_text(encoding="utf-8").strip().lower()
    except OSError:
      continue
    if text in ("0", "false"):
      return False
    if text in ("1", "true"):
      return True
  return True


def curve_guard_enabled(path=PARAM_PATH) -> bool:
  return _read_enabled(path)


def set_curve_guard(on: bool, path=PARAM_PATH) -> None:
  """Store the switch; controlsd picks it up within PARAM_CHECK_FRAMES."""
  text = "1" if on else "0"
  targets = [Path(path)] if path is not None else [d / PARAM for d in STORE_DIRS]
  for dest in targets:
    try:
      dest.parent.mkdir(parents=True, exist_ok=True)
      tmp = dest.with_name(dest.name + ".tmp")
      tmp.write_text(text, encoding="utf-8")
      os.replace(tmp, dest)
    except OSError:
      pass


def _line(lines, i):
  """(x, y) of a line, cut where x stops going forward.

  In a sharp bend the model's path (and lines) can curl back at the far end (x
  falls past ~55-80 m: 000000e3 14:16:49-14:16:56 20/12, R ~60 m at 48 km/h).
  Dropping the whole line there left the guard blind exactly in that bend; it
  only needs the first ~16 m, so keep the part up to the first backward step."""
  x = np.asarray(lines[i].x, dtype=float)
  y = np.asarray(lines[i].y, dtype=float)
  if x.size < 2 or x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
    return None
  back = np.flatnonzero(np.diff(x) <= 0)
  n = int(back[0]) + 1 if back.size else x.size
  if n < 2:
    return None
  return x[:n], y[:n]


def _at(line, x):
  lx, ly = line
  if not lx[0] <= x <= lx[-1]:
    return None
  return float(np.interp(x, lx, ly))


class CurveGuard:
  def __init__(self, param_path=PARAM_PATH):
    self.param_path = param_path
    self.enabled = _read_enabled(param_path)
    self._check = 0
    self.correction = 0.0   # 1/m, added to the desired curvature
    self.target = 0.0       # low-passed target
    self.raw_target = 0.0
    self.active = False
    self._held = 0.0
    self.room = 1.0         # share of the correction the room on the push side allows
    self.applied = 0.0      # 1/m actually added (correction x room, rate limited)
    self._last_sign = 0.0   # side of the last push
    self._quiet = REVERSE_HOLD_S  # s since the push was last felt

  def reset(self) -> None:
    self.correction = 0.0
    self.target = 0.0
    self.raw_target = 0.0
    self.active = False
    self._held = 0.0
    self.room = 1.0
    self.applied = 0.0      # 1/m actually added (correction x room, rate limited)
    self._last_sign = 0.0
    self._quiet = REVERSE_HOLD_S

  @staticmethod
  def _room(model_v2, push_right: bool) -> float:
    """0..1: how much of a push to the right (push_right) or left the car's position right now allows."""
    try:
      lines = model_v2.laneLines
      probs = np.asarray(model_v2.laneLineProbs, dtype=float)
      if len(lines) < 3 or probs.size < 3:
        return 0.0

      def body_gap(i, side):
        if not (np.isfinite(probs[i]) and probs[i] >= SEEN_PROB):
          return None
        line = _line(lines, i)
        y = _at(line, NOW_X) if line is not None else None
        return None if y is None else y * side - HALF_WIDTH

      toward = body_gap(2, 1.0) if push_right else body_gap(1, -1.0)
      away = body_gap(1, -1.0) if push_right else body_gap(2, 1.0)
      if toward is None:
        if away is None:
          return 0.0                       # no line seen at all: do not push
        toward = UNSEEN_WIDTH - 2 * HALF_WIDTH - away   # a narrow lane, to be safe
      room = float(np.clip((toward - ROOM_MIN) / (ROOM_FULL - ROOM_MIN), 0.0, 1.0))
      if away is not None and MIN_WIDTH <= toward + away + 2 * HALF_WIDTH <= MAX_WIDTH:
        past = 0.5 * (away - toward)       # the body's offset from the lane centre toward the push
        room = min(room, float(np.clip((ROOM_PAST_CENTRE - past) / (ROOM_PAST_CENTRE - ROOM_CENTRE_START), 0.0, 1.0)))
      return room
    except (AttributeError, IndexError, TypeError, ValueError):
      return 0.0

  def _target(self, model_curvature: float, model_v2, v_ego: float) -> tuple[float, bool]:
    """The correction this frame calls for (before smoothing), and whether the lines were good enough to tell.

    (0, True): no correction needed. (0, False): could not tell (no confident line)."""
    k = abs(model_curvature)
    if not (MIN_V <= v_ego <= MAX_V) or not np.isfinite(k) or k < CURVE_START:
      return 0.0, True
    try:
      lines = model_v2.laneLines
      probs = np.asarray(model_v2.laneLineProbs, dtype=float)
      stds = np.asarray(model_v2.laneLineStds, dtype=float)
      if len(lines) < 3 or probs.size < 3:
        return 0.0, False
      path = _line([None, model_v2.position], 1)
      if path is None:
        return 0.0, False

      def sure(i):
        ok = np.isfinite(probs[i]) and probs[i] >= MIN_LINE_PROB
        if stds.size > i and np.isfinite(stds[i]) and stds[i] > MAX_LINE_STD:
          ok = False
        return _line(lines, i) if ok else None

      lookahead = max(MIN_LOOKAHEAD, LOOKAHEAD_S * v_ego)
      # work across the lane in u, measured from the inside line toward the outside
      # (the inside of the bend is the side the curvature turns to; y+ = right)
      inside_left = model_curvature < 0
      outward = 1.0 if inside_left else -1.0
      inside, outside = (sure(1), sure(2)) if inside_left else (sure(2), sure(1))
      if inside is None and outside is None:
        return 0.0, False

      def lane(x):
        """(u of the inside line, u of the outside line) at x, both relative to the car's axis, or None."""
        y_in = _at(inside, x) if inside is not None else None
        y_out = _at(outside, x) if outside is not None else None
        if y_in is None and y_out is None:
          return None
        if y_in is not None and y_out is not None:
          width = (y_out - y_in) * outward
          if not MIN_WIDTH <= width <= MAX_WIDTH:
            return None
        if y_in is None:
          y_in = y_out - outward * DEFAULT_WIDTH
        if y_out is None:
          y_out = y_in + outward * DEFAULT_WIDTH
        return y_in * outward, y_out * outward

      def shift_for(u, bounds, margin):
        """How far (u, + = outward) to move a body centred at u so it keeps the margin to each sure line."""
        u_in, u_out = bounds
        centre = 0.5 * (u_in + u_out)
        out = in_ = 0.0
        if inside is not None:
          out = max(0.0, margin - (u - u_in - HALF_WIDTH))        # too close to the inside line
        if outside is not None:
          in_ = max(0.0, margin - (u_out - u - HALF_WIDTH))       # too close to the outside line
        if out > 0.0 and in_ > 0.0:
          return centre - u                                        # narrow lane: aim at its centre
        if out > 0.0:
          return min(out, max(0.0, centre - u))                    # never past the centre
        if in_ > 0.0:
          return -min(in_, max(0.0, u - centre))
        return 0.0

      ahead = lane(lookahead)
      y_path = _at(path, lookahead)
      if ahead is None or y_path is None:
        return 0.0, False
      shift = shift_for(y_path * outward, ahead, MARGIN)
      now = lane(NOW_X)
      if now is not None:
        # the car itself (u = 0) already too close: move at least that much, the same way
        s_now = shift_for(0.0, now, MARGIN_NOW)
        if s_now * shift >= 0.0 and abs(s_now) > abs(shift):
          shift = s_now
      if shift == 0.0:
        # all clear, but only sure of that when both lines were seen
        return 0.0, inside is not None and outside is not None
      # nothing on near-straights, full once in a real curve
      w = float(np.clip((k - CURVE_START) / (CURVE_FULL - CURVE_START), 0.0, 1.0))
      cap = min(MAX_CORRECTION, MAX_LAT_ACCEL / max(v_ego, 1.0) ** 2, MAX_SHARE * k)
      return outward * w * float(np.clip(2.0 * shift / lookahead ** 2, -cap, cap)), True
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
    if self.raw_target * self._last_sign < 0.0 and self._quiet < REVERSE_HOLD_S:
      self.raw_target = 0.0               # just let go one way: do not swing straight back the other
    self.target += (self.raw_target - self.target) * min(1.0, dt / TARGET_TAU)
    self.active = self.raw_target != 0.0

    # move toward the target at a fixed lateral jerk: faster away from zero, slower back
    growing = abs(self.target) > abs(self.correction) and self.target * self.correction >= 0.0
    step = (JERK_UP if growing else JERK_DOWN) / v ** 2 * dt
    self.correction += float(np.clip(self.target - self.correction, -step, step))

    # only as much as the room on the side it pushes toward allows (a positive curvature moves right)
    room = self._room(model_v2, self.correction > 0.0) if self.correction != 0.0 else 1.0
    rate = ROOM_RATE_DOWN if room < self.room else ROOM_RATE_UP
    self.room += float(np.clip(room - self.room, -rate * dt, rate * dt))

    # what reaches the wheel: room may cut the push faster than JERK_DOWN, but not past ROOM_JERK
    want = self.correction * self.room
    growing = abs(want) > abs(self.applied) and want * self.applied >= 0.0
    step = (JERK_UP if growing else ROOM_JERK) / v ** 2 * dt
    self.applied += float(np.clip(want - self.applied, -step, step))
    if abs(self.applied) * v ** 2 > QUIET_ACCEL:
      self._last_sign = float(np.sign(self.applied))
      self._quiet = 0.0
    else:
      self._quiet += dt
    return model_curvature + self.applied
