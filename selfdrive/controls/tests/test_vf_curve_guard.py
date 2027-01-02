from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib import vf_curve_guard as G
from openpilot.selfdrive.controls.lib.vf_curve_guard import CurveGuard, curve_offset_fade

_XS = np.linspace(0.0, 60.0, 61)
_V = 40 / 3.6


def _line(y0, k):
  """A line y0 off the car's axis that bends with curvature k (y+ = right, k+ turns right)."""
  return SimpleNamespace(x=_XS.copy(), y=y0 + 0.5 * k * _XS ** 2)


def _model(k_road, path_off, left=-1.7, right=1.7, probs=(0.9, 0.9), stds=(0.1, 0.1), lane_change=0):
  """A bend of curvature k_road; the model's path sits path_off (y+ = right) from the lane centre."""
  centre = 0.5 * (left + right)
  return SimpleNamespace(
    laneLines=[_line(left - 3.4, k_road), _line(left, k_road), _line(right, k_road), _line(right + 3.4, k_road)],
    laneLineProbs=[0.1, probs[0], probs[1], 0.1],
    laneLineStds=[0.5, stds[0], stds[1], 0.5],
    position=_line(centre + path_off, k_road),
    meta=SimpleNamespace(laneChangeState=lane_change),
  )


def _guard(tmp_path, enabled=True):
  p = tmp_path / "VfCurveGuard"
  if not enabled:
    p.write_text("0")
  return CurveGuard(param_path=p)


def _settle(guard, k, model, v=_V, **kw):
  out = k
  for _ in range(300):
    out = guard.update(k, model, v, True, **kw)
  return out


@pytest.mark.parametrize("k", [-0.012, 0.012])
def test_cutting_path_is_pushed_outward(tmp_path, k):
  # the model's path sits 1.0 m toward the inside of the bend: the body is over the inside line
  inside = -1.0 if k < 0 else 1.0
  g = _guard(tmp_path)
  out = _settle(g, k, _model(k, inside * 1.0))
  corr = out - k
  assert g.active
  assert corr * inside < 0, "the correction must point outward"
  assert abs(out) < abs(k), "it eases the curve off, it never tightens it"
  assert abs(corr) <= G.MAX_CORRECTION + 1e-9


def _curl_back(line, start=40):
  """Make the far end of a line run backward in x, as the model's path does in a sharp bend."""
  x = np.asarray(line.x, dtype=float).copy()
  x[start:] = x[start] - np.arange(1, x.size - start + 1) * 0.5
  return SimpleNamespace(x=x, y=np.asarray(line.y, dtype=float))


@pytest.mark.parametrize("k", [-0.016, 0.016])
def test_sharp_bend_with_path_curling_back_is_still_guarded(tmp_path, k):
  # 000000e3 14:16:51-14:16:56 20/12: R ~60 m, the model's path x fell past ~55 m and the
  # guard dropped the whole path, so it did nothing while the body was 0.67 m over the inside line
  inside = -1.0 if k < 0 else 1.0
  m = _model(k, inside * 1.0)
  m.position = _curl_back(m.position)
  m.laneLines = [_curl_back(line) for line in m.laneLines]
  g = _guard(tmp_path)
  out = _settle(g, k, m)
  assert g.active
  assert (out - k) * inside < 0 and abs(out) < abs(k)
  ref = _guard(tmp_path)
  assert out == pytest.approx(_settle(ref, k, _model(k, inside * 1.0)), abs=1e-6), "same as with a clean path"


def test_line_cut_at_the_first_backward_step():
  line = SimpleNamespace(x=[0.0, 5.0, 10.0, 9.0, 20.0], y=[0.0, 1.0, 2.0, 3.0, 4.0])
  x, y = G._line([line], 0)
  assert list(x) == [0.0, 5.0, 10.0] and list(y) == [0.0, 1.0, 2.0]
  assert G._line([SimpleNamespace(x=[0.0, 0.0, 1.0], y=[0.0, 0.0, 0.0])], 0) is None
  assert G._at((np.array([0.0, 5.0, 10.0]), np.array([0.0, 1.0, 2.0])), 16.0) is None, "too short for the lookahead: unknown"


def test_centred_path_is_left_alone(tmp_path):
  g = _guard(tmp_path)
  k = -0.012
  assert _settle(g, k, _model(k, 0.0)) == pytest.approx(k)
  assert not g.active


def test_path_a_little_wide_but_clear_is_left_alone(tmp_path):
  # 0.2 m toward the outside: the body is still 0.5 m off the outside line
  g = _guard(tmp_path)
  k = -0.012
  assert _settle(g, k, _model(k, +0.2)) == pytest.approx(k)
  assert not g.active


@pytest.mark.parametrize("k", [-0.012, 0.012])
def test_running_wide_is_pulled_back_inward(tmp_path, k):
  # the model runs 0.9 m wide: the body is over the outside line
  outside = 1.0 if k < 0 else -1.0
  g = _guard(tmp_path)
  out = _settle(g, k, _model(k, outside * 0.9))
  corr = out - k
  assert g.active
  assert corr * outside < 0, "the correction must point inward"
  assert abs(out) > abs(k), "it tightens the bend"
  assert abs(corr) <= min(G.MAX_SHARE * abs(k), G.MAX_LAT_ACCEL / _V ** 2) + 1e-9


def test_unsure_outside_line_is_not_guarded(tmp_path):
  # running wide toward a line the model is not sure of: no guess, no correction
  g = _guard(tmp_path)
  k = -0.012
  assert _settle(g, k, _model(k, +0.9, probs=(0.9, 0.3))) == pytest.approx(k)


def test_narrow_lane_aims_at_its_centre(tmp_path):
  # 2.7 m lane: both margins cannot hold; a path 0.3 m inside is moved toward the centre, not beyond
  g = _guard(tmp_path)
  k = -0.012
  model = _model(k, -0.3, left=-1.35, right=1.35)
  out = _settle(g, k, model)
  look = max(G.MIN_LOOKAHEAD, G.LOOKAHEAD_S * _V)
  assert 0 < out - k <= 2 * 0.3 / look ** 2 + 1e-9


def test_never_moves_the_path_past_the_lane_centre(tmp_path):
  # a narrow lane: reaching the margin would need more than the path's offset from the centre
  g = _guard(tmp_path)
  k = -0.012
  off = -0.3
  model = _model(k, off, left=-1.4, right=1.4)
  out = _settle(g, k, model)
  look = max(G.MIN_LOOKAHEAD, G.LOOKAHEAD_S * _V)
  assert (out - k) <= 2 * abs(off) / look ** 2 + 1e-9


@pytest.mark.parametrize("k", [0.0, 0.001, -0.0025])
def test_straight_and_gentle_curves_are_left_alone(tmp_path, k):
  g = _guard(tmp_path)
  assert _settle(g, k, _model(k, -1.0 if k <= 0 else 1.0)) == pytest.approx(k)


@pytest.mark.parametrize("case", ["blinker", "lane_change", "inactive", "slow", "fast", "unsure_inside", "off"])
def test_stays_out(tmp_path, case):
  k = -0.012
  model = _model(k, -1.0, lane_change=1 if case == "lane_change" else 0,
                 probs=(0.3, 0.9) if case == "unsure_inside" else (0.9, 0.9))
  g = _guard(tmp_path, enabled=case != "off")
  v = {"slow": 10 / 3.6, "fast": 100 / 3.6}.get(case, _V)
  out = k
  for _ in range(300):
    out = g.update(k, model, v, case != "inactive", blinker=case == "blinker")
  assert out == pytest.approx(k)
  assert g.correction == 0.0


def test_unsure_outside_line_uses_a_default_width(tmp_path):
  # the target is worked out with a default lane width ...
  g = _guard(tmp_path)
  k = -0.012
  out = _settle(g, k, _model(k, -1.0, probs=(0.9, 0.2)))
  assert g.correction > 0
  # ... but toward a line it cannot see, it only pushes while the body is near the inside line
  # (0.7 m off it here: in a 3.0 m lane that would already be past the centre)
  assert out == pytest.approx(k)


@pytest.mark.parametrize("v_kph", [30, 50, 80])
def test_moves_at_a_bounded_lateral_jerk(tmp_path, v_kph):
  v = v_kph / 3.6
  g = _guard(tmp_path)
  k = -0.012 if v_kph < 70 else -0.006
  cut = _model(k, -1.0)
  prev = 0.0
  for _ in range(400):
    g.update(k, cut, v, True)
    assert abs(g.correction - prev) * v ** 2 / G.DT_CTRL <= G.JERK_UP + 1e-9
    prev = g.correction
  assert g.correction > 0
  for _ in range(400):
    g.update(k, _model(k, 0.0), v, True)
    assert abs(g.correction - prev) * v ** 2 / G.DT_CTRL <= G.JERK_DOWN + 1e-9
    prev = g.correction
  assert g.correction == pytest.approx(0.0, abs=1e-6)


def test_one_frame_blip_barely_moves_the_wheel(tmp_path):
  # a single cutting model frame among good ones (lane line flicker) must not kick the wheel
  g = _guard(tmp_path)
  k = -0.012
  good, cut = _model(k, 0.0), _model(k, -1.0)
  peak = 0.0
  for i in range(200):
    g.update(k, cut if 100 <= i < 105 else good, _V, True)
    peak = max(peak, abs(g.correction))
  assert peak * _V ** 2 < 0.1           # < 0.1 m/s^2 (0.01 g) of lateral accel: not felt


@pytest.mark.parametrize("v_kph, k", [(30, -0.02), (60, -0.012), (85, -0.006)])
def test_correction_is_capped_in_lateral_accel_and_share(tmp_path, v_kph, k):
  v = v_kph / 3.6
  g = _guard(tmp_path)
  _settle(g, k, _model(k, -1.6), v=v)
  for _ in range(800):
    g.update(k, _model(k, -1.6), v, True)
  assert abs(g.correction) * v ** 2 <= G.MAX_LAT_ACCEL + 1e-9
  assert abs(g.correction) <= G.MAX_SHARE * abs(k) + 1e-9
  assert abs(g.correction) <= G.MAX_CORRECTION + 1e-9


def test_car_already_close_to_the_line_is_moved_out(tmp_path):
  # the path ahead is fine, but the car sits with its body 0.05 m off the inside line now
  g = _guard(tmp_path)
  k = -0.012
  model = _model(k, 0.0, left=-1.05, right=2.35)     # car 0.65 m left of the lane centre
  model.position = _line(0.0, k)                     # model path: straight on from the car
  out = _settle(g, k, model)
  assert out - k > 0


def test_driver_override_resets_at_once(tmp_path):
  g = _guard(tmp_path)
  k = -0.012
  _settle(g, k, _model(k, -1.0))
  assert g.correction != 0
  assert g.update(k, _model(k, -1.0), _V, False) == k
  assert g.correction == 0.0


def test_param_is_reread(tmp_path):
  p = tmp_path / "VfCurveGuard"
  g = CurveGuard(param_path=p)
  assert g.enabled
  p.write_text("0")
  for _ in range(G.PARAM_CHECK_FRAMES):
    g.update(0.0, _model(0.0, 0.0), _V, True)
  assert not g.enabled


def test_bad_model_data_does_not_raise(tmp_path):
  g = _guard(tmp_path)
  bad = SimpleNamespace(laneLines=[], laneLineProbs=[], laneLineStds=[], position=None,
                        meta=SimpleNamespace(laneChangeState=0))
  assert g.update(-0.012, bad, _V, True) == pytest.approx(-0.012)
  nan = _model(-0.012, -1.0)
  nan.laneLines[1].y[5] = float("nan")
  assert g.update(-0.012, nan, _V, True) == pytest.approx(-0.012)


@pytest.mark.parametrize("k, share", [(0.0, 1.0), (0.002, 1.0), (-0.003, 0.5), (0.004, 0.0), (-0.02, 0.0), (float("nan"), 0.0)])
def test_offset_fades_out_in_curves(k, share):
  assert curve_offset_fade(k) == pytest.approx(share)


@pytest.mark.parametrize("why", ["blinker", "lane_change"])
def test_blinker_mid_curve_lets_go_gently(tmp_path, why):
  # the driver signals in a bend while the guard holds the car out: no step back toward the line
  g = _guard(tmp_path)
  k = -0.012
  _settle(g, k, _model(k, -1.0))
  for _ in range(400):
    g.update(k, _model(k, -1.0), _V, True)
  held = g.correction
  assert held > 0
  model = _model(k, -1.0, lane_change=1 if why == "lane_change" else 0)
  prev = held
  for _ in range(50):
    g.update(k, model, _V, True, blinker=why == "blinker")
    assert abs(g.correction - prev) * _V ** 2 / G.DT_CTRL <= G.JERK_DOWN + 1e-9
    prev = g.correction
  assert 0 < g.correction < held


def test_line_flicker_holds_the_correction(tmp_path):
  # the inside line drops under its gate for a few model frames mid-correction
  g = _guard(tmp_path)
  k = -0.012
  cut = _model(k, -1.0)
  unsure = _model(k, -1.0, probs=(0.3, 0.9))
  for _ in range(400):
    g.update(k, cut, _V, True)
  before = g.correction
  for _ in range(40):                       # 0.4 s
    g.update(k, unsure, _V, True)
  assert g.correction == pytest.approx(before, rel=0.02)
  for _ in range(400):                      # it stays unsure: the hold ends and it lets go
    g.update(k, unsure, _V, True)
  assert g.correction < before


def _held_outward(tmp_path, k=-0.012):
  """A guard pushing a left bend outward (path cutting 1 m), car centred: its correction is built up."""
  g = _guard(tmp_path)
  for _ in range(400):
    g.update(k, _model(k, -1.0), _V, True)
  assert g.correction > 0 and g.room == pytest.approx(1.0)
  return g


@pytest.mark.parametrize("left, right", [
  (-2.05, 1.35),    # body 0.35 m past the lane centre toward the outside line
  (-2.6, 1.2),      # body 0.2 m off the outside line in a wide lane
])
def test_no_push_toward_a_line_the_car_is_already_near(tmp_path, left, right):
  # route 000000bc 18/12: the model kept cutting a left bend, the guard kept easing it while the car
  # drifted past the centre, and the body came within 0.1 m of the outside line
  k = -0.012
  g = _held_outward(tmp_path, k)
  model = _model(k, -1.0, left=left, right=right)
  out = k
  for _ in range(100):                      # 1 s
    out = g.update(k, model, _V, True)
  assert g.room == pytest.approx(0.0)
  assert out == pytest.approx(k)


def test_no_push_with_no_line_seen(tmp_path):
  # the lines fade out (prob 0.1-0.25) mid-correction: the hold must not keep pushing blind
  k = -0.012
  g = _held_outward(tmp_path, k)
  faded = _model(k, -1.0, probs=(0.15, 0.2))
  prev = g.update(k, faded, _V, True) - k
  for _ in range(100):                      # 1 s
    out = g.update(k, faded, _V, True) - k
    # it lets go fast, but no faster than ROOM_JERK
    assert abs(out - prev) <= G.ROOM_JERK / _V ** 2 * G.DT_CTRL + 1e-9
    prev = out
  assert prev == pytest.approx(0.0, abs=1e-9)


def _lat_jerk(outs, v=_V):
  return max(abs(b - a) for a, b in zip(outs, outs[1:], strict=False)) * v ** 2 / G.DT_CTRL


def test_room_cut_is_jerk_limited(tmp_path):
  # 000000e3 14:16:56 20/12: leaving the bend the lines jumped, room fell 1 -> 0 in ~1 s and took the
  # 0.8 m/s^2 push off at ~2 m/s^3. Now the push comes off no faster than ROOM_JERK.
  k = -0.012
  g = _held_outward(tmp_path, k)
  over = _model(k, -1.0, left=-1.7, right=1.05)   # the body now 0.05 m off the push-side line: no room
  outs = [g.update(k, over, _V, True) - k for _ in range(150)]
  assert _lat_jerk(outs) <= G.ROOM_JERK + 1e-6
  assert outs[-1] == pytest.approx(0.0, abs=1e-9)


def test_no_swing_straight_back_the_other_way(tmp_path):
  # 000000e3 14:16:58-14:17:00 20/12: right after letting go of a push outward, the guard pushed the
  # other way (+0.36 m/s^2). It must wait REVERSE_HOLD_S once the push is gone.
  k = 0.012
  g = _guard(tmp_path)
  _settle(g, k, _model(k, 1.0))                   # cutting a right bend: pushed left (negative)
  assert g.applied < 0.0
  wide = _model(k, -1.0, right=2.4)               # now running wide toward the left line: wants a push right
  outs = []
  for _ in range(int((G.REVERSE_HOLD_S + 3.0) / G.DT_CTRL)):
    outs.append(g.update(k, wide, _V, True) - k)
  quiet_at = next(i for i, o in enumerate(outs) if abs(o) * _V ** 2 <= G.QUIET_ACCEL)
  hold_end = quiet_at + int(G.REVERSE_HOLD_S / G.DT_CTRL) - 1
  assert max(outs[:hold_end]) <= 1e-9, "no push the other way while the last one has just gone"
  assert max(outs) > 0.0, "after the hold it may correct the other way"
  assert _lat_jerk(outs) <= max(G.ROOM_JERK, G.JERK_UP) + 1e-6


def test_unseen_push_side_still_pushes_off_the_inside_line(tmp_path):
  # the outside line is not seen, but the body sits 0.2 m off the inside line: keep easing the bend
  k = -0.012
  g = _guard(tmp_path)
  model = _model(k, -1.0, left=-1.2, right=2.2, probs=(0.9, 0.1))
  out = _settle(g, k, model)
  assert g.room == pytest.approx(1.0)
  assert out - k > 0


def test_room_comes_back_slowly(tmp_path):
  k = -0.012
  g = _held_outward(tmp_path, k)
  past = _model(k, -1.0, left=-2.05, right=1.35)
  for _ in range(100):
    g.update(k, past, _V, True)
  assert g.room == pytest.approx(0.0)
  for _ in range(50):                       # back near the centre for 0.5 s
    g.update(k, _model(k, -1.0), _V, True)
  assert g.room == pytest.approx(50 * G.ROOM_RATE_UP * G.DT_CTRL, abs=0.02)


def _store(tmp_path, monkeypatch):
  store = tmp_path / "qmpilot"
  legacy = tmp_path / "params" / "VfCurveGuard"
  monkeypatch.setattr(G, "STORE_DIRS", (store,))
  monkeypatch.setattr(G, "LEGACY_PATH", legacy)
  return store / "VfCurveGuard", legacy


def test_switch_is_stored_outside_params(tmp_path, monkeypatch):
  stored, legacy = _store(tmp_path, monkeypatch)
  assert G.curve_guard_enabled()                 # nothing stored: on
  G.set_curve_guard(False)
  assert stored.read_text() == "0"
  assert not legacy.exists()
  assert not G.curve_guard_enabled()
  assert not CurveGuard().enabled
  G.set_curve_guard(True)
  assert G.curve_guard_enabled()


def test_switch_wins_over_an_old_params_file(tmp_path, monkeypatch):
  stored, legacy = _store(tmp_path, monkeypatch)
  legacy.parent.mkdir(parents=True)
  legacy.write_text("0")
  assert not G.curve_guard_enabled()             # the old way still works until a reboot
  G.set_curve_guard(True)
  assert G.curve_guard_enabled()


def test_switch_off_in_a_drive_is_picked_up(tmp_path, monkeypatch):
  _store(tmp_path, monkeypatch)
  g = CurveGuard()
  k = -0.012
  _settle(g, k, _model(k, -1.0))
  assert g.correction != 0
  G.set_curve_guard(False)
  for _ in range(G.PARAM_CHECK_FRAMES):
    out = g.update(k, _model(k, -1.0), _V, True)
  assert not g.enabled
  assert out == k and g.correction == 0.0
