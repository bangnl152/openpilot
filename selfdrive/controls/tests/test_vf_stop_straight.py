import pytest

from openpilot.selfdrive.controls.lib import vf_stop_straight as S
from openpilot.selfdrive.controls.lib.vf_stop_straight import StopStraight

KPH = 1 / 3.6


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
  monkeypatch.setattr(S, "STORE_DIRS", (tmp_path,))
  return tmp_path / S.PARAM


def _run(g, n, k, v_kph, a=0.0, standstill=False, lat=True):
  out = k
  for _ in range(n):
    out = g.update(k, v_kph * KPH, a, standstill, lat)
  return out


def test_default_on_and_switch(store):
  assert not store.exists() and S.stop_straight_enabled()
  S.set_stop_straight(False)
  assert store.read_text() == "0" and not S.stop_straight_enabled()
  S.set_stop_straight(True)
  assert S.stop_straight_enabled()


def test_off_passes_through():
  S.set_stop_straight(False)
  g = StopStraight()
  assert _run(g, 100, 0.011, 2.0, a=-0.5) == 0.011
  assert _run(g, 100, 0.011, 0.0, standstill=True) == 0.011


@pytest.mark.parametrize("v_kph,a", [(2.0, 0.0), (3.0, 0.3), (5.0, -0.1), (10.0, -1.0), (30.0, -2.0)])
def test_driving_slow_or_braking_above_6_is_untouched(v_kph, a):
  g = StopStraight()
  assert _run(g, 300, 0.011, v_kph, a=a) == 0.011


def test_braking_to_a_stop_straightens_at_2_per_s():
  g = StopStraight()
  _run(g, 50, 0.011, 20.0)
  out = _run(g, 10, 0.011, 4.0, a=-0.5)
  assert out == pytest.approx(0.011 * (1 - 10 * S.FACTOR_DOWN * S.DT_CTRL))
  assert _run(g, 50, 0.011, 3.0, a=-0.4) == 0.0


@pytest.mark.parametrize("v_kph,standstill", [(0.5, False), (0.0, True)])
def test_stopped_is_straight(v_kph, standstill):
  g = StopStraight()
  assert _run(g, 100, -0.025, v_kph, standstill=standstill) == 0.0


def test_hold_survives_a_coast_and_lets_go_when_pulling_away():
  g = StopStraight()
  _run(g, 100, 0.01, 0.0, standstill=True)
  assert _run(g, 100, 0.01, 2.0, a=0.0) == 0.0        # still rolling to the stop, not accelerating: keep straight
  out = _run(g, 100, 0.01, 2.0, a=0.5)                # pulling away: the model back at 0.5/s
  assert out == pytest.approx(0.01 * 100 * S.FACTOR_UP * S.DT_CTRL)
  assert _run(g, 200, 0.01, 3.0, a=0.2) == pytest.approx(0.01)


def test_passing_6_kph_lets_go():
  g = StopStraight()
  _run(g, 100, 0.01, 0.0, standstill=True)
  _run(g, 1, 0.01, 7.0, a=0.0)
  assert not g.holding


def test_lat_off_at_the_stop_passes_the_car_curvature_and_reengages_straight():
  g = StopStraight()
  _run(g, 50, 0.01, 20.0)
  assert g.update(0.004, 0.0, 0.0, True, False) == 0.004
  assert g.update(0.011, 0.0, 0.0, True, True) == 0.0


def test_pull_away_with_lat_off_still_ramps():
  g = StopStraight()
  _run(g, 100, 0.01, 0.0, standstill=True, lat=False)
  _run(g, 50, 0.01, 1.5, a=0.8, lat=False)            # 0.5 s rolling, lat off
  assert g.update(0.01, 2.0 * KPH, 0.8, False, True) == pytest.approx(0.01 * 51 * S.FACTOR_UP * S.DT_CTRL)


def test_switch_reread():
  g = StopStraight()
  S.set_stop_straight(False)
  _run(g, S.PARAM_CHECK_FRAMES, 0.01, 0.0, standstill=True)
  assert not g.enabled
  assert g.update(0.01, 0.0, 0.0, True, True) == 0.01
