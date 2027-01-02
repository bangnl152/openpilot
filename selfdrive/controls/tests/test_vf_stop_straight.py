import pytest

from openpilot.selfdrive.controls.lib import vf_stop_straight as S
from openpilot.selfdrive.controls.lib.vf_stop_straight import StopStraight

KPH = 1 / 3.6
DT = S.DT_CTRL


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
  monkeypatch.setattr(S, "STORE_DIRS", (tmp_path,))
  return tmp_path / S.PARAM


def _run(g, n, k, v_kph, a=0.0, standstill=False, lat=True, blinker=False, pressed=False):
  outs = []
  for _ in range(n):
    outs.append(g.update(k, v_kph * KPH, a, standstill, lat, blinker, pressed))
  return outs


def _stop(g, k=0.0):
  _run(g, 100, k, 0.0, standstill=True)


def test_default_on_and_switch(store):
  assert not store.exists() and S.stop_straight_enabled()
  S.set_stop_straight(False)
  assert store.read_text() == "0" and not S.stop_straight_enabled()
  S.set_stop_straight(True)
  assert S.stop_straight_enabled()


def test_off_passes_through():
  S.set_stop_straight(False)
  g = StopStraight()
  assert _run(g, 100, 0.011, 2.0, a=-0.5)[-1] == 0.011
  assert _run(g, 100, 0.02, 2.0, a=0.5)[-1] == 0.02


@pytest.mark.parametrize("v_kph,a", [(2.0, 0.0), (3.0, 0.3), (5.0, -0.1), (10.0, -1.0), (30.0, -2.0)])
def test_never_stopped_driving_is_untouched(v_kph, a):
  g = StopStraight()
  assert _run(g, 300, 0.011, v_kph, a=a)[-1] == 0.011


def test_braking_to_a_stop_straightens_at_the_rate_and_never_turns_further():
  g = StopStraight()
  _run(g, 50, 0.004, 20.0)
  outs = _run(g, 100, 0.012, 4.0, a=-0.5)            # the model swings further while we brake
  assert all(abs(o) <= 0.004 + 1e-12 for o in outs)
  assert outs[9] == pytest.approx(0.004 - 10 * S.STRAIGHT_RATE * DT)
  assert outs[-1] == 0.0
  assert _run(g, 1, -0.012, 3.0, a=-0.4)[-1] == 0.0  # the model flips side: still straight


def test_straightens_at_the_rate_even_when_the_model_jumps_to_straight():
  g = StopStraight()
  _run(g, 50, 0.004, 20.0)
  outs = _run(g, 100, 0.0, 4.0, a=-0.5)
  assert outs[0] == pytest.approx(0.004 - S.STRAIGHT_RATE * DT)
  assert outs[-1] == 0.0


@pytest.mark.parametrize("standstill,v_kph", [(True, 0.0), (False, 0.5)])
def test_stopped_is_straight(standstill, v_kph):
  g = StopStraight()
  assert _run(g, 300, -0.025, v_kph, standstill=standstill)[-1] == 0.0


def test_pull_away_is_capped_and_rate_limited():
  g = StopStraight()
  _stop(g)
  outs = _run(g, 300, -0.025, 3.0, a=0.6)            # the model asks ~100 deg
  steps = [abs(b - a) for a, b in zip([0.0] + outs[:-1], outs, strict=True)]
  assert max(steps) <= S.PULL_RATE * DT + 1e-12
  assert outs[-1] == pytest.approx(-S.PULL_CAP)
  assert g.pulling


def test_cap_opens_with_speed_and_ends_at_20():
  assert S.pull_cap(5.0) == S.PULL_CAP
  assert S.pull_cap(15.0) == pytest.approx((S.PULL_CAP + S.PULL_CAP_OPEN) / 2)
  g = StopStraight()
  _stop(g)
  _run(g, 100, 0.002, 12.0, a=0.5)
  _run(g, 100, 0.002, 25.0, a=0.5)
  assert not g.pulling
  assert _run(g, 1, 0.03, 25.0)[-1] == 0.03          # free again


def test_blinker_lifts_the_cap_but_keeps_a_rate():
  g = StopStraight()
  _stop(g)
  outs = _run(g, 200, 0.03, 3.0, a=0.5, blinker=True)
  steps = [b - a for a, b in zip([0.0] + outs[:-1], outs, strict=True)]
  assert max(steps) == pytest.approx(S.BLINKER_RATE * DT)
  assert outs[-1] == pytest.approx(0.03)


def test_crawl_after_a_stop_is_capped_and_braking_again_goes_straight():
  g = StopStraight()
  _stop(g)
  _run(g, 300, -0.02, 2.5, a=0.2)
  outs = _run(g, 200, -0.02, 2.0, a=-0.4)
  assert all(abs(o) <= S.PULL_CAP + 1e-12 for o in outs) and outs[-1] == 0.0


def test_lat_off_passes_the_car_curvature_and_reengages_from_the_wheel():
  g = StopStraight()
  _run(g, 50, 0.01, 20.0)
  _run(g, 100, 0.01, 3.0, a=-0.5)
  assert g.update(0.004, 0.0, 0.0, True, False) == 0.004      # lat off at the stop: the car's own curvature
  out = g.update(0.011, 0.0, 0.0, True, True)                  # back on: from the wheel, toward straight
  assert out == pytest.approx(0.004 - S.STRAIGHT_RATE * DT)


def test_driver_lets_go_mid_turn_no_yank():
  g = StopStraight()
  _stop(g)
  _run(g, 50, -0.01, 3.0, a=0.5)                               # pulling away, capped
  _run(g, 100, 0.05, 8.0, a=0.3, lat=False, pressed=True)      # the driver takes it, turns hard
  outs = _run(g, 20, 0.05, 9.0, a=0.3)                         # lets go, the model wants the turn too
  assert outs == [0.05] * 20                                   # no cap after the driver steered: the turn stays
  outs = _run(g, 20, 0.0, 9.0, a=0.3)                          # the turn ends: unwinds at BLINKER_RATE, not at once
  assert outs[0] == pytest.approx(0.05 - S.BLINKER_RATE * DT)


def test_driver_turn_is_forgotten_at_the_next_stop():
  g = StopStraight()
  _stop(g)
  _run(g, 50, 0.0, 3.0, a=0.5)
  _run(g, 10, 0.05, 8.0, a=0.3, lat=False, pressed=True)
  assert g.driver_turned
  _run(g, 1000, 0.0, 0.0, standstill=True)                     # wheel left at 0.05: straight at STRAIGHT_RATE
  assert g.out == 0.0 and not g.driver_turned
  _run(g, 300, -0.025, 3.0, a=0.6)
  assert g.out == pytest.approx(-S.PULL_CAP)


def test_lat_off_pull_up_to_speed_ends_the_rules():
  g = StopStraight()
  _stop(g)
  _run(g, 50, 0.01, 3.0, a=0.8, lat=False)
  assert g.pulling
  _run(g, 1, 0.01, 30.0, a=0.5, lat=False)
  assert not g.pulling
  assert _run(g, 1, 0.01, 30.0)[-1] == 0.01


def test_switch_reread():
  g = StopStraight()
  S.set_stop_straight(False)
  _run(g, S.PARAM_CHECK_FRAMES, 0.01, 0.0, standstill=True)
  assert not g.enabled
  assert g.update(0.01, 0.0, 0.0, True, True) == 0.01


def test_lat_dropping_by_itself_is_not_the_driver():
  g = StopStraight()
  _stop(g)
  _run(g, 30, -0.02, 1.5, a=0.5, lat=False)                    # lat off as the car leaves the stop, hands off
  assert not g.driver_turned
  outs = _run(g, 600, -0.025, 3.0, a=0.6)                      # from the wheel (-0.02) down to the cap, slowly
  assert outs[-1] == pytest.approx(-S.PULL_CAP)
  assert all(abs(b - a) <= S.PULL_RATE * DT + 1e-12 for a, b in zip(outs[:-1], outs[1:], strict=True))


def test_creep_to_the_stop_does_not_count_as_pulling_away():
  # 000000bc 07:33:54 18/12: 1.4-2 km/h, aEgo +0.08..+0.16 for 1.5 s before the stop
  g = StopStraight()
  _run(g, 50, 0.01, 20.0)
  _run(g, 300, -0.005, 3.0, a=-0.4)                           # braking: the wheel back to straight
  outs = _run(g, 150, -0.007, 1.5, a=0.15)
  assert g.holding and all(o == 0.0 for o in outs)


def test_pull_away_needs_0_2_s_of_real_acceleration():
  g = StopStraight()
  _stop(g)
  _run(g, int(S.PULL_S / DT) - 1, -0.02, 0.5, a=0.5)
  assert g.holding
  _run(g, 2, -0.02, 0.8, a=0.5)
  assert g.pulling
