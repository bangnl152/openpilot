#!/usr/bin/env python3
"""ISO 15622 brake shaping, against the highway brakes logged on a VF6 and a VF9."""
from types import SimpleNamespace

import numpy as np
import pytest

from cereal import log
from opendbc.car.vinfast.values import CAR
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.vf_brake_shaping import VfBrakeShaper, iso_brake_jerk, needed_decel
from openpilot.selfdrive.controls.tests.test_experimental_long import _planner
from openpilot.selfdrive.test.longitudinal_maneuvers.test_vf_late_brake import build_sm

Source = log.LongitudinalPlan.LongitudinalPlanSource
DT = 0.05
STANDARD = 1.45


def _lead(d_rel, v_rel, a_lead=0.0, status=True, prob=1.0):
  return SimpleNamespace(status=status, dRel=d_rel, vRel=v_rel, aLeadK=a_lead, modelProb=prob)


NO_LEAD = _lead(0.0, 0.0, status=False)


def _step(shaper, a, v_ego, lead, source=Source.lead0, vn_active=True, fcw=False):
  out = shaper.update(a, v_ego=v_ego, source=source, lead_one=lead, lead_two=lead, vn_active=vn_active,
                      t_follow=STANDARD, fcw=fcw, should_stop=False, dt=DT)
  shaper.commit(out)
  return out


def test_iso_jerk_limit_by_speed():
  assert iso_brake_jerk(30.0) == 2.5
  assert iso_brake_jerk(2.0) == 5.0
  assert iso_brake_jerk(12.5) == pytest.approx(3.75)


def test_doppler_spike_on_a_steady_range_builds_up_at_iso_jerk():
  # VF6 000003fd seg 77: 75 km/h, track at 62 m, vRel -15.9 for four frames, range moved 0.2 m.
  v = 75.5 * CV.KPH_TO_MS
  shaper = VfBrakeShaper()
  for _ in range(10):
    _step(shaper, 0.3, v, _lead(62.2, -0.4))
  outs = [_step(shaper, -3.5, v, _lead(62.0 - 0.05 * k, -15.9, -12.0)) for k in range(4)]
  assert min(outs) >= 0.3 - 4 * iso_brake_jerk(v) * DT - 1e-6
  assert min(outs) > -0.4


def test_closing_confirmed_by_range_passes_through():
  # The same 15.9 m/s, but the range really shrinks: brake at once.
  v = 75.5 * CV.KPH_TO_MS
  shaper = VfBrakeShaper()
  d = 50.0
  out = 0.0
  for _ in range(10):
    d -= 15.9 * DT
    out = _step(shaper, -3.5, v, _lead(d, -15.9))
  assert out == -3.5


def test_new_ghost_is_limited_but_a_confirmed_obstacle_is_not():
  # VF6 seg 51: one frame at 102 m closing 15.5 m/s, model probability 0.25.
  v = 33.3
  shaper = VfBrakeShaper()
  assert _step(shaper, -2.8, v, _lead(102.0, -15.5)) > -0.2
  # The same range shrinking at that rate for 0.15 s is a stopped car: enters soft urgent
  # (faster than ISO 2.5 m/s^3, bypasses comfort cap) and reaches -2.8 smoothly without a 1-frame slam.
  shaper = VfBrakeShaper()
  d, outs = 102.0, []
  for _ in range(12):
    d -= 15.5 * DT
    outs.append(_step(shaper, -2.8, v, _lead(d, -15.5)))
  assert outs[4] < -0.7
  assert outs[-1] == -2.8
  assert min(np.diff(outs)) / DT >= -BS.URGENT_JERK_MAX - 1e-6


@pytest.mark.parametrize("lead, fcw", [(_lead(12.0, -1.0), False), (_lead(60.0, -0.5), True)])
def test_close_lead_or_fcw_is_not_limited(lead, fcw):
  shaper = VfBrakeShaper()
  assert _step(shaper, -3.0, 25.0, lead, fcw=fcw) == -3.0


def test_cruise_brake_is_jerk_limited_and_model_brake_is_not():
  shaper = VfBrakeShaper()
  assert _step(shaper, -3.5, 18.0, NO_LEAD, source=Source.cruise) > -0.25
  shaper = VfBrakeShaper()
  assert _step(shaper, -3.0, 25.0, NO_LEAD, source=Source.e2e) == -3.0


@pytest.mark.parametrize("source, lead", [(Source.cruise, NO_LEAD), (Source.lead0, _lead(30.0, -2.0))])
def test_city_brakes_are_not_shaped(source, lead):
  # Highway only: under 40 km/h the planner's brake passes through untouched.
  shaper = VfBrakeShaper()
  assert _step(shaper, -3.0, 10.0, lead, source=source, vn_active=False) == -3.0


def test_release_is_not_limited():
  shaper = VfBrakeShaper()
  shaper.commit(-2.0)
  assert _step(shaper, 0.2, 30.0, NO_LEAD, source=Source.cruise) == 0.2


def test_far_lead_above_60_kph_is_approached_with_a_moderate_brake():
  # VF6 000003fd seg 70: 119 km/h, a 78 km/h car 117 m ahead, the MPC asked -2.6 to -3.2.
  v, d, closing = 118.7 * CV.KPH_TO_MS, 117.0, 11.1
  need = needed_decel(d, closing, 0.0, STANDARD * v + 6.0)
  shaper = VfBrakeShaper()
  shaper.commit(-1.5 * need)
  out = _step(shaper, -3.0, v, _lead(d, -closing))
  assert out == pytest.approx(-1.5 * need)
  assert -1.6 < out < -1.2
  # Below 60 km/h there is no legal gap to approach. The MPC plan stands.
  shaper = VfBrakeShaper()
  shaper.commit(-3.0)
  assert _step(shaper, -3.0, v, _lead(d, -closing), vn_active=False) == -3.0


def test_soft_urgent_ramps_without_one_frame_cliff_and_exits_smoothly():
  # C4-dev-3 00000027 seg 33 (75.5 kph, d=78.4 m, vRel=-14.1, TTC=5.6 s, need~1.35):
  # soft urgent must ramp smoothly instead of dropping -40 m/s^3 in 1 frame, and exiting
  # urgent back to the comfort cap must slew upward instead of snapping +27..+43 m/s^3.
  v = 75.5 * CV.KPH_TO_MS
  shaper = VfBrakeShaper()
  shaper.commit(-0.9)
  d, outs = 80.0, [-0.9]
  for _ in range(16):
    d -= 14.1 * DT
    outs.append(_step(shaper, -3.5, v, _lead(d, -14.1)))
  assert min(np.diff(outs)) / DT >= -BS.URGENT_JERK_MAX - 1e-6
  assert outs[-1] == -3.5
  # Now closing relaxes so urgent expires while MPC still asks -3.4: comfort cap eases up smoothly.
  rel = [outs[-1]]
  for _ in range(20):
    rel.append(_step(shaper, -3.4, v, _lead(65.0, -3.0)))
  assert max(np.diff(rel)) / DT <= BS.COMFORT_RELEASE_JERK + 1e-6
  assert rel[-1] > rel[0] + 1.0


def test_radar_vision_pingpong_and_far_vision_jitter_keep_range_confirmed():
  # C4-dev-3 00000027 seg 18 (8 m R<->V ping-pong) & seg 12 (5.6 m vision jitter at 80 m).
  shaper = VfBrakeShaper()
  d_r, d_v = 45.0, 53.0
  confirmed_flags = []
  for k in range(12):
    d_r -= 5.0 * DT
    d_v -= 5.0 * DT
    is_radar = (k % 2 == 0)
    lead = SimpleNamespace(status=True, dRel=d_r if is_radar else d_v, vRel=-5.0, aLeadK=0.0,
                           modelProb=0.95, radar=is_radar)
    _, confirmed, _ = shaper.closing(lead, DT)
    confirmed_flags.append(confirmed)
  assert any(confirmed_flags[4:])
  # Far vision jitter: 82.0 -> 76.4 m (5.6 m < 8% of 82 m) stays confirmed.
  shaper = VfBrakeShaper()
  for d in (84.0, 83.3, 82.6, 82.0, 76.4):
    _, confirmed, _ = shaper.closing(SimpleNamespace(status=True, dRel=d, vRel=-12.0, aLeadK=0.0,
                                                     modelProb=0.85, radar=False), DT)
  assert confirmed


def test_lead_inside_the_personality_gap_is_not_capped():
  # VF6 seg 46: a cut-in at 15 m, 105 km/h.
  shaper = VfBrakeShaper()
  shaper.commit(-2.5)
  assert _step(shaper, -2.5, 29.0, _lead(15.0, -0.5)) == -2.5


def test_braking_lead_keeps_its_decel():
  v, d = 30.0, 120.0
  assert needed_decel(d, 2.0, -3.0, STANDARD * v + 6.0) > 3.0
  shaper = VfBrakeShaper()
  shaper.commit(-3.0)
  out = 0.0
  for _ in range(6):
    d -= 2.0 * DT
    out = _step(shaper, -3.0, v, _lead(d, -2.0, a_lead=-3.0))
  assert out == -3.0


@pytest.mark.parametrize("prob, d_rel", [(0.0, 130.0), (0.3, 95.0)])
def test_unseen_far_lead_accel_is_not_trusted(prob, d_rel):
  # VF9 seg 144 (MRR, model 0.00, -5.2 m/s^2) and VF6 seg 70 (InfoCAN floor -1.0).
  v, closing = 31.5, 7.0
  shaper = VfBrakeShaper()
  shaper.commit(-1.0)
  out = 0.0
  for _ in range(6):
    d_rel -= closing * DT
    out = _step(shaper, -3.2, v, _lead(d_rel, -closing, a_lead=-5.0, prob=prob))
  assert out > -1.6


def _scene(v_ego, d_rel, v_lead, *, lead=True, a_lead=0.0):
  sm = build_sm(v_ego=v_ego, d_rel=d_rel, v_lead=v_lead, path_x=150.0, desired_a=0.2,
                lead_status=lead, e2e=True, v_cruise=120 * CV.KPH_TO_MS, personality=1)
  sm['radarState'].leadOne.aLeadK = a_lead
  sm['radarState'].leadTwo.status = False
  return sm


VINFAST = [str(car) for car in CAR]


@pytest.mark.parametrize("fingerprint", VINFAST)
def test_every_vinfast_gets_the_shaper(fingerprint):
  assert _planner(fingerprint).vf_brake is not None


def test_other_brands_are_unchanged():
  assert _planner("HONDA").vf_brake is None


@pytest.mark.parametrize("fingerprint", VINFAST)
def test_planner_seg77_doppler_spike_does_not_brake_the_open_road(fingerprint):
  v = 75.5 * CV.KPH_TO_MS
  planner = _planner(fingerprint, init_v=v)
  outs = []
  for _ in range(40):
    planner.update(_scene(v, 62.2, v - 0.4))
  for k in range(4):
    sm = _scene(v, 62.0 - 0.05 * k, v - 15.9, a_lead=-12.0)
    planner.update(sm)
    outs.append(planner.output_a_target)
  for _ in range(60):
    planner.update(_scene(v, 61.8, v - 0.5))
    outs.append(planner.output_a_target)
  assert min(outs) > -0.9
  assert outs[-1] > -0.1


@pytest.mark.parametrize("fingerprint", VINFAST)
def test_planner_far_slow_lead_closes_without_a_hard_brake(fingerprint):
  # Closed loop at 119 km/h onto a 78 km/h car 117 m ahead.
  v, v_lead, d = 118.7 * CV.KPH_TO_MS, 77.8 * CV.KPH_TO_MS, 117.0
  planner = _planner(fingerprint, init_v=v)
  a, outs, gaps = 0.0, [], []
  for _ in range(int(12 / DT)):
    planner.update(_scene(v, d, v_lead))
    target = float(planner.output_a_target)
    a += (target - a) * min(1.0, DT / 0.4)
    v = max(0.0, v + a * DT)
    d += (v_lead - v) * DT
    outs.append(target)
    gaps.append(d)
  assert min(outs) > -1.8
  assert min(gaps) > STANDARD * v_lead + 6.0
  assert np.min(np.diff(outs)) / DT >= -iso_brake_jerk(25.0) - 0.5


def _closed_loop(fingerprint, v_kph, d, v_lead_kph, seconds, spawn_t=0.0):
  v, v_lead = v_kph * CV.KPH_TO_MS, v_lead_kph * CV.KPH_TO_MS
  planner = _planner(fingerprint, init_v=v)
  a, x, lead_x, d_min = 0.0, 0.0, None, 1e9
  for k in range(int(seconds / DT)):
    if lead_x is None and k * DT >= spawn_t:
      lead_x = x + d
    if lead_x is not None:
      lead_x += v_lead * DT
    gap = lead_x - x if lead_x is not None else 200.0
    planner.update(_scene(v, gap, v_lead, lead=lead_x is not None))
    a += (float(planner.output_a_target) - a) * min(1.0, DT / 0.4)
    v = max(0.0, v + a * DT)
    x += v * DT
    if lead_x is not None:
      d_min = min(d_min, lead_x - x)
  return d_min


@pytest.mark.parametrize("fingerprint", VINFAST)
def test_stopped_car_ahead_at_90_kph_still_stops(fingerprint):
  # The jerk limit must not delay a brake the kinematics need: 120 m at 25 m/s needs 2.7 m/s^2.
  assert _closed_loop(fingerprint, 90, 120.0, 0, 15) > 4.0


@pytest.mark.parametrize("fingerprint", VINFAST)
def test_slow_cut_in_keeps_its_gap(fingerprint):
  # 100 km/h, a 70 km/h car cuts in at 40 m. The old planner bottomed out at 19 m.
  assert _closed_loop(fingerprint, 100, 40.0, 70, 15, spawn_t=1.0) > 17.0


# VF8 lead brake floor ----------------------------------------------------------------------------

import openpilot.selfdrive.controls.lib.vf_brake_shaping as BS  # noqa: E402


def _radar_lead(d_rel, v_rel, prob=1.0, radar=True):
  return SimpleNamespace(status=True, dRel=d_rel, vRel=v_rel, aLeadK=0.0, modelProb=prob, radar=radar)


def _floor_run(v_ego, d0, v_lead, *, a_plan=0.0, pers=1, frames=40, prob=1.0, radar=True, gain=None, stop_gap=7.0,
               source=Source.lead0):
  """Steady ego speed behind a radar lead whose range shrinks at the closing speed; returns the outputs."""
  shaper = VfBrakeShaper()
  g = BS.BRAKE_FLOOR_GAIN[pers] if gain is None else gain
  outs, d = [], d0
  for _ in range(frames):
    d -= (v_ego - v_lead) * DT
    out = shaper.update(a_plan, v_ego=v_ego, source=source, lead_one=_radar_lead(d, v_lead - v_ego, prob, radar),
                        lead_two=NO_LEAD, vn_active=False, t_follow=[1.25, 1.45, 1.75][pers], fcw=False,
                        should_stop=False, dt=DT, floor_gain=g, stop_gap=stop_gap)
    shaper.commit(out)
    outs.append(out)
  return outs, d


def _need(v_ego, d, v_lead, pers=1, stop_gap=7.0):
  margin = d - (stop_gap + BS.BRAKE_FLOOR_T_SCALE * [1.25, 1.45, 1.75][pers] * max(v_lead, 0.0))
  return (v_ego - v_lead) ** 2 / (2 * max(margin, BS.BRAKE_FLOOR_MIN_MARGIN))


@pytest.mark.parametrize("fingerprint,on", [("VINFAST_VF8", True), ("VINFAST_VF8_ECO", True),
                                            ("VINFAST_VF9", False), ("VINFAST_VF6", False),
                                            ("VINFAST_VF8_PLUS", False), ("VINFAST_VF5", False)])
def test_brake_floor_is_vf8_only(fingerprint, on):
  assert (BS.brake_floor_gain(1, fingerprint) is not None) is on


@pytest.mark.parametrize("pers,gain", [(log.LongitudinalPersonality.aggressive, 0.9),
                                       (log.LongitudinalPersonality.standard, 1.0),
                                       (log.LongitudinalPersonality.relaxed, 1.15)])
def test_brake_floor_gain_by_personality(pers, gain):
  assert BS.brake_floor_gain(pers, "VINFAST_VF8") == gain
  assert BS.brake_floor_gain(int(pers), "VINFAST_VF8") == gain


@pytest.mark.parametrize("pers", [0, 1, 2])
def test_stopped_car_ahead_gets_the_constant_decel_by_personality(pers):
  # 50 km/h, a stopped car 100 m out, the plan still coasting.
  v = 50 * CV.KPH_TO_MS
  outs, d = _floor_run(v, 100.0, 0.0, pers=pers, frames=12)
  assert outs[-1] == pytest.approx(-BS.BRAKE_FLOOR_GAIN[pers] * _need(v, d, 0.0, pers), abs=0.03)


def test_the_floor_never_softens_a_harder_plan():
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 60.0, 0.0, a_plan=-2.5)
  assert outs[-1] == pytest.approx(-2.5)


def test_the_floor_rises_on_the_jerk_limit_at_highway_speed():
  # e2e is not a shaped source: only the floor puts this brake on the jerk limit
  v = 90 * CV.KPH_TO_MS
  outs, _ = _floor_run(v, 150.0, 40 * CV.KPH_TO_MS, frames=60, source=Source.e2e)
  steps = np.diff([0.0] + outs)
  assert min(steps) >= -BS.shaped_brake_jerk(v) * DT - 1e-6
  assert outs[-1] < -BS.BRAKE_FLOOR_ONSET


MIN_CLOSING = (2 * BS.BRAKE_FLOOR_MIN_MARGIN * BS.BRAKE_FLOOR_ONSET) ** 0.5  # ~1.55 m/s with 4 m of room


@pytest.mark.parametrize("closing,on", [(MIN_CLOSING - 0.05, False), (MIN_CLOSING + 0.05, True)])
def test_a_close_lead_needs_more_than_a_crawl_of_closing(closing, on):
  # next to the gap the room is taken as BRAKE_FLOOR_MIN_MARGIN, so the onset sets the closing it takes
  v = 30 * CV.KPH_TO_MS
  keep = 7.0 + BS.BRAKE_FLOOR_T_SCALE * 1.45 * (v - closing)
  outs, _ = _floor_run(v, keep + 2.0 + closing * DT * 10, v - closing, frames=10)
  assert (outs[-1] < 0.0) is on


@pytest.mark.parametrize("v,on", [(BS.BRAKE_FLOOR_MIN_V - 0.05, False), (BS.BRAKE_FLOOR_MIN_V + 0.05, True)])
def test_floor_min_speed(v, on):
  outs, _ = _floor_run(v, 9.0 + v * DT * 10, 0.0, gain=10.0, frames=10)
  assert (outs[-1] < 0.0) is on


@pytest.mark.parametrize("v_lead,on", [(BS.BRAKE_FLOOR_MIN_VLEAD - 0.05, False), (BS.BRAKE_FLOOR_MIN_VLEAD + 0.05, True)])
def test_oncoming_cars_get_no_floor(v_lead, on):
  # 00000059/9 553.7 s: MRR put an oncoming car in the path on a bend
  outs, _ = _floor_run(35 * CV.KPH_TO_MS, 45.0, v_lead)
  assert (outs[-1] < 0.0) is on


@pytest.mark.parametrize("prob,on", [(BS.TRUST_MODEL_PROB, False), (BS.TRUST_MODEL_PROB + 0.01, True)])
def test_floor_needs_vision_on_the_radar_lead(prob, on):
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 60.0, 0.0, prob=prob)
  assert (outs[-1] < 0.0) is on


def test_vision_only_lead_gets_no_floor():
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 60.0, 0.0, radar=False)
  assert outs[-1] == 0.0


def test_floor_waits_for_the_range_to_confirm_the_closing():
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 60.0, 0.0, frames=2)
  assert outs[-1] == 0.0


@pytest.mark.parametrize("need,on", [(BS.BRAKE_FLOOR_ONSET - 0.02, False), (BS.BRAKE_FLOOR_ONSET + 0.02, True)])
def test_floor_onset(need, on):
  v, closing = 60 * CV.KPH_TO_MS, 4.0
  v_lead = v - closing
  margin = closing ** 2 / (2 * need)
  d_final = 7.0 + BS.BRAKE_FLOOR_T_SCALE * 1.45 * v_lead + margin
  frames = 20
  outs, d = _floor_run(v, d_final + closing * DT * frames, v_lead, frames=frames)
  assert (outs[-1] < 0.0) is on


def test_margin_is_held_open_next_to_the_gap():
  # 00000057/16 969.4 s: 0.5 m of margin and a 1.5 m/s closing asked -2.0 against a plan holding +0.7
  v, v_lead = 18.3 * CV.KPH_TO_MS, 12.8 * CV.KPH_TO_MS
  keep = 7.0 + BS.BRAKE_FLOOR_T_SCALE * 1.45 * v_lead
  outs, d = _floor_run(v, keep + 0.5 + (v - v_lead) * DT * 20, v_lead, a_plan=0.7, frames=20)
  assert outs[-1] == pytest.approx(0.7)


def test_no_floor_inside_the_gap():
  v = 15 * CV.KPH_TO_MS
  outs, d = _floor_run(v, 6.8 + v * DT * 10, 0.0, a_plan=0.2, frames=10)
  assert 0.0 < d < 7.0
  assert outs[-1] == pytest.approx(0.2)


def test_floor_is_capped():
  v = 70 * CV.KPH_TO_MS
  outs, d = _floor_run(v, 47.0 + v * DT * 30, 0.0, frames=30)
  assert _need(v, d, 0.0) > BS.BRAKE_FLOOR_MAX
  assert outs[-1] == pytest.approx(-BS.BRAKE_FLOOR_MAX)


def _vf8_stop(floor_on, pers=1, v_kph=50, d=80.0):
  saved = BS.BRAKE_FLOOR_FINGERPRINTS
  BS.BRAKE_FLOOR_FINGERPRINTS = saved if floor_on else set()
  try:
    v = v_kph * CV.KPH_TO_MS
    planner = _planner("VINFAST_VF8", init_v=v)
    a, x, outs, gaps = 0.0, 0.0, [], []
    for _ in range(int(40 / DT)):
      sm = build_sm(v_ego=v, d_rel=d - x, v_lead=0.0, path_x=150.0, desired_a=0.2, lead_status=True, e2e=True,
                    v_cruise=120 * CV.KPH_TO_MS, personality=pers)
      sm['radarState'].leadOne.radar = True
      sm['radarState'].leadTwo.status = False
      planner.update(sm)
      target = float(planner.output_a_target)
      a += (target - a) * min(1.0, DT / 0.4)
      v = max(0.0, v + a * DT)
      x += v * DT
      outs.append(target)
      gaps.append(d - x)
      if v < 0.05:
        break
    return outs, gaps
  finally:
    BS.BRAKE_FLOOR_FINGERPRINTS = saved


@pytest.mark.parametrize("pers", [0, 1, 2])
def test_planner_vf8_stop_behind_a_stopped_car_is_no_harder_and_keeps_its_gap(pers):
  outs_off, gaps_off = _vf8_stop(False, pers)
  outs_on, gaps_on = _vf8_stop(True, pers)
  assert min(outs_on) >= min(outs_off) - 0.05
  assert gaps_on[-1] >= min(gaps_off[-1], 5.0)
  assert min(gaps_on) > 4.0


def test_planner_vf9_has_no_floor():
  assert _planner("VINFAST_VF9").CP.carFingerprint not in BS.BRAKE_FLOOR_FINGERPRINTS


@pytest.mark.parametrize("a_plan", [0.7, 0.2, 1.5])
def test_floor_never_touches_an_accelerating_plan_when_it_does_not_apply(a_plan):
  # no closing at all: the floor must leave a positive plan alone
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 40.0, 50 * CV.KPH_TO_MS, a_plan=a_plan, frames=20)
  assert outs[-1] == pytest.approx(a_plan)
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 40.0, 0.0, a_plan=a_plan, frames=5, radar=False)
  assert outs[-1] == pytest.approx(a_plan)


@pytest.mark.parametrize("a_plan", [0.7, 0.2, 1.5])
def test_floor_never_touches_an_accelerating_plan_when_it_does_not_apply(a_plan):
  # no closing at all: the floor must leave a positive plan alone
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 40.0, 50 * CV.KPH_TO_MS, a_plan=a_plan, frames=20)
  assert outs[-1] == pytest.approx(a_plan)
  outs, _ = _floor_run(50 * CV.KPH_TO_MS, 40.0, 0.0, a_plan=a_plan, frames=5, radar=False)
  assert outs[-1] == pytest.approx(a_plan)



@pytest.mark.parametrize("d,on", [(17.3, True), (20.5, True), (12.0, False)])
def test_floor_gap_behind_a_moving_car(d, on):
  # 50 km/h onto a 30 km/h car: the floor works up to 7 m + 0.7 x 1.45 s x 8.3 m/s = 15.5 m out
  v, v_lead = 50 * CV.KPH_TO_MS, 30 * CV.KPH_TO_MS
  outs, d_end = _floor_run(v, d + (v - v_lead) * DT * 6, v_lead, frames=6)
  assert abs(d_end - d) < 0.05
  assert (outs[-1] < 0.0) is on


def test_closing_rate_does_not_slam_on_far_lead_step():
  # Thanhtai VF8 seg 13: 94 km/h, radar locks onto a slower car 93 m ahead (TTC 7.1 s, need ~1.05).
  # closing_rate jumps to ~35 m/s^2 from the track transition, but beyond 2.5 s headway it must not
  # escalate to URGENT_JERK_MAX (18 m/s^3).
  v = 94.3 * CV.KPH_TO_MS
  shaper = VfBrakeShaper()
  d = 100.5
  outs = [0.0]
  for k in range(16):
    cl = 1.2 if k < 6 else (5.2 if k < 10 else 13.2)
    d -= cl * DT
    outs.append(_step(shaper, -2.5, v, _lead(d, -cl)))
  worst_jerk = min(np.diff(outs)) / DT
  assert worst_jerk >= -8.5
  assert outs[-1] < -1.0


def test_closing_rate_escalates_on_close_lead_without_max_slam():
  # 90 km/h, lead 45 m ahead (inside 2.5 s headway) brakes hard so range-confirmed closing grows:
  # closing_rate must lift jerk above ISO 2.5 m/s^3, yet cap rate-only urgency at URGENT_CLOSING_RATE_NEED_MAX.
  v = 90.0 * CV.KPH_TO_MS
  shaper = VfBrakeShaper()
  d = 46.0
  cl = 1.0
  outs = [0.0]
  for k in range(20):
    if k >= 6:
      cl = min(8.0, cl + 8.0 * DT)
    d -= cl * DT
    outs.append(_step(shaper, -3.5, v, _lead(d, -cl)))
  worst_jerk = min(np.diff(outs)) / DT
  max_rate_jerk = BS.urgent_brake_jerk(BS.URGENT_CLOSING_RATE_NEED_MAX)
  assert worst_jerk < -iso_brake_jerk(v) - 1.0
  assert worst_jerk >= -max_rate_jerk - 1e-6

