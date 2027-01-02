#!/usr/bin/env python3
"""Steady follow (hold the pedal, lift early, keep braking through a lead dropout)."""
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.controls.lib import vf_steady_follow as sf
from openpilot.selfdrive.controls.lib.vf_steady_follow import VfSteadyFollow, ls_slope, open_road, set_speed_brake_floor

DT = 0.05
V = 15.0                    # 54 km/h
D_DES = 1.6 * V + 6.0       # 30 m


def lead(d, v_rel=0.0, a_lead=0.0, radar=True, status=True):
  return SimpleNamespace(status=status, dRel=d, vRel=v_rel, aLeadK=a_lead, radar=radar)


def step(m, a, d, v_rel=0.0, **kw):
  args = dict(v_ego=V, lead=lead(d, v_rel), d_des=D_DES, fcw=False, should_stop=False, standstill=False)
  args.update(kw)
  return m.update(a, **args)


def test_ls_slope():
  t = np.arange(20) * DT
  assert abs(ls_slope(t, 30.0 - 0.3 * t) + 0.3) < 1e-9


def test_deadband_fill_uses_drel_slope():
  m = VfSteadyFollow(DT)
  d = 30.0
  for _ in range(60):                       # radar says 0, the gap closes at 0.3 m/s
    d -= 0.3 * DT
    step(m, 0.0, round(d / 0.05) * 0.05)
  assert -0.4 < m.vrel < -0.2


def test_deadband_fill_is_clipped():
  m = VfSteadyFollow(DT)
  d = 30.0
  for _ in range(60):                       # gap closes at 2 m/s but radar reads 0 (glitch)
    d -= 2.0 * DT
    step(m, 0.0, d)
  assert m.vrel >= -sf.RADAR_DEADBAND - 1e-6


def test_vision_lead_keeps_its_vrel():
  m = VfSteadyFollow(DT)
  for _ in range(40):
    m.update(0.0, v_ego=V, lead=lead(30.0, 0.0, radar=False), d_des=D_DES, fcw=False, should_stop=False, standstill=False)
  assert abs(m.vrel) < 1e-6


def test_hold_ignores_small_swings():
  m = VfSteadyFollow(DT)
  out = []
  for i in range(400):                      # plan swings ±0.3 with a 15 s period; lead at our speed
    a = 0.3 * np.sin(2 * np.pi * i * DT / 15.0)
    out.append(step(m, a, D_DES))
  assert np.max(np.abs(out[40:])) <= 0.05
  assert m.state == 'hold'


def test_never_more_throttle_than_plan():
  m = VfSteadyFollow(DT)
  d = D_DES
  for _ in range(200):                      # lead pulls away at 1 m/s, plan only asks +0.2
    d += 1.0 * DT
    out = step(m, 0.2, d, v_rel=1.0)
    assert out <= 0.2 + 1e-6
  for i in range(100):                      # plan brakes: throttle fades out within 1 s
    out = step(m, -0.2, d, v_rel=1.0)
    if i >= 20:
      assert out <= 0.02
    if i >= 60:
      assert out <= 1e-3


def test_lift_floor_keeps_min_gap():
  m = VfSteadyFollow(DT)
  d, v_rel = D_DES * 1.2, -1.0              # lead 3.6 km/h slower, a bit behind the desired gap
  d_min = max(sf.MIN_GAP_FRAC * D_DES, sf.MIN_GAP_T * V + sf.MIN_GAP_M)
  a_req = v_rel ** 2 / (2 * (d - d_min))
  for _ in range(100):
    out = step(m, -1.0, d, v_rel=v_rel)
  assert out <= -sf.FLOOR_MARGIN * a_req + 1e-6 or out <= sf.LIFT_FLOOR + 1e-6
  assert out >= -1.0 - 1e-6


def test_danger_passes_brake_at_once():
  for kw, d, v_rel in [
    (dict(fcw=True), D_DES, 0.0),
    (dict(should_stop=True), D_DES, 0.0),
    (dict(), 15.0, 0.0),                    # under the minimum gap
    (dict(), D_DES, -6.0),                  # closing hard
  ]:
    m = VfSteadyFollow(DT)
    for _ in range(40):
      step(m, 0.0, D_DES)
    assert step(m, -2.0, d, v_rel=v_rel, **kw) == -2.0


def test_braking_lead_passes():
  m = VfSteadyFollow(DT)
  for _ in range(40):
    step(m, 0.0, D_DES)
  out = m.update(-1.5, v_ego=V, lead=lead(D_DES, 0.0, a_lead=-1.0), d_des=D_DES, fcw=False, should_stop=False, standstill=False)
  assert out == -1.5


def test_dropout_holds_brake():
  m = VfSteadyFollow(DT)
  d = 45.0
  for _ in range(40):                       # braking for a much slower lead
    d -= 3.0 * DT
    step(m, -1.5, d, v_rel=-3.0)
  out = []
  for _ in range(40):                       # lead gone for 2 s, plan releases to -1.1
    out.append(m.update(-1.1, v_ego=V, lead=lead(0.0, status=False), d_des=D_DES, fcw=False,
                        should_stop=False, standstill=False))
  flat = int(sf.DROPOUT_FLAT_S / DT)
  assert np.allclose(out[:flat - 1], -1.5)
  assert np.all(np.diff(out) <= sf.DROPOUT_RELEASE * DT + 1e-6)
  assert out[-1] > -1.5                     # after the hold the plan gets through


def test_closing_brake_releases_slowly():
  m = VfSteadyFollow(DT)
  d = 40.0
  for _ in range(20):
    d -= 5.0 * DT
    step(m, -1.5, d, v_rel=-5.0)
  out = []
  for _ in range(20):                       # plan dips to -1.1 for 1 s while still closing fast
    d -= 5.0 * DT
    out.append(step(m, -1.1, d, v_rel=-5.0))
  assert np.all(np.diff([-1.5] + out) <= sf.CLOSING_RELEASE * DT + 1e-6)
  assert step(m, -2.0, d - 0.25, v_rel=-5.0) == -2.0   # more brake still goes out at once


def test_no_lead_brake_goes_out_at_once():
  m = VfSteadyFollow(DT)
  for _ in range(40):
    m.update(0.2, v_ego=V, lead=lead(0.0, status=False), d_des=D_DES, fcw=False, should_stop=False, standstill=False)
  assert m.update(-1.0, v_ego=V, lead=lead(0.0, status=False), d_des=D_DES, fcw=False,
                  should_stop=False, standstill=False) == -1.0


def test_slow_speed_is_left_alone():
  m = VfSteadyFollow(DT)
  for a in (0.5, -0.5, 0.3):
    assert m.update(a, v_ego=3.0, lead=lead(8.0), d_des=10.0, fcw=False, should_stop=False, standstill=False) == a


def test_curve_red_light_and_model_brake_left_to_plan():
  for kw in (dict(steer_deg=30.0), dict(red_light=True), dict(model_accel=-0.5)):
    m = VfSteadyFollow(DT)
    out = [step(m, -0.5, D_DES, **kw) for _ in range(60)]
    assert out[-1] == -0.5


def test_open_road():
  no_lead = lead(0.0, status=False)
  v_set = 60 / 3.6
  assert open_road(53 / 3.6, v_set, no_lead, 2.0, False)
  assert not open_road(53 / 3.6, v_set, no_lead, 2.0, True)          # red light
  assert not open_road(53 / 3.6, v_set, no_lead, 25.0, False)        # curve
  assert not open_road(30 / 3.6, v_set, no_lead, 2.0, False)         # too slow
  assert not open_road(59.5 / 3.6, v_set, no_lead, 2.0, False)       # at the set speed
  assert not open_road(53 / 3.6, v_set, lead(40.0), 2.0, False)      # lead in reach
  assert open_road(53 / 3.6, v_set, lead(80.0), 2.0, False)          # lead far away


def gap(m, d, v_rel=0.0, **kw):
  args = dict(v_ego=V, lead=lead(d, v_rel), d_des=D_DES, steer_deg=0.0, red_light=False,
              should_stop=False, model_accel=0.0)
  args.update(kw)
  return m.update_gap_close(**args)


def test_gap_close_hysteresis():
  m = VfSteadyFollow(DT)
  assert not gap(m, D_DES * 1.10)              # inside the band: the model keeps the pedal
  assert gap(m, D_DES * 1.30)                  # 12/12 drive: +33 % -> MPC closes it
  assert gap(m, D_DES * 1.02)                  # stays on while closing in
  assert not gap(m, D_DES * 0.90)              # shorter than the desired gap: back to min(e2e, mpc)
  assert not gap(m, D_DES * 1.10)


def test_gap_close_off_conditions():
  for kw in (dict(red_light=True), dict(should_stop=True), dict(steer_deg=30.0), dict(model_accel=-0.3)):
    m = VfSteadyFollow(DT)
    assert not gap(m, D_DES * 1.5, **kw)
  m = VfSteadyFollow(DT)
  assert not gap(m, D_DES * 1.5, v_rel=-1.0)   # closing already: not entering
  m = VfSteadyFollow(DT)
  assert not m.update_gap_close(v_ego=V, lead=lead(D_DES * 1.5, radar=False), d_des=D_DES, steer_deg=0.0,
                                red_light=False, should_stop=False, model_accel=0.0)  # vision-only lead
  m = VfSteadyFollow(DT)
  assert not gap(m, D_DES * 1.5, v_ego=5.0)    # slow
  m = VfSteadyFollow(DT)
  assert gap(m, D_DES * 1.5)
  assert not gap(m, D_DES * 1.5, vn_follow_m=D_DES * 2)   # inside the legal gap


def test_set_speed_brake_floor():
  no_lead = lead(0.0, status=False)
  kw = dict(v_ego=65 / 3.6, v_set=50 / 3.6, v_cruise=50 / 3.6, cruise_source=True, lead=no_lead,
            fcw=False, should_stop=False, red_light=False)
  assert set_speed_brake_floor(-1.0, **kw) == sf.SET_SPEED_BRAKE        # 12/12: 65 -> 50 braked -1.0
  assert set_speed_brake_floor(-0.3, **kw) == -0.3
  for k, v in (('cruise_source', False), ('fcw', True), ('should_stop', True), ('red_light', True),
               ('v_cruise', 40 / 3.6), ('lead', lead(30.0)), ('v_ego', 50.2 / 3.6)):
    assert set_speed_brake_floor(-1.0, **{**kw, k: v}) == -1.0
