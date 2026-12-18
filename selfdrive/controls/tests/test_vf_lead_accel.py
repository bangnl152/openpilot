#!/usr/bin/env python3
"""vf_lead_accel: a radar aLeadK spike the camera does not see is held to the camera's view."""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.controls.lib import vf_lead_accel as la
from openpilot.selfdrive.controls.lib.vf_lead_accel import RadarStateView, VfLeadAccel, soften_lead_accel

KPH = 1 / 3.6


def radar_lead(d=34.5, v_lead=31.2 * KPH, a=-4.86, status=True, radar=True):
  return SimpleNamespace(status=status, radar=radar, dRel=d, vLead=v_lead, aLeadK=a, vRel=0.0, yRel=0.0)


def cam_lead(x=35.7, a=-0.90, prob=1.0):
  return SimpleNamespace(prob=prob, x=[x] * 6, v=[9.0] * 6, a=[a] * 6)


V_EGO = 53.0 * KPH


def test_the_0653_spike_is_held_to_the_camera():
  # route 000000bc 18/12 06:53:01.6 (VN): radar -4.86 at 34.5 m, the camera sees the same car at -0.90
  assert soften_lead_accel(radar_lead(), cam_lead(), V_EGO, False, 0.0) == pytest.approx(-0.90 - la.MARGIN)


def test_camera_braking_hard_too_keeps_the_radar():
  assert soften_lead_accel(radar_lead(a=-3.0), cam_lead(a=-2.5), V_EGO, False, 0.0) == pytest.approx(-3.0)


def test_never_brakes_harder_and_never_adds_throttle():
  rng = np.random.default_rng(0)
  for _ in range(2000):
    a_k = rng.uniform(-8.0, 3.0)
    a_cam = rng.uniform(-6.0, 3.0)
    out = soften_lead_accel(radar_lead(a=a_k), cam_lead(a=a_cam), V_EGO, False, rng.uniform(-8.0, 3.0))
    assert out >= a_k - 1e-9                     # only ever less brake than the radar
    assert out <= max(a_k, 0.0) + 1e-9           # never more accel than the radar (a pulling-away lead stays as is)
    if a_k < 0.0:
      assert out <= 0.0


@pytest.mark.parametrize("case", [
  dict(fcw=True),                                 # FCW: the radar as it is
  dict(lead=radar_lead(d=12.0)),                  # close
  dict(lead=radar_lead(d=20.0, v_lead=5.0)),      # closing 9.7 m/s at 20 m: TTC 2.1 s
  dict(cam=cam_lead(prob=0.6)),                   # the camera is not sure
  dict(cam=cam_lead(x=50.0)),                     # the camera sees another car
  dict(cam=None),                                 # no camera lead
  dict(lead=radar_lead(radar=False)),             # a vision lead: aLeadK is the camera's already
  dict(lead=radar_lead(status=False)),
])
def test_left_alone(case):
  lead = case.get('lead', radar_lead())
  cam = case.get('cam', cam_lead()) if 'cam' in case else cam_lead()
  assert soften_lead_accel(lead, cam, V_EGO, case.get('fcw', False), 0.0) == pytest.approx(lead.aLeadK)


def test_ttc_edge():
  # closing 9.7 m/s: 30 m is TTC 3.1 s (held to the camera), 28 m is 2.9 s (the radar as it is)
  cam = cam_lead(x=30.0)
  assert soften_lead_accel(radar_lead(d=30.0, v_lead=5.0), cam, V_EGO, False, 0.0) == pytest.approx(-0.90 - la.MARGIN)
  cam = cam_lead(x=28.0)
  assert soften_lead_accel(radar_lead(d=28.0, v_lead=5.0), cam, V_EGO, False, 0.0) == pytest.approx(-4.86)


def test_bad_camera_data_keeps_the_radar():
  bad = SimpleNamespace(prob=1.0, x=[], v=[], a=[])
  assert soften_lead_accel(radar_lead(), bad, V_EGO, False, 0.0) == pytest.approx(-4.86)
  assert soften_lead_accel(radar_lead(), SimpleNamespace(), V_EGO, False, 0.0) == pytest.approx(-4.86)


def test_radar_state_view_only_changes_lead_one_accel():
  lead_two = radar_lead(d=60.0, a=-1.0)
  rs = SimpleNamespace(leadOne=radar_lead(), leadTwo=lead_two, mdMonoTime=7)
  view = RadarStateView(rs, -2.0)
  assert view.leadOne.aLeadK == -2.0
  assert view.leadOne.dRel == rs.leadOne.dRel and view.leadOne.vLead == rs.leadOne.vLead
  assert view.leadOne.status and view.leadOne.radar
  assert view.leadTwo is lead_two and view.mdMonoTime == 7
  assert rs.leadOne.aLeadK == -4.86            # the published message is untouched


def test_radar_speed_still_falling_keeps_the_radar():
  # a real hard brake: vLead keeps falling at -6 even if the camera lags at -2.4
  assert soften_lead_accel(radar_lead(a=-6.0), cam_lead(a=-2.4), V_EGO, False, -6.0) == pytest.approx(-6.0)
  # the milder of camera and slope does not decide: both must be milder
  assert soften_lead_accel(radar_lead(a=-5.0), cam_lead(a=-0.9), V_EGO, False, -4.5) == pytest.approx(-5.0)


def test_no_slope_yet_keeps_the_radar():
  assert soften_lead_accel(radar_lead(), cam_lead(), V_EGO, False, None) == pytest.approx(-4.86)
  assert soften_lead_accel(radar_lead(), cam_lead(), V_EGO, False, float('nan')) == pytest.approx(-4.86)


def _feed(m, vleads, d=34.0, a=-4.86, cam=None, dt=0.05):
  out = None
  for i, v in enumerate(vleads):
    out = m.update(radar_lead(d=d - 0.1 * i, v_lead=v, a=a), cam or cam_lead(x=d), V_EGO, False)
  return out


def test_tracker_holds_after_the_catch_up_jump():
  # 06:53: vLead jumps 46 -> 31 km/h in 0.6 s then sits at 29-31; aLeadK stays at -4.9
  m = VfLeadAccel(0.05)
  jump = list(np.linspace(46, 31, 12) * KPH)
  assert _feed(m, jump) == pytest.approx(-4.86)          # during the jump the slope says brake: radar as is
  flat = [30.4 * KPH, 29.4 * KPH, 30.0 * KPH, 29.6 * KPH, 30.1 * KPH, 29.8 * KPH, 30.0 * KPH, 29.9 * KPH, 30.0 * KPH]
  assert _feed(m, flat) == pytest.approx(-0.90 - la.MARGIN)


def test_tracker_real_brake_is_never_softened():
  m = VfLeadAccel(0.05)
  v = 50 * KPH
  for _ in range(40):                                    # 2 s at -6 with a camera at -2.4
    v -= 6.0 * 0.05
    out = m.update(radar_lead(d=30.0, v_lead=max(v, 0.0), a=-6.0), cam_lead(x=30.0, a=-2.4), 40 * KPH, False)
    assert out == pytest.approx(-6.0)


def test_tracker_starts_again_on_a_new_lead_and_on_a_vision_lead():
  m = VfLeadAccel(0.05)
  _feed(m, [30 * KPH] * 10)
  assert m.slope() is not None
  m.update(radar_lead(d=60.0), cam_lead(x=60.0), V_EGO, False)         # another car: 26 m further
  assert m.slope() is None
  _feed(m, [30 * KPH] * 10, d=60.0)
  m.update(radar_lead(radar=False), cam_lead(), V_EGO, False)
  assert m.slope() is None and len(m.hist) == 0
