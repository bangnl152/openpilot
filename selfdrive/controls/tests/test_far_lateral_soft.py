from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car.vinfast.values import infocan_half_width, mrr_half_width
import openpilot.selfdrive.controls.radard as radard
from openpilot.selfdrive.controls.radard import (
  FAR_LAT_SOFT_BODY_MARGIN, FAR_LAT_SOFT_MIN_TTC, get_path_lateral_offset, is_far_lateral_soft_candidate,
  soften_far_lateral_lead,
)

V_EGO = 10.0
PLATFORMS = ["VINFAST_VF8", "VINFAST_VF9", "VINFAST_VF6"]


@pytest.fixture(params=PLATFORMS)
def edge(request, monkeypatch):
  """Inner edge of the soft band [m] for one platform."""
  fp = request.param
  if fp == "VINFAST_VF6":
    monkeypatch.setattr(radard, "_infocan_platform", True)
    monkeypatch.setattr(radard, "_infocan_half", infocan_half_width(fp))
    return infocan_half_width(fp) + FAR_LAT_SOFT_BODY_MARGIN
  monkeypatch.setattr(radard, "_infocan_platform", False)
  monkeypatch.setattr(radard, "_mrr_half", mrr_half_width(fp))
  return mrr_half_width(fp) + FAR_LAT_SOFT_BODY_MARGIN


def _track(y_rel, yv_rel=0.0, d_rel=30.0, v_rel=-3.0):
  return SimpleNamespace(dRel=d_rel, yRel=y_rel, yvRel=yv_rel, vRel=v_rel, vLeadK=V_EGO + v_rel)


def _lead(d_rel=30.0, v_rel=-4.0):
  return {'status': True, 'radar': True, 'dRel': d_rel, 'vRel': v_rel, 'aLeadK': -1.0}


def test_curb_side_bike_riding_straight_soft_brakes(edge):
  # Radar yRel is +left, so a bike to the right reads negative.
  assert is_far_lateral_soft_candidate(_track(-(edge + 0.2)), V_EGO)


def test_inner_edge_is_the_mirror_half_width_plus_margin(edge):
  assert not is_far_lateral_soft_candidate(_track(-(edge - 0.01)), V_EGO)
  assert not is_far_lateral_soft_candidate(_track(-edge), V_EGO)
  assert is_far_lateral_soft_candidate(_track(-(edge + 0.01)), V_EGO)


@pytest.mark.parametrize("fp, infocan, edge_m", [
  ("VINFAST_VF8", False, 1.934 / 2 * 1.2 + 0.30),
  ("VINFAST_VF9", False, 2.254 / 2 * 1.2 + 0.30),
  ("VINFAST_VF6", True, 1.820 / 2 * 1.2 + 0.30),
])
def test_inner_edge_in_metres(monkeypatch, fp, infocan, edge_m):
  monkeypatch.setattr(radard, "_infocan_platform", infocan)
  monkeypatch.setattr(radard, "_infocan_half" if infocan else "_mrr_half",
                      infocan_half_width(fp) if infocan else mrr_half_width(fp))
  assert not is_far_lateral_soft_candidate(_track(-(edge_m - 0.005)), V_EGO)
  assert is_far_lateral_soft_candidate(_track(-(edge_m + 0.005)), V_EGO)


def test_left_side_slower_traffic_holding_its_line_is_not_kept(edge):
  assert not is_far_lateral_soft_candidate(_track(edge + 0.2), V_EGO)


def test_left_side_track_moving_toward_the_path_is_kept(edge):
  assert is_far_lateral_soft_candidate(_track(edge + 0.2, yv_rel=-0.5), V_EGO)


def test_oncoming_on_the_left_is_never_kept(edge):
  t = _track(edge + 0.2, yv_rel=-0.5, v_rel=-(V_EGO + 5.0))
  t.vLeadK = -5.0
  assert not is_far_lateral_soft_candidate(t, V_EGO)


def test_vf9_band_starts_wider_than_vf8(monkeypatch):
  monkeypatch.setattr(radard, "_infocan_platform", False)
  y = -(mrr_half_width("VINFAST_VF8") + FAR_LAT_SOFT_BODY_MARGIN + 0.05)
  monkeypatch.setattr(radard, "_mrr_half", mrr_half_width("VINFAST_VF8"))
  assert is_far_lateral_soft_candidate(_track(y), V_EGO)
  monkeypatch.setattr(radard, "_mrr_half", mrr_half_width("VINFAST_VF9"))
  assert not is_far_lateral_soft_candidate(_track(y), V_EGO)


def test_stopped_object_overlapping_the_body_keeps_its_closing_speed(monkeypatch):
  # 000003e5 seg 9 at 3837.4 s: VF8 at 7.11 m/s, a stopped object 0.72 m right of the path at 42.55 m.
  monkeypatch.setattr(radard, "_infocan_platform", False)
  monkeypatch.setattr(radard, "_mrr_half", mrr_half_width("VINFAST_VF8"))
  t = SimpleNamespace(dRel=42.55, yRel=-0.72, yvRel=-0.15, vRel=-6.95, vLeadK=0.16)
  assert not is_far_lateral_soft_candidate(t, 7.11)
  lead = _lead(42.55, -6.95)
  assert soften_far_lateral_lead(dict(lead), t, 7.11) == lead


def test_curb_side_on_a_right_bend_is_measured_from_the_path(edge):
  # modelV2 path y is +right: a 1 m right bend at 30 m is -1 m in the radar frame.
  path_x = np.array([0.0, 30.0, 60.0])
  path_y = np.array([0.0, 1.0, 2.0])
  pyo, _ = get_path_lateral_offset(30.0, path_x, path_y, v_ego=V_EGO)
  assert pyo == -1.0
  assert is_far_lateral_soft_candidate(_track(pyo - (edge + 0.2)), V_EGO, path_y_offset=pyo)
  # 0.4 m right of the car is 0.6 m left of the path.
  assert not is_far_lateral_soft_candidate(_track(-0.4), V_EGO, path_y_offset=pyo)


def test_soften_pulls_a_curb_side_lead_in_and_caps_its_closing(edge):
  t = _track(-(edge + 0.2), v_rel=-4.0)
  lead = _lead()
  out = soften_far_lateral_lead(dict(lead), t, V_EGO)
  assert out['dRel'] < 30.0
  assert out['vRel'] == -1.6
  assert out['aLeadK'] == -0.40

  left = soften_far_lateral_lead(dict(lead), _track(edge + 0.2, v_rel=-4.0), V_EGO)
  assert left == lead


def test_short_time_to_reach_is_not_softened(edge):
  d = 30.0
  y = -(edge + 0.2)
  short = _track(y, d_rel=d, v_rel=-d / (FAR_LAT_SOFT_MIN_TTC - 0.01))
  on = _track(y, d_rel=d, v_rel=-d / FAR_LAT_SOFT_MIN_TTC)
  long = _track(y, d_rel=d, v_rel=-d / (FAR_LAT_SOFT_MIN_TTC + 0.01))
  for t in (short, on, long):
    assert is_far_lateral_soft_candidate(t, V_EGO)

  lead = _lead(d, short.vRel)
  assert soften_far_lateral_lead(dict(lead), short, V_EGO) == lead
  for t in (on, long):
    out = soften_far_lateral_lead(_lead(d, t.vRel), t, V_EGO)
    assert out['vRel'] == -1.6
    assert out['dRel'] < d


def test_drel_pull_ramps_smoothly_past_inner_edge(edge):
  # C4-dev-3 00000027 seg 18: hovering across min_lat must not step dRel by 18% in one frame.
  near_edge = soften_far_lateral_lead(_lead(55.0, -4.0), _track(-(edge + 0.01), d_rel=55.0, v_rel=-4.0), V_EGO)
  deep = soften_far_lateral_lead(_lead(55.0, -4.0), _track(-(edge + 0.45), d_rel=55.0, v_rel=-4.0), V_EGO)
  assert 54.0 < near_edge['dRel'] < 55.0
  assert deep['dRel'] == pytest.approx(55.0 * (1.0 - radard.FAR_LAT_SOFT_DREL_PULL))


def test_curve_fusion_rejects_range_and_speed_conflict():
  # C4-dev-3 00000027 seg 32: slow side motorbike (46.3 m, 7.3 m/s) must not fuse with
  # faster in-lane car ahead on a left curve (58.1 m, 14.3 m/s) and steal modelProb=0.99.
  v_ego = 15.6
  path_x = np.array([0.0, 46.3, 60.0])
  path_y = np.array([0.0, -2.53, -4.60])  # left curve: modelV2 -y = +left in radar frame
  path_y_std = np.array([0.1, 0.37, 0.50])
  track = SimpleNamespace(
    dRel=46.3, yRel=1.92, vRel=-8.3, yvRel=0.0, vLeadK=7.3,
    measured=True, cnt=20, laneAssignment=radard.LANE_HOST,
    motionOrientation=radard.ORIENT_PRECEEDING, motionStatus=radard.MSTATUS_MOVING,
    identifier=127, _range_hist=[],
  )
  vision_lead = SimpleNamespace(
    prob=0.98, x=[58.1], xStd=[2.0], y=[-4.57], yStd=[1.0], v=[14.3], vStd=[1.0],
  )
  assert radard.match_vision_to_track(v_ego, vision_lead, {127: track},
                                      path_x=path_x, path_y=path_y, path_y_std=path_y_std, path_valid=True) is None
  # Same-vehicle match on the same curve (speed agrees even if depth differs) still fuses.
  same_car = SimpleNamespace(**{**track.__dict__, "dRel": 46.3, "yRel": 2.6, "vRel": -1.3, "vLeadK": 14.3})
  assert radard.match_vision_to_track(v_ego, vision_lead, {127: same_car},
                                      path_x=path_x, path_y=path_y, path_y_std=path_y_std, path_valid=True) is same_car
