#!/usr/bin/env python3
"""Smooth Thông tư 38/2024 following-distance curve and split T_comfort / T_danger in MPC."""
from types import SimpleNamespace

import numpy as np
import pytest

from cereal import log
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import (
  LEAD_DANGER_FACTOR,
  STOP_DISTANCE,
  T_IDXS,
  LongitudinalMpc,
  get_T_FOLLOW,
  get_lead_danger_factor,
  get_safe_obstacle_distance,
)
from openpilot.selfdrive.controls.lib.vn_follow import (
  effective_t_follow,
  vn_legal_follow_m,
  vn_min_follow_m,
)
from openpilot.selfdrive.controls.tests.test_experimental_long import _planner
from openpilot.selfdrive.test.longitudinal_maneuvers.test_vf_late_brake import build_sm

DT = 0.05


def _radar_state(d_rel, v_lead, a_lead=0.0, status=True):
  lead_one = SimpleNamespace(status=status, dRel=d_rel, vLead=v_lead, aLeadK=a_lead, aLeadTau=1.5, modelProb=0.95)
  lead_two = SimpleNamespace(status=False, dRel=0.0, vLead=0.0, aLeadK=0.0, aLeadTau=1.5, modelProb=0.0)
  return SimpleNamespace(leadOne=lead_one, leadTwo=lead_two)


def test_vn_follow_hits_legal_anchors_and_is_none_below_ramp():
  assert vn_legal_follow_m(0.0) is None
  assert vn_legal_follow_m(54.0) is None
  assert vn_legal_follow_m(55.0) == pytest.approx(25.0)
  assert vn_legal_follow_m(60.0) == pytest.approx(35.0)
  assert vn_legal_follow_m(80.0) == pytest.approx(55.0)
  assert vn_legal_follow_m(100.0) == pytest.approx(70.0)
  assert vn_legal_follow_m(120.0) == pytest.approx(100.0)
  assert vn_legal_follow_m(130.0) == pytest.approx(100.0)


@pytest.mark.parametrize("personality", [
  log.LongitudinalPersonality.aggressive,
  log.LongitudinalPersonality.standard,
  log.LongitudinalPersonality.relaxed,
])
def test_effective_t_follow_is_continuous_across_all_speeds(personality):
  t_pers = get_T_FOLLOW(personality)
  speeds_kph = np.linspace(0.0, 130.0, 1301)  # 0.1 km/h grid
  t_vals = []
  prev_gap = None
  for v_kph in speeds_kph:
    v_ms = float(v_kph) * CV.KPH_TO_MS
    prev_gap = vn_min_follow_m(v_ms, prev_gap)
    t_vals.append(effective_t_follow(v_ms, t_pers, prev_gap))
  # No step jump at 55 / 60 / 80 / 100 / 120 km/h (old stepped table jumped +1.2 s at 60.1 & 100.1).
  max_step = float(np.max(np.abs(np.diff(t_vals))))
  assert max_step < 0.02
  # Always >= personality T_FOLLOW.
  assert min(t_vals) == pytest.approx(t_pers)


def test_lead_danger_factor_matches_exact_t_danger_boundary():
  v = np.array([0.0, 10.0, 20.0, 33.3])
  t_follow, t_danger = 2.82, 1.45
  df = get_lead_danger_factor(v, t_follow, t_danger)
  lhs = df * get_safe_obstacle_distance(v, t_follow)
  rhs = LEAD_DANGER_FACTOR * get_safe_obstacle_distance(v, t_danger)
  assert lhs == pytest.approx(rhs)
  # Stock behavior when t_danger is None or >= t_follow.
  assert get_lead_danger_factor(v, 1.45, None) == LEAD_DANGER_FACTOR
  assert get_lead_danger_factor(v, 1.45, 1.45) == LEAD_DANGER_FACTOR
  assert get_lead_danger_factor(v, 1.45, 1.75) == LEAD_DANGER_FACTOR


def _sim_mpc(v0_kph, d0, v_lead_kph, t_follow, t_danger=None, seconds=12.0, v_cruise_kph=120.0):
  mpc = LongitudinalMpc()
  v, v_lead, d = v0_kph * CV.KPH_TO_MS, v_lead_kph * CV.KPH_TO_MS, d0
  a = 0.0
  a_targets, gaps = [], []
  for _ in range(int(seconds / DT)):
    mpc.set_weights(True)
    mpc.set_cur_state(v, a)
    mpc.update(_radar_state(d, v_lead), v_cruise_kph * CV.KPH_TO_MS, t_follow=t_follow, t_danger=t_danger)
    a_cmd = float(np.interp(0.55, T_IDXS, mpc.a_solution))
    a += (a_cmd - a) * min(1.0, DT / 0.4)
    v = max(0.0, v + a * DT)
    d += (v_lead - v) * DT
    a_targets.append(a_cmd)
    gaps.append(d)
  jerks = np.diff(a_targets) / DT
  return min(a_targets), float(np.min(jerks)), min(gaps), gaps[-1]


def test_split_t_danger_removes_far_lead_and_cutin_mpc_slam():
  # Far slow lead (VF6 seg 70): 119 -> 78 km/h @ 117 m.
  old_a, old_j, _, _ = _sim_mpc(118.7, 117.0, 77.8, t_follow=2.82, t_danger=None)
  new_a, new_j, new_min_d, _ = _sim_mpc(118.7, 117.0, 77.8, t_follow=2.82, t_danger=1.45)
  assert new_j > old_j + 2.0
  assert new_j > -2.5
  assert new_a >= old_a
  assert new_min_d > 1.45 * (77.8 * CV.KPH_TO_MS) + STOP_DISTANCE

  # Highway cut-in: 100 -> 70 km/h @ 40 m.
  cut_old_a, cut_old_j, _, _ = _sim_mpc(100.0, 40.0, 70.0, t_follow=2.30, t_danger=None)
  cut_new_a, cut_new_j, cut_min_d, _ = _sim_mpc(100.0, 40.0, 70.0, t_follow=2.30, t_danger=1.45)
  assert cut_new_a > cut_old_a + 0.3
  assert cut_new_j > cut_old_j + 1.5
  assert cut_min_d > 20.0

  # Stopped car ahead at 90 km/h @ 120 m still stops safely.
  _, _, stop_min_d, _ = _sim_mpc(90.0, 120.0, 0.0, t_follow=2.26, t_danger=1.45, seconds=15.0)
  assert stop_min_d > 4.5


@pytest.mark.parametrize("v_kph,expected_gap", [(60.0, 35.0), (80.0, 55.0), (100.0, 70.0), (120.0, 100.0)])
def test_mpc_settles_at_vn_legal_gap_with_split_danger(v_kph, expected_gap):
  v_ms = v_kph * CV.KPH_TO_MS
  t_follow = effective_t_follow(v_ms, 1.45, vn_legal_follow_m(v_kph))
  _, _, _, end_d = _sim_mpc(v_kph, expected_gap + 15.0, v_kph, t_follow=t_follow, t_danger=1.45,
                            seconds=35.0, v_cruise_kph=v_kph + 20.0)
  assert end_d == pytest.approx(expected_gap, abs=2.5)


def _planner_params_at_100(fingerprint):
  v_ms = 100.0 * CV.KPH_TO_MS
  sm = build_sm(v_ego=v_ms, d_rel=80.0, v_lead=v_ms, path_x=150.0, desired_a=0.0,
                lead_status=True, e2e=False, v_cruise=120.0 * CV.KPH_TO_MS, personality=1)
  planner = _planner(fingerprint, init_v=v_ms)
  planner.update(sm)
  return v_ms, float(planner.mpc.params[0, 4]), float(planner.mpc.params[0, 5]), planner


def test_vinfast_planner_uses_the_personality_gap():
  # bang-vf9-c4: the VN legal floor is off (no switch); VinFast gets the same gap as any car
  for fingerprint in ("VINFAST_VF9", "VINFAST_VF6", "HONDA"):
    _, t_follow, danger, planner = _planner_params_at_100(fingerprint)
    assert t_follow == pytest.approx(1.45)
    assert danger == pytest.approx(LEAD_DANGER_FACTOR)
    assert planner.vn_follow_m is None


def test_planner_splits_danger_factor_for_vinfast_only_when_the_floor_is_restored(monkeypatch):
  from openpilot.selfdrive.controls.lib import longitudinal_planner
  monkeypatch.setattr(longitudinal_planner, "VN_LEGAL_FOLLOW", True)
  v_ms, t_follow, danger, _ = _planner_params_at_100("VINFAST_VF6")
  assert t_follow == pytest.approx((70.0 - STOP_DISTANCE) / v_ms, abs=0.02)
  assert danger < LEAD_DANGER_FACTOR - 0.05

  _, t_follow, danger, _ = _planner_params_at_100("HONDA")
  assert t_follow == pytest.approx(1.45)
  assert danger == pytest.approx(LEAD_DANGER_FACTOR)
