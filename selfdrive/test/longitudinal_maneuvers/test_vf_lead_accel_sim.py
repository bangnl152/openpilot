#!/usr/bin/env python3
"""Closed loop through the real planner, MPC, LongControl and the limo stop, behind a moving lead.

Checks the two 18/12 fixes (vf_lead_accel, steady follow's release) on the scenes that matter:
- the 06:53 (VN) one: the lead brakes -2.5 m/s² from 49 to 29 km/h, the radar lags and then reads
  aLeadK -5 while the camera sees -1.2: less overbrake, no lower speed than needed;
- real hard brakes, with and without the camera keeping up: still stops with a gap;
- stops behind a lead that comes to a stop at a light: the limo stop still finishes the stop.
The actuator is ideal: this is what the control chain asks for, not what the car does.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import openpilot.selfdrive.controls.lib.longitudinal_planner as lpm
from opendbc.car.interfaces import ACCEL_MAX, ACCEL_MIN
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState
from openpilot.selfdrive.controls.lib.vf_limo_stop import URGENT
from openpilot.selfdrive.controls.lib import vf_steady_follow as sf
from openpilot.selfdrive.test.longitudinal_maneuvers.test_vf_late_brake import build_sm

KPH = CV.KPH_TO_MS


def _vf9():
  from opendbc.car.vinfast.interface import CarInterface
  from opendbc.car.vinfast.values import CAR
  CP = CarInterface.get_non_essential_params(CAR.VINFAST_VF9)
  return CP, CarInterface.get_non_essential_params_sp(CP, CAR.VINFAST_VF9)


class LeadSim:
  """Ego behind a lead whose accel follows a_lead(t). radar_a(t, a_true) is what radard reports as
  aLeadK; cam_a(t, a_true) what the model's lead says. Both see the true gap and the true speed."""

  def __init__(self, v_ego, v_lead, gap, a_lead, radar_a=None, cam_a=None, duration=30.0, fix=True):
    self.CP, CP_SP = _vf9()
    self.planner = lpm.LongitudinalPlanner(self.CP, CP_SP, init_v=v_ego)
    self.loc = LongControl(self.CP, CP_SP)
    self.v, self.vl, self.gap = v_ego, v_lead, gap
    self.a_lead, self.duration, self.fix = a_lead, duration, fix
    self.radar_a = radar_a or (lambda t, a: a)
    self.cam_a = cam_a or (lambda t, a: a)
    self.a = 0.0
    self.t = 0.0
    self.trace = []          # (t, v, gap, output_a_target, accel command, long state)
    self.limo_eased = 0      # control frames the limo stop rolled on a light brake

  def run(self):
    if not self.fix:
      self.planner.vf_lead_accel = None
    try:
      while self.t < self.duration:
        a_true = self.a_lead(self.t) if self.vl > 0.0 else 0.0
        sm = build_sm(v_ego=self.v, d_rel=self.gap, v_lead=self.vl, path_x=max(self.v, 1.0) * 10.0,
                      desired_a=0.0, lead_status=True, e2e=True, v_cruise=60 * KPH, personality=1)
        lead = sm['radarState'].leadOne
        lead.radar = True
        lead.aLeadK = float(self.radar_a(self.t, a_true))
        sm['radarState'].leadTwo.status = False
        ml = sm['modelV2'].init('leadsV3', 1)[0]
        ml.prob = 1.0
        ml.x = [float(self.gap)] * 6
        ml.v = [float(self.vl)] * 6
        ml.a = [float(self.cam_a(self.t, a_true))] * 6
        self.planner.update(sm)
        for _ in range(int(DT_MDL / DT_CTRL)):
          cs = SimpleNamespace(vEgo=self.v, aEgo=self.a, brakePressed=False, standstill=self.v < 0.01,
                               cruiseState=SimpleNamespace(standstill=False))
          self.a = float(self.loc.update(True, cs, self.planner.output_a_target, self.planner.output_should_stop,
                                         (ACCEL_MIN, ACCEL_MAX)))
          if self.loc.long_control_state == LongCtrlState.stopping and self.v > 0.02 and self.a > URGENT:
            self.limo_eased += 1
          self.v = max(0.0, self.v + self.a * DT_CTRL)
          self.vl = max(0.0, self.vl + (self.a_lead(self.t) if self.vl > 0.0 else 0.0) * DT_CTRL)
          self.gap += (self.vl - self.v) * DT_CTRL
          self.t += DT_CTRL
        self.trace.append((self.t, self.v, self.gap, float(self.planner.output_a_target), self.a,
                           self.loc.long_control_state))
    finally:
      pass
    return self

  @property
  def tr(self):
    return np.array([r[:5] for r in self.trace])

  def min_v(self, t0=0.0, t1=1e9):
    tr = self.tr
    m = (tr[:, 0] >= t0) & (tr[:, 0] <= t1)
    return float(tr[m, 1].min())

  @property
  def peak_brake(self):
    return float(self.tr[:, 4].min())

  @property
  def min_gap(self):
    return float(self.tr[:, 2].min())

  @property
  def max_release_jerk(self):
    """Largest upward step of the planner output per second (a release that is a jolt)."""
    return float(np.max(np.diff(self.tr[:, 3])) / DT_MDL)


# ---- the 06:53 scene --------------------------------------------------------------------------

def _brake_to(v0, v1, a):
  """a_lead(t): brake at a from t=1 s until v1, then hold."""
  t_end = 1.0 + (v0 - v1) / -a
  return lambda t: a if 1.0 <= t < t_end else 0.0


def _spike(t_from, t_to, a_spike):
  """Radar aLeadK: the true accel, except a catch-up spike in [t_from, t_to)."""
  return lambda t, a: a_spike if t_from <= t < t_to else a


@pytest.fixture(scope="module")
def scene_0653():
  args = dict(v_ego=56 * KPH, v_lead=49 * KPH, gap=39.0, a_lead=_brake_to(49 * KPH, 29 * KPH, -2.5),
              radar_a=_spike(2.6, 3.4, -5.0), cam_a=lambda t, a: 0.5 * a, duration=14.0)
  return {'fix': LeadSim(**args, fix=True).run(), 'nofix': LeadSim(**args, fix=False).run()}


def test_0653_overbrakes_less(scene_0653):
  fix, nofix = scene_0653['fix'], scene_0653['nofix']
  print(f"\n06:53 scene: min speed {nofix.min_v()/KPH:.1f} -> {fix.min_v()/KPH:.1f} km/h, "
        f"peak brake {nofix.peak_brake:.2f} -> {fix.peak_brake:.2f}, min gap {nofix.min_gap:.1f} -> {fix.min_gap:.1f} m")
  assert fix.peak_brake > nofix.peak_brake + 0.3
  assert fix.min_v() > nofix.min_v() + 2 * KPH
  assert fix.min_v() > 22 * KPH                 # not far under the lead's 29 km/h


def test_0653_still_keeps_a_safe_gap(scene_0653):
  assert scene_0653['fix'].min_gap > 15.0


def test_0653_no_jolt_on_release(scene_0653):
  assert scene_0653['fix'].max_release_jerk < 3.0


# ---- real hard brakes: the fix must not cost a stop -------------------------------------------

@pytest.mark.parametrize("cam_lag", [1.0, 0.4], ids=["camera_keeps_up", "camera_lags"])
def test_real_hard_brake_to_a_stop_still_stops_with_a_gap(cam_lag):
  # lead at 50 km/h, 35 m ahead, stops at -6 m/s²; the camera reads cam_lag of it
  args = dict(v_ego=50 * KPH, v_lead=50 * KPH, gap=35.0, a_lead=_brake_to(50 * KPH, 0.0, -6.0),
              cam_a=lambda t, a: cam_lag * a, duration=12.0)
  fix, nofix = LeadSim(**args, fix=True).run(), LeadSim(**args, fix=False).run()
  print(f"\nhard brake ({cam_lag}): min gap {nofix.min_gap:.2f} -> {fix.min_gap:.2f} m, "
        f"peak {nofix.peak_brake:.2f} -> {fix.peak_brake:.2f}")
  assert fix.v == pytest.approx(0.0, abs=0.05)
  assert fix.min_gap > 2.0
  assert fix.min_gap > nofix.min_gap - 1.5


def test_real_brake_seen_by_both_is_unchanged():
  # 06:55:11-style: lead brakes -2.5 and the camera agrees: identical with and without the fix
  args = dict(v_ego=50 * KPH, v_lead=51 * KPH, gap=26.0, a_lead=_brake_to(51 * KPH, 33 * KPH, -2.5), duration=10.0)
  fix, nofix = LeadSim(**args, fix=True).run(), LeadSim(**args, fix=False).run()
  assert np.allclose(fix.tr[:, 3], nofix.tr[:, 3], atol=1e-6)


# ---- stops at a light: the limo stop must still finish them --------------------------------------

@pytest.mark.parametrize("spike", [False, True], ids=["clean_radar", "radar_spike"])
def test_stop_behind_a_lead_at_a_light_ends_in_a_limo_stop(spike):
  # lead at 40 km/h, 30 m ahead, brakes -1.8 to a stop; we follow it to the standstill gap
  args = dict(v_ego=40 * KPH, v_lead=40 * KPH, gap=30.0, a_lead=_brake_to(40 * KPH, 0.0, -1.8),
              radar_a=_spike(3.0, 3.8, -5.0) if spike else None, cam_a=lambda t, a: 0.6 * a, duration=25.0)
  fix, nofix = LeadSim(**args, fix=True).run(), LeadSim(**args, fix=False).run()
  for sim in (fix, nofix):
    assert sim.v == pytest.approx(0.0, abs=0.02)
    assert sim.min_gap > 3.0
  # the stop rolls in on the limo stop's light brake, not on stock's ramp to stopAccel
  assert fix.limo_eased > 0
  assert fix.limo_eased >= nofix.limo_eased - 5
  if not spike:
    assert np.allclose(fix.tr[:, 3], nofix.tr[:, 3], atol=1e-6)


def test_steady_follow_hands_over_before_the_stop_modules():
  # braking hard enough at 20 km/h that steady follow still holds a brake as the car passes MIN_V:
  # the request eases back, and the stop is still the limo stop's
  args = dict(v_ego=30 * KPH, v_lead=30 * KPH, gap=22.0, a_lead=_brake_to(30 * KPH, 0.0, -2.5),
              radar_a=_spike(1.5, 2.3, -5.0), cam_a=lambda t, a: 0.5 * a, duration=20.0)
  sim = LeadSim(**args, fix=True).run()
  assert sim.v == pytest.approx(0.0, abs=0.02)
  assert sim.min_gap > 3.0
  assert sim.limo_eased > 0
  tr = sim.tr
  low = tr[:, 1] < sf.MIN_V
  steps = np.diff(tr[:, 3]) / DT_MDL
  assert np.all(steps[low[1:]] < 3.0)            # no jolt once under MIN_V
