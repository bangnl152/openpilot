"""VinFast "Lane change from 20 km/h" switch (/data/qmpilot/VfLaneChange20, missing = on)."""
from types import SimpleNamespace

import pytest

from openpilot.common import vf_switch
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib import desire_helper as dh
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LaneChangeState
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode


@pytest.fixture
def store(tmp_path, monkeypatch):
  monkeypatch.setattr(vf_switch, "STORE_DIRS", (tmp_path,))
  return tmp_path


def _cs(kph, left=True, torque=0.0):
  return SimpleNamespace(vEgo=kph * CV.KPH_TO_MS, leftBlinker=left, rightBlinker=False, steeringTorque=torque,
                         steeringPressed=False, leftBlindspot=False, rightBlindspot=False, brakePressed=False)


def _helper(vinfast=True):
  h = DesireHelper()
  h._is_vinfast = vinfast
  h.alc.update_params = lambda: None
  h.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
  h.lane_turn_controller.update_params = lambda: None
  h.lane_turn_controller.enabled = False
  return h


def _drive(h, kph, frames=10, **kw):
  h.update(_cs(kph, left=False), True, 1.0)   # blinker off first: LC needs a fresh blinker edge
  for _ in range(frames):
    h.update(_cs(kph, **kw), True, 1.0)
  return h.lane_change_state


def test_switch_default_on(store):
  assert vf_switch.lane_change_20_enabled()
  vf_switch.set_lane_change_20(False)
  assert not vf_switch.lane_change_20_enabled()
  assert (store / "VfLaneChange20").read_text() == "0"


@pytest.mark.parametrize("kph", [21.0, 25.0, 32.0])
def test_on_blinker_20_to_33_enters_pre_lane_change(store, kph):
  assert _drive(_helper(), kph) == LaneChangeState.preLaneChange


@pytest.mark.parametrize("kph", [21.0, 25.0, 32.0])
def test_off_keeps_33(store, kph):
  vf_switch.set_lane_change_20(False)
  assert _drive(_helper(), kph) == LaneChangeState.off


def test_on_below_20_stays_off(store):
  assert _drive(_helper(), 18.0) == LaneChangeState.off


def test_not_vinfast_keeps_33(store):
  assert _drive(_helper(vinfast=False), 25.0) == LaneChangeState.off


def test_nudge_at_25_starts_lane_change(store):
  h = _helper()
  assert _drive(h, 25.0) == LaneChangeState.preLaneChange
  h.update(_cs(25.0, torque=1.0), True, 1.0)
  assert h.lane_change_state == LaneChangeState.laneChangeStarting


def test_blinker_without_nudge_never_starts(store):
  assert _drive(_helper(), 25.0, frames=200) == LaneChangeState.preLaneChange


def test_switch_reread(store):
  h = _helper()
  assert _drive(h, 25.0) == LaneChangeState.preLaneChange
  vf_switch.set_lane_change_20(False)
  for _ in range(dh.VF_LC20_READ_FRAMES + 1):
    h.update(_cs(25.0), True, 1.0)
  assert h.lane_change_state == LaneChangeState.off


def test_33_and_up_unchanged(store):
  for on in (True, False):
    vf_switch.set_lane_change_20(on)
    assert _drive(_helper(), 40.0) == LaneChangeState.preLaneChange


def test_lane_turn_desire_wins_below_its_speed(store):
  h = _helper()
  h.lane_turn_controller.enabled = True
  h.lane_turn_controller.lane_turn_value = 32 * CV.KPH_TO_MS
  assert _drive(h, 25.0) == LaneChangeState.off
  assert h.desire == dh.TURN_DESIRES[h.lane_turn_direction] != 0
  assert _drive(h, 34.0) == LaneChangeState.preLaneChange


def test_lane_turn_off_allows_lane_change(store):
  h = _helper()
  h.lane_turn_controller.enabled = False
  assert _drive(h, 25.0) == LaneChangeState.preLaneChange
