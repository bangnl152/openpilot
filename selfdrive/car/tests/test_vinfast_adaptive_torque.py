"""VinFast adaptive torque (qmpilot 1de272e) on bang-vf9-c4: ON unless /data/qmpilot/VinFastAdaptiveTorque is 0
(qmpilot cf31e43: missing means on).

Off, ADAS_EPS_LATE_CON (0x37A) Torq_Fact_Req must be the plain angle curve, 0.5 -> 0.8 at 100 deg on
VF8/VF9, whatever hints controlsd sends. The CAN tests run the packaged carcontroller / vinfastcan .so
(comma, or aarch64 python under qemu), like test_vinfast_aol_hold.py.
"""
import math
from types import SimpleNamespace

import pytest

from cereal import car, custom, log
from opendbc.car import structs
from opendbc.car.vinfast import steer_torque as st
from openpilot.selfdrive.car.helpers import convert_carControlSP
from openpilot.selfdrive.car.tests.test_vinfast_aol_hold import ALL_VINFAST_FINGERPRINTS, _build_ci, _decode_0x37a
from openpilot.sunnypilot.selfdrive.controls.lib import vinfast_lat_hint

GearShifter = structs.CarState.GearShifter


@pytest.fixture
def store(tmp_path, monkeypatch):
  """The switch file in a temp dir, for steer_torque and the shared ADAPTIVE_TORQUE."""
  monkeypatch.setattr(st, "STORE_DIRS", (tmp_path,))
  path = tmp_path / st.PARAM
  at = st.ADAPTIVE_TORQUE
  monkeypatch.setattr(at, "param_path", None)
  monkeypatch.setattr(at, "enabled", st.adaptive_torque_enabled())
  monkeypatch.setattr(at, "boost", 0.0)
  monkeypatch.setattr(at, "err_f", 0.0)
  monkeypatch.setattr(at, "_check", 0)
  return path


def _switch(on: bool):
  st.set_adaptive_torque(on)
  st.ADAPTIVE_TORQUE.enabled = st.adaptive_torque_enabled()


# --- the switch ---------------------------------------------------------------

def test_missing_file_is_on(store):
  # qmpilot cf31e43: missing means on; the switch still turns it off
  assert not store.exists()
  assert st.adaptive_torque_enabled()
  assert st.AdaptiveTorque().enabled


def test_switch_round_trip(store):
  st.set_adaptive_torque(True)
  assert store.read_text() == "1" and st.adaptive_torque_enabled()
  st.set_adaptive_torque(False)
  assert store.read_text() == "0" and not st.adaptive_torque_enabled()
  store.write_text("garbage")
  assert st.adaptive_torque_enabled()                                 # unreadable: the default, on


def test_switch_is_reread_while_running(store):
  st.set_adaptive_torque(False)
  at = st.AdaptiveTorque()
  assert not at.enabled
  st.set_adaptive_torque(True)
  for _ in range(st.PARAM_CHECK_FRAMES):
    at.update(True, 20.0, 20.0, 1.0, False, False)
  assert at.enabled


# --- boost logic --------------------------------------------------------------

def _run(at, n, **kw):
  args = dict(lat_active=True, cmd_deg=20.0, actual_deg=20.0, plan_accel=1.6, lane_change=False, steering_pressed=False)
  args.update(kw)
  out = 0.0
  for _ in range(n):
    out = at.update(**args)
  return out


def test_off_never_boosts(store):
  st.set_adaptive_torque(False)
  at = st.AdaptiveTorque()
  assert _run(at, 500, cmd_deg=30.0, actual_deg=10.0, plan_accel=3.0) == 0.0
  assert at.boost == 0.0 and at.err_f == 0.0


def test_on_boosts_in_a_held_bend(store):
  st.set_adaptive_torque(True)
  at = st.AdaptiveTorque()
  assert _run(at, 300, plan_accel=1.0) == pytest.approx(0.18)       # ff only, 0.5/s up
  assert _run(at, 30, plan_accel=0.2) == pytest.approx(0.18 - 30 * st.RATE_DOWN * st.DT)  # plan straightens: 0.3/s
  assert _run(at, 300, plan_accel=0.2) == 0.0


def test_on_turning_off_drops_the_boost_at_once(store):
  st.set_adaptive_torque(True)
  at = st.AdaptiveTorque()
  assert _run(at, 300) > 0.2
  st.set_adaptive_torque(False)
  _run(at, st.PARAM_CHECK_FRAMES)
  assert at.boost == 0.0


def test_driver_on_the_wheel_drops_the_boost_at_once(store):
  st.set_adaptive_torque(True)
  at = st.AdaptiveTorque()
  assert _run(at, 300) > 0.2
  assert at.update(True, 20.0, 20.0, 1.6, False, True) == 0.0       # not 0.3/s
  # back on the plan once they let go, at the 0.5/s ramp
  assert at.update(True, 20.0, 20.0, 1.6, False, False) == pytest.approx(st.RATE_UP * st.DT)


@pytest.mark.parametrize("why", ["lane_change", "lat_off"])
def test_lane_change_and_lat_off_let_go_at_0_8_per_s(store, why):
  st.set_adaptive_torque(True)
  at = st.AdaptiveTorque()
  b0 = _run(at, 300)
  kw = {"lane_change": True} if why == "lane_change" else {"lat_active": False}
  b1 = _run(at, 10, **kw)
  assert b1 == pytest.approx(max(0.0, b0 - 10 * st.RATE_DOWN_LANE_CHANGE * st.DT))


def test_ceiling_vf9_is_the_curve_top():
  # VF8/VF9: never past 0.8, the curve's own top at 100 deg; VF6 platform: 0.85
  assert st.apply_boost(0.5, 0.35, "VINFAST_VF9") == pytest.approx(0.8)
  assert st.apply_boost(0.5, 0.2, "VINFAST_VF9") == pytest.approx(0.7)
  assert st.apply_boost(0.8, 0.35, "VINFAST_VF9") == pytest.approx(0.8)
  assert st.apply_boost(0.5, 0.35, "VINFAST_VF6") == pytest.approx(0.85)
  assert st.apply_boost(0.62, 0.0, "VINFAST_VF9") == 0.62


# --- hints from controlsd, through carControlSP -------------------------------

def _model(yaw_rate, v=20.0, lcs=log.LaneChangeState.off):
  m = log.ModelDataV2.new_message()
  t = [i * 0.1 for i in range(33)]
  m.position.t = t
  m.orientationRate.z = [yaw_rate] * len(t)
  m.velocity.x = [v] * len(t)
  m.meta.laneChangeState = lcs
  return m


def _hints(model, blinker=False, v=20.0):
  cc_sp = custom.CarControlSP.new_message()
  cs = car.CarState.new_message(vEgo=v, leftBlinker=blinker)
  vinfast_lat_hint.fill_params(cc_sp, model, cs)
  return st.hint_from_params(convert_carControlSP(cc_sp.as_reader()).params)


def test_hints_survive_the_trip_to_card():
  assert _hints(_model(0.05)) == (pytest.approx(1.0), False)
  assert _hints(_model(-0.05)) == (pytest.approx(1.0), False)
  assert _hints(_model(0.05), blinker=True) == (pytest.approx(1.0), True)
  assert _hints(_model(0.05), blinker=True, v=5.0)[1] is False         # blinker under 25 km/h: not a lane change
  assert _hints(_model(0.05, lcs=log.LaneChangeState.laneChangeStarting))[1] is True
  assert st.hint_from_params([]) == (0.0, False)


# --- the real controller (.so) -----------------------------------------------

def _hint_params(plan_accel: float, lane_change: bool = False):
  msg = custom.CarControlSP.new_message()
  p = msg.init("params", 2)
  p[0].key, p[0].type, p[0].value = "VfPlanLatAccel", custom.CarControlSP.ParamType.float, f"{plan_accel:.3f}".encode()
  p[1].key, p[1].type, p[1].value = "VfLaneChange", custom.CarControlSP.ParamType.bool, b"1" if lane_change else b"0"
  return msg


def _step(ci, *, path, wheel=None, plan_accel=None, pressed=False, v_ego=20.0):
  cc = car.CarControl.new_message()
  cc.enabled = True
  cc.latActive = True
  cc.actuators.steeringAngleDeg = float(path)
  msg = _hint_params(plan_accel) if plan_accel is not None else custom.CarControlSP.new_message()
  msg.mads.available = msg.mads.enabled = msg.mads.active = True
  ci.CS.out = structs.CarState(
    vEgo=v_ego, vEgoRaw=v_ego, steeringAngleDeg=float(path if wheel is None else wheel), steeringPressed=pressed,
    gearShifter=GearShifter.drive, cruiseState=structs.CarState.CruiseState(available=True, enabled=True),
  )
  ci.CS._steer_press = SimpleNamespace(yield_blend=0.0)
  ci.CS.acc_popup_feed = 0
  ci.CS.scam_acc_mode = 4
  ci.CS.scam_accel_cmd = 0.0
  _, can_sends = ci.apply(cc.as_reader(), convert_carControlSP(msg.as_reader()), now_nanos=0)
  _, aol_req, tf = _decode_0x37a(can_sends)
  return aol_req, tf


def _curve(angle):
  return 0.5 + 0.3 * min(abs(angle), 100.0) / 100.0


ANGLES = [0.0, 2.0, -5.0, 10.0, -18.0, 25.0, 30.0, -45.0, 64.5, -83.2, 100.0, 140.0]


@pytest.mark.parametrize("hint", [None, 0.0, 1.0, 3.0])
def test_off_vf9_factor_is_the_plain_curve(store, hint):
  _switch(False)
  _, ci = _build_ci("VINFAST_VF9")
  for _ in range(3):                      # a few passes: any boost state would build up
    for a in ANGLES:
      sent, tf = _step(ci, path=a, wheel=a * 0.7, plan_accel=hint)   # sent: rate-limited angle on the bus
      assert tf == pytest.approx(_curve(sent), abs=0.006), (a, sent, hint)
  assert st.ADAPTIVE_TORQUE.boost == 0.0


@pytest.mark.parametrize("fingerprint", ALL_VINFAST_FINGERPRINTS)
def test_off_can_bytes_ignore_the_hints(store, fingerprint):
  _switch(False)
  _, ci_a = _build_ci(fingerprint)
  _, ci_b = _build_ci(fingerprint)
  for a in ANGLES:
    assert _step(ci_a, path=a, plan_accel=None) == _step(ci_b, path=a, plan_accel=2.0)


def test_on_vf9_boost_reaches_the_ceiling_and_falls_with_the_driver(store):
  _switch(True)
  _, ci = _build_ci("VINFAST_VF9")
  for _ in range(100):                     # wind the wheel to 15 deg first
    _step(ci, path=15.0)
  sent, tf0 = _step(ci, path=15.0)
  assert sent == pytest.approx(15.0, abs=0.05) and tf0 == pytest.approx(_curve(15.0), abs=0.006)
  for _ in range(200):                     # 2 s in a held bend
    sent, tf = _step(ci, path=15.0, plan_accel=1.6)
  assert tf == pytest.approx(min(0.8, _curve(15.0) + st.MAX_BOOST), abs=0.006)   # 0.545 -> 0.8
  # driver on the wheel: the boost is gone at once, and the factor is no heavier than with the switch off
  _, tf = _step(ci, path=15.0, plan_accel=1.6, pressed=True)
  assert st.ADAPTIVE_TORQUE.boost == 0.0
  _switch(False)
  _, ci_off = _build_ci("VINFAST_VF9")
  for _ in range(100):
    _step(ci_off, path=15.0)
  _, tf_off = _step(ci_off, path=15.0, pressed=True)
  assert tf == tf_off


def test_curve_top_is_unchanged():
  assert st.torque_factor(100.0, True, "VINFAST_VF9") == pytest.approx(0.8)
  assert st.torque_factor(50.0, True, "VINFAST_VF9") == pytest.approx(0.65)
  assert st.torque_factor(0.0, True, "VINFAST_VF9") == pytest.approx(0.5)
  assert math.isclose(st._VF8_MAX_FACTOR, 0.8)
