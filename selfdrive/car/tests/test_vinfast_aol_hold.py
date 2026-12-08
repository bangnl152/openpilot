from types import SimpleNamespace

import pytest

from cereal import car, custom
from opendbc.car import structs
from opendbc.car.car_helpers import interfaces
from openpilot.selfdrive.car.card import apply_vinfast_steer_limits
from openpilot.selfdrive.car.helpers import convert_carControlSP

GearShifter = structs.CarState.GearShifter

ALL_VINFAST_FINGERPRINTS = [
  "VINFAST_VF6",
  "VINFAST_VF7_PLUS",
  "VINFAST_VF8",
  "VINFAST_VF8_ECO",
  "VINFAST_VF8_PLUS",
  "VINFAST_VF9",
]


def _moto_bits(dat: bytes, sb: int, ln: int) -> int:
  v = 0
  byte, bit = sb // 8, sb % 8
  for _ in range(ln):
    v = (v << 1) | ((dat[byte] >> bit) & 1)
    byte, bit = (byte + 1, 7) if bit == 0 else (byte, bit - 1)
  return v


def _decode_0x37a(can_sends):
  for addr, dat, bus in can_sends:
    if addr == 0x37A:
      assert bus == 0
      assert len(dat) == 8
      aol_act = _moto_bits(dat, 27, 2)
      aol_req = _moto_bits(dat, 39, 16) * 0.0238 - 780.0
      torq_fact = _moto_bits(dat, 55, 7) * 0.01
      return aol_act, aol_req, torq_fact
  raise AssertionError("0x37A (ADAS_EPS_LATE_CON) missing from can_sends")


def _build_ci(fingerprint: str):
  CarInterface = interfaces[fingerprint]
  cp = CarInterface.get_non_essential_params(fingerprint)
  cp_sp = CarInterface.get_non_essential_params_sp(cp, fingerprint)
  ci = CarInterface(cp, cp_sp)
  apply_vinfast_steer_limits(cp, ci)
  return cp, ci


def _apply_step(
  ci,
  *,
  wheel: float,
  path: float,
  lat_active: bool,
  pressed: bool = False,
  enabled: bool = False,
  scam_active: bool = False,
  gear=GearShifter.drive,
  mads_available: bool = True,
  mads_enabled: bool = True,
  mads_active: bool = True,
  steer_fault_temp: bool = False,
  steer_fault_perm: bool = False,
  yield_blend: float = 0.0,
  v_ego: float = 1.0,
):
  cc = car.CarControl.new_message()
  cc.enabled = enabled
  cc.latActive = lat_active
  cc.longActive = False
  cc.actuators.steeringAngleDeg = float(path)
  cc.actuators.accel = -1.0

  cc_sp_msg = custom.CarControlSP.new_message()
  cc_sp_msg.mads.available = mads_available
  cc_sp_msg.mads.enabled = mads_enabled
  cc_sp_msg.mads.active = mads_active
  cc_sp = convert_carControlSP(cc_sp_msg.as_reader())

  ci.CS.out = structs.CarState(
    vEgo=v_ego,
    vEgoRaw=v_ego,
    steeringAngleDeg=float(wheel),
    steeringPressed=pressed,
    brakePressed=False,
    standstill=v_ego < 0.05,
    gearShifter=gear,
    steerFaultTemporary=steer_fault_temp,
    steerFaultPermanent=steer_fault_perm,
    cruiseState=structs.CarState.CruiseState(available=True, enabled=scam_active),
  )
  ci.CS._steer_press = SimpleNamespace(yield_blend=float(yield_blend))
  ci.CS.acc_popup_feed = 0
  ci.CS.scam_acc_mode = 4 if scam_active else 2
  ci.CS.scam_accel_cmd = 0.0

  _, can_sends = ci.apply(cc.as_reader(), cc_sp, now_nanos=0)
  return _decode_0x37a(can_sends)


@pytest.mark.parametrize("fingerprint", ALL_VINFAST_FINGERPRINTS)
def test_packaged_so_mads_disengage_and_reverse_never_hold_wheel(fingerprint):
  _, ci = _build_ci(fingerprint)

  # 1. Enter follow-hold past the OEM angle stop in Drive with MADS active.
  aol_act, aol_req, tf = _apply_step(
    ci, wheel=439.6, path=7.0, lat_active=True, mads_enabled=True, mads_active=True,
  )
  assert aol_act == 1
  assert aol_req == pytest.approx(439.6, abs=0.1)
  assert tf > 0.75

  # 2. Mid U-turn latActive flaps False while MADS remains active -> hold stays smooth.
  aol_act, aol_req, _ = _apply_step(
    ci, wheel=395.0, path=40.0, lat_active=False, pressed=False, mads_enabled=True, mads_active=True,
  )
  assert aol_act == 1
  assert aol_req == pytest.approx(395.0, abs=0.1)

  # 3. Driver pushes wheel while follow-hold is active -> Torq_Fact_Req yields to 0.50 floor.
  aol_act, _, tf_yield = _apply_step(
    ci, wheel=385.0, path=40.0, lat_active=True, pressed=False,
    mads_enabled=True, mads_active=True, yield_blend=1.0,
  )
  assert aol_act == 1
  assert tf_yield == pytest.approx(0.50, abs=0.015)

  # 4. Driver disables MADS at 192.3° in Drive (000000bd--e10ca54130 @ 1240.7s) -> immediate release.
  aol_act, aol_req, tf_off = _apply_step(
    ci, wheel=192.3, path=192.3, lat_active=False, pressed=False, mads_enabled=False, mads_active=False,
  )
  assert aol_act == 0
  assert aol_req == pytest.approx(192.3, abs=0.1)
  assert tf_off == pytest.approx(0.50, abs=0.015)

  # 5. Shift to Reverse, wind wheel to -470.5° by hand, then release hands at -312.9° -> stays released.
  aol_act, _, _ = _apply_step(
    ci, wheel=-470.5, path=-470.5, lat_active=False, pressed=True,
    gear=GearShifter.reverse, mads_enabled=False, mads_active=False,
  )
  assert aol_act == 0

  aol_act, aol_req, tf_rev = _apply_step(
    ci, wheel=-312.9, path=-314.1, lat_active=False, pressed=False,
    gear=GearShifter.reverse, mads_enabled=False, mads_active=False,
  )
  assert aol_act == 0
  assert aol_req == pytest.approx(-312.9, abs=0.1)
  assert tf_rev == pytest.approx(0.50, abs=0.015)


@pytest.mark.parametrize("gear", [GearShifter.reverse, GearShifter.park, GearShifter.neutral])
@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8", "VINFAST_VF9"])
def test_packaged_so_non_forward_gear_releases_before_mads_or_cc_updates(fingerprint, gear):
  _, ci = _build_ci(fingerprint)

  aol_act, _, _ = _apply_step(
    ci, wheel=320.0, path=15.0, lat_active=True, mads_enabled=True, mads_active=True,
  )
  assert aol_act == 1

  # Even if CC.latActive and CC_SP.mads.active lag by 1-2 IPC frames, CAN gear drops AOLAct immediately.
  aol_act, _, tf = _apply_step(
    ci, wheel=320.0, path=15.0, lat_active=True, pressed=False,
    gear=gear, mads_enabled=True, mads_active=True,
  )
  assert aol_act == 0
  assert tf == pytest.approx(0.50, abs=0.015)

  # Returning to Drive at standstill (lat_active=False) with wheel still turned stays inactive.
  aol_act, _, _ = _apply_step(
    ci, wheel=-350.0, path=-350.0, lat_active=False, pressed=False,
    gear=GearShifter.drive, mads_enabled=True, mads_active=True, v_ego=0.0,
  )
  assert aol_act == 0


@pytest.mark.parametrize("fault_kw", [{"steer_fault_temp": True}, {"steer_fault_perm": True}])
def test_packaged_so_eps_fault_releases_immediately(fault_kw):
  _, ci = _build_ci("VINFAST_VF6")
  aol_act, _, _ = _apply_step(ci, wheel=410.0, path=10.0, lat_active=True)
  assert aol_act == 1

  aol_act, _, _ = _apply_step(
    ci, wheel=405.0, path=10.0, lat_active=False, mads_enabled=True, mads_active=True, **fault_kw,
  )
  assert aol_act == 0


def test_packaged_so_stock_mode_without_mads_drops_on_disengage():
  _, ci = _build_ci("VINFAST_VF8")
  aol_act, _, _ = _apply_step(
    ci, wheel=260.0, path=10.0, lat_active=True, enabled=True, scam_active=True,
    mads_available=False, mads_enabled=False, mads_active=False,
  )
  assert aol_act == 1

  # Mid-turn latActive drop while stock openpilot stays enabled.
  aol_act, _, _ = _apply_step(
    ci, wheel=255.0, path=10.0, lat_active=False, enabled=True, scam_active=True,
    mads_available=False, mads_enabled=False, mads_active=False,
  )
  assert aol_act == 1

  # Stock openpilot disengages -> immediate release.
  aol_act, _, _ = _apply_step(
    ci, wheel=250.0, path=10.0, lat_active=False, enabled=False, scam_active=False,
    mads_available=False, mads_enabled=False, mads_active=False,
  )
  assert aol_act == 0
