from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cereal import car, log
from opendbc.car import structs
from opendbc.car.vinfast.long_gate import gate_car_control, wrap_car_controller
from openpilot.selfdrive.car import car_specific
from openpilot.selfdrive.selfdrived.events import ET, Events
from openpilot.selfdrive.selfdrived.state import StateMachine as SelfdriveStateMachine
from openpilot.sunnypilot.mads.mads import ModularAssistiveDrivingSystem
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP

ButtonType = structs.CarState.ButtonEvent.Type
GearShifter = structs.CarState.GearShifter
EventName = log.OnroadEvent.EventName


def _make_cp(fingerprint="VINFAST_VF8", op_long=True):
  cp = structs.CarParams(carFingerprint=fingerprint, brand="vinfast")
  cp.passive = False
  cp.openpilotLongitudinalControl = op_long
  cp.pcmCruise = not op_long
  return cp


def _make_cs(available=True, enabled=False, button_enable=False, acc_faulted=False, button=None, pressed=False):
  cs = car.CarState.new_message()
  cs.gearShifter = GearShifter.drive
  cs.cruiseState.available = available
  cs.cruiseState.enabled = enabled
  cs.buttonEnable = button_enable
  cs.accFaulted = acc_faulted
  if button is not None:
    be = cs.init("buttonEvents", 1)
    be[0].type = button
    be[0].pressed = pressed
  return cs.as_reader()


class _FakeCI:
  DRIVABLE_GEARS = (GearShifter.drive,)


@pytest.fixture
def patch_interfaces(monkeypatch):
  monkeypatch.setitem(car_specific.interfaces, "VINFAST_VF8", _FakeCI)
  monkeypatch.setitem(car_specific.interfaces, "VINFAST_VF8_ECO", _FakeCI)
  monkeypatch.setitem(car_specific.interfaces, "VINFAST_VF9", _FakeCI)
  monkeypatch.setitem(car_specific.interfaces, "VINFAST_VF6", _FakeCI)


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF9", "VINFAST_VF6"])
def test_vinfast_op_long_blocks_button_enable_when_scam_standby(patch_interfaces, fingerprint):
  cp = _make_cp(fingerprint, op_long=True)
  cse = car_specific.CarSpecificEvents(cp)
  cc = car.CarControl.new_message().as_reader()

  cs_prev = _make_cs(available=True, enabled=False)
  cs_now = _make_cs(available=True, enabled=False, button_enable=True)
  events = cse.update(cs_now, cs_prev, cc)

  assert not events.has(EventName.buttonEnable)
  assert not events.has(EventName.pcmEnable)
  assert events.has(EventName.pcmDisable)


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF9", "VINFAST_VF6"])
def test_vinfast_op_long_engages_only_on_scam_mode4_rising_edge(patch_interfaces, fingerprint):
  cp = _make_cp(fingerprint, op_long=True)
  cse = car_specific.CarSpecificEvents(cp)
  cc = car.CarControl.new_message().as_reader()

  cs_standby = _make_cs(available=True, enabled=False)
  cs_active = _make_cs(available=True, enabled=True)

  events_rise = cse.update(cs_active, cs_standby, cc)
  assert events_rise.has(EventName.pcmEnable)
  assert not events_rise.has(EventName.pcmDisable)

  events_hold = cse.update(cs_active, cs_active, cc)
  assert not events_hold.has(EventName.pcmEnable)
  assert not events_hold.has(EventName.pcmDisable)

  events_drop = cse.update(cs_standby, cs_active, cc)
  assert events_drop.has(EventName.pcmDisable)


def test_vinfast_scam_fault_preserves_acc_faulted_without_pcm_disable(patch_interfaces):
  cp = _make_cp("VINFAST_VF8", op_long=True)
  cse = car_specific.CarSpecificEvents(cp)
  cc = car.CarControl.new_message().as_reader()

  cs_prev = _make_cs(available=True, enabled=False, acc_faulted=True)
  cs_now = _make_cs(available=True, enabled=False, button_enable=True, acc_faulted=True)
  events = cse.update(cs_now, cs_prev, cc)

  assert events.has(EventName.accFaulted)
  assert events.has(EventName.buttonEnable)
  assert not events.has(EventName.pcmDisable)


@pytest.mark.parametrize("mads_on", [False, True])
def test_no_long_active_mismatch_while_scam_standby_with_mads_on_or_off(patch_interfaces, monkeypatch, mads_on):
  class _Params:
    def get_bool(self, key, **_kw):
      if key == "Mads":
        return mads_on
      if key == "MadsMainCruiseAllowed":
        return True
      return False

    def get(self, key, **_kw):
      return 2 if key == "MadsSteeringMode" else 0

  class _DiskParams:
    def get_bool(self, _key):
      return False

  monkeypatch.setattr("openpilot.sunnypilot.mads.mads.Params", _DiskParams)

  cp = _make_cp("VINFAST_VF8", op_long=True)
  cse = car_specific.CarSpecificEvents(cp)
  sd = SimpleNamespace(
    CP=cp,
    CP_SP=structs.CarParamsSP(),
    params=_Params(),
    events=Events(),
    events_sp=EventsSP(),
    state_machine=SelfdriveStateMachine(),
    initialized=True,
    enabled=False,
    active=False,
    sm={"pandaStates": []},
    CS_prev=_make_cs(available=True, enabled=False),
  )
  mads = ModularAssistiveDrivingSystem(sd)
  cc = car.CarControl.new_message().as_reader()

  def step(cs):
    sd.events = cse.update(cs, sd.CS_prev, cc)
    sd.events_sp.clear()
    mads.suppress_vinfast_long_engage(sd.events, cs)
    sd.enabled, sd.active = sd.state_machine.update(sd.events)
    mads.update(cs)
    sd.CS_prev = cs

  # First SET+ press/release while SCAM stays Standby: MADS arms if enabled, OP long stays OFF.
  step(_make_cs(available=True, enabled=False, button=ButtonType.accelCruise, pressed=True))
  step(_make_cs(available=True, enabled=False, button_enable=True, button=ButtonType.accelCruise, pressed=False))
  assert sd.enabled is False
  assert mads.enabled is mads_on

  # Second SET+ press/release while SCAM STILL stays Standby: must NOT enter L=1, Cr=0!
  step(_make_cs(available=True, enabled=False, button=ButtonType.accelCruise, pressed=True))
  step(_make_cs(available=True, enabled=False, button_enable=True, button=ButtonType.accelCruise, pressed=False))
  assert sd.enabled is False
  assert mads.enabled is mads_on

  # When SCAM actually transitions into Active (mode 4), OP long engages cleanly.
  step(_make_cs(available=True, enabled=True))
  assert sd.enabled is True
  assert ET.ENABLE in sd.state_machine.current_alert_types

  # Dropping back to Standby immediately disengages OP long while keeping MADS if enabled.
  step(_make_cs(available=True, enabled=False))
  assert sd.enabled is False
  assert mads.enabled is mads_on


def test_long_gate_suppresses_tx_when_scam_not_active_but_keeps_lat():
  seen = {}

  class _DummyCC:
    def __init__(self, dbc, cp, cp_sp):
      self.CP = cp
      self.frame = 0

    def update(self, CC, CC_SP, CS, now_nanos):
      seen["longActive"] = CC.longActive
      seen["enabled"] = CC.enabled
      seen["latActive"] = CC.latActive
      seen["steer"] = CC.actuators.steeringAngleDeg
      self.frame += 1
      act = SimpleNamespace(accel=CC.actuators.accel, steeringAngleDeg=CC.actuators.steeringAngleDeg)
      return act, [("tx", CC.longActive, CC.latActive)]

  Wrapped = wrap_car_controller(_DummyCC, "opendbc.car.vinfast.carcontroller")
  assert Wrapped.__module__ == "opendbc.car.vinfast.carcontroller"

  cp = SimpleNamespace(openpilotLongitudinalControl=True)
  ctrl = Wrapped({}, cp, SimpleNamespace())
  ctrl.secoc_key = b"abc"
  assert ctrl._inner.secoc_key == b"abc"

  cc = SimpleNamespace(
    longActive=True,
    enabled=True,
    latActive=True,
    actuators=SimpleNamespace(accel=1.2, steeringAngleDeg=12.5),
  )

  # SCAM Standby (cruiseState.enabled=False): longActive & enabled gated False, latActive preserved, accel output zeroed.
  cs_standby = SimpleNamespace(out=SimpleNamespace(cruiseState=SimpleNamespace(enabled=False)))
  act, sends = ctrl.update(cc, SimpleNamespace(), cs_standby, 0)
  assert seen == {"longActive": False, "enabled": False, "latActive": True, "steer": 12.5}
  assert act.accel == 0.0
  assert sends == [("tx", False, True)]

  # SCAM Active (cruiseState.enabled=True): passes straight through untouched.
  cs_active = SimpleNamespace(out=SimpleNamespace(cruiseState=SimpleNamespace(enabled=True)))
  act, sends = ctrl.update(cc, SimpleNamespace(), cs_active, 1)
  assert seen == {"longActive": True, "enabled": True, "latActive": True, "steer": 12.5}
  assert act.accel == 1.2
  assert sends == [("tx", True, True)]
  assert ctrl.frame == 2


def test_long_gate_noop_for_stock_longitudinal():
  cc = SimpleNamespace(longActive=False, enabled=True, latActive=True)
  cs_standby = SimpleNamespace(out=SimpleNamespace(cruiseState=SimpleNamespace(enabled=False)))
  out_cc, gated = gate_car_control(cc, cs_standby, op_long=False)
  assert out_cc is cc
  assert gated is False
