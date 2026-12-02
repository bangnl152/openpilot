from unittest.mock import MagicMock

import pytest

from cereal import log, custom
from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.vinfast import carstate as vf_carstate, interface as vf_interface
from opendbc.sunnypilot.car.vinfast.mads import acc_faulted, cruise_available
from openpilot.selfdrive.selfdrived.events import ET, Events
from openpilot.selfdrive.selfdrived.state import StateMachine as SelfdriveStateMachine
from openpilot.sunnypilot.mads.mads import ModularAssistiveDrivingSystem, spd_plus_arms_mads
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP

ButtonType = structs.CarState.ButtonEvent.Type
GearShifter = structs.CarState.GearShifter
EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName


class _Params:
  def __init__(self, mads=True):
    self._mads = mads

  def get_bool(self, key, **_kwargs):
    if key == "Mads":
      return self._mads
    if key == "MadsMainCruiseAllowed":
      return True
    if key == "MadsUnifiedEngagementMode":
      return False
    return False

  def get(self, key, **_kwargs):
    if key == "MadsSteeringMode":
      return 2
    return 0


class _DiskParams:
  def get_bool(self, _key):
    return False


class _Selfdrive:
  def __init__(self, fingerprint, mads_on):
    self.CP = structs.CarParams(carFingerprint=fingerprint, brand="vinfast")
    self.CP.passive = False
    self.CP_SP = structs.CarParamsSP()
    self.params = _Params(mads_on)
    self.events = Events()
    self.events_sp = EventsSP()
    self.state_machine = MagicMock()
    self.state_machine.current_alert_types = []
    self.state_machine.soft_disable_timer = 0
    self.initialized = True
    self.enabled = False
    self.sm = {"pandaStates": []}
    self.CS_prev = structs.CarState()
    self.CS_prev.cruiseState.available = True
    self.CS_prev.cruiseState.enabled = False


def _car_state(available, enabled, button=None, pressed=False):
  cs = structs.CarState()
  cs.cruiseState.available = available
  cs.cruiseState.enabled = enabled
  if button is not None:
    be = cs.init("buttonEvents", 1)
    be[0].type = button
    be[0].pressed = pressed
  return cs


def _step(mads, cs, button_enable=False, update=True):
  mads.selfdrive.events.clear()
  mads.selfdrive.events_sp.clear()
  if button_enable:
    mads.selfdrive.events.add(EventName.buttonEnable)
  # Longitudinal reads buttonEnable after this and before mads.update.
  mads.suppress_vinfast_long_engage(mads.selfdrive.events, cs)
  kept_long = mads.selfdrive.events.has(EventName.buttonEnable)
  if update:
    mads.update(cs)
    mads.selfdrive.CS_prev = cs
  return kept_long


@pytest.fixture
def mads_for(monkeypatch):
  monkeypatch.setattr("openpilot.sunnypilot.mads.mads.Params", _DiskParams)

  def _build(fingerprint, mads_on=True):
    return ModularAssistiveDrivingSystem(_Selfdrive(fingerprint, mads_on))

  return _build


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8"])
def test_set_plus_arms_lateral_and_set_minus_cancels_without_long(mads_for, fingerprint):
  mads = mads_for(fingerprint)

  press_plus = _car_state(True, False, ButtonType.accelCruise, True)
  _step(mads, press_plus)
  assert mads.selfdrive.events_sp.has(EventNameSP.lkasEnable)
  assert mads.enabled and mads.active
  assert not mads.selfdrive.events.has(EventName.buttonEnable)

  release_plus = _car_state(True, False, ButtonType.accelCruise, False)
  assert _step(mads, release_plus, button_enable=True) is False
  assert mads.enabled

  press_minus = _car_state(True, False, ButtonType.decelCruise, True)
  _step(mads, press_minus)
  assert mads.selfdrive.events_sp.has(EventNameSP.lkasDisable)
  assert not mads.enabled and not mads.active

  release_minus = _car_state(True, False, ButtonType.decelCruise, False)
  assert _step(mads, release_minus, button_enable=True) is False
  assert not mads.enabled


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8"])
def test_second_set_plus_keeps_long_engage(mads_for, fingerprint):
  mads = mads_for(fingerprint)
  _step(mads, _car_state(True, False, ButtonType.accelCruise, True))
  _step(mads, _car_state(True, False, ButtonType.accelCruise, False), button_enable=True)
  assert mads.enabled

  _step(mads, _car_state(True, False, ButtonType.accelCruise, True))
  assert not mads.selfdrive.events_sp.has(EventNameSP.lkasDisable)
  assert mads.enabled

  assert _step(mads, _car_state(True, False, ButtonType.accelCruise, False), button_enable=True) is True


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8"])
def test_set_buttons_do_not_toggle_mads_while_acc_controls(mads_for, fingerprint):
  mads = mads_for(fingerprint)
  _step(mads, _car_state(True, False, ButtonType.accelCruise, True))
  assert mads.enabled

  _step(mads, _car_state(True, True, ButtonType.accelCruise, True))
  assert not mads.selfdrive.events_sp.has(EventNameSP.lkasDisable)
  assert mads.enabled

  _step(mads, _car_state(True, True, ButtonType.decelCruise, True))
  assert not mads.selfdrive.events_sp.has(EventNameSP.lkasDisable)
  assert mads.enabled

  assert _step(mads, _car_state(True, True, ButtonType.decelCruise, False), button_enable=True) is True


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8"])
def test_acc_status_appearing_does_not_arm_mads_and_dropping_cancels(mads_for, fingerprint):
  mads = mads_for(fingerprint)
  mads.selfdrive.CS_prev.cruiseState.available = False
  _step(mads, _car_state(True, False))
  assert not mads.selfdrive.events_sp.has(EventNameSP.lkasEnable)
  assert not mads.enabled

  _step(mads, _car_state(True, False, ButtonType.accelCruise, True))
  assert mads.enabled

  _step(mads, _car_state(False, False))
  assert mads.selfdrive.events_sp.has(EventNameSP.lkasDisable)
  assert not mads.enabled


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8"])
def test_mads_off_keeps_set_buttons_on_the_long_path(mads_for, fingerprint):
  mads = mads_for(fingerprint, mads_on=False)
  _step(mads, _car_state(True, False, ButtonType.accelCruise, True))
  assert not mads.selfdrive.events_sp.has(EventNameSP.lkasEnable)
  assert not mads.enabled

  assert _step(mads, _car_state(True, False, ButtonType.accelCruise, False), button_enable=True) is True


def test_spd_plus_that_arms_mads_is_not_a_cruise_resume():
  # Cold press, MADS still off.
  assert spd_plus_arms_mads("vinfast", ButtonType.accelCruise, False, False, True, False)
  # Release frame right after the arm: MADS is already on, but the long-engage
  # suppress flag is still set, so this edge belongs to the same gesture.
  assert spd_plus_arms_mads("vinfast", ButtonType.accelCruise, False, True, True, True)


def test_spd_plus_once_mads_is_on_stays_a_cruise_resume():
  assert not spd_plus_arms_mads("vinfast", ButtonType.accelCruise, False, True, True, False)


def test_spd_plus_while_acc_is_controlling_stays_a_cruise_resume():
  assert not spd_plus_arms_mads("vinfast", ButtonType.accelCruise, True, False, True, False)


def test_spd_plus_with_mads_turned_off_stays_a_cruise_resume():
  assert not spd_plus_arms_mads("vinfast", ButtonType.accelCruise, False, False, False, False)


def test_resume_button_and_other_brands_stay_a_cruise_resume():
  assert not spd_plus_arms_mads("vinfast", ButtonType.resumeCruise, False, False, True, False)
  assert not spd_plus_arms_mads("toyota", ButtonType.accelCruise, False, False, True, False)


def test_scam_fault_keeps_cruise_available_when_main_on_and_sets_acc_faulted():
  assert cruise_available(1, 7) is True
  assert acc_faulted(7) is True
  assert cruise_available(0, 7) is False
  assert cruise_available(1, 3) is True
  assert acc_faulted(3) is False


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8", "VINFAST_VF9"])
def test_scam_acc_fault_disables_long_but_keeps_and_arms_mads(mads_for, fingerprint):
  mads = mads_for(fingerprint)
  sd = mads.selfdrive
  sd.state_machine = SelfdriveStateMachine()

  def step_with_long(cs, extra_events=()):
    sd.events.clear()
    sd.events_sp.clear()
    for ev in extra_events:
      sd.events.add(ev)
    mads.suppress_vinfast_long_engage(sd.events, cs)
    sd.enabled, sd.active = sd.state_machine.update(sd.events)
    mads.update(cs)
    sd.CS_prev = cs

  # Both OP-long and MADS active before SCAM faults.
  step_with_long(_car_state(True, False, ButtonType.accelCruise, True))
  step_with_long(_car_state(True, False, ButtonType.accelCruise, False), (EventName.buttonEnable,))
  step_with_long(_car_state(True, True), (EventName.pcmEnable,))
  assert sd.enabled and mads.enabled and mads.active

  # SCAM enters mode 7 (accFaulted) while ACC main stays on: car_specific emits
  # accFaulted without pcmDisable, so long drops with IMMEDIATE_DISABLE while MADS stays.
  prev_cnt = sd.events.event_counters[EventName.accFaulted]
  step_with_long(_car_state(True, False), (EventName.accFaulted,))
  assert not sd.enabled
  assert mads.enabled and mads.active
  assert sd.events.has(EventName.accFaulted)
  assert sd.events.event_counters[EventName.accFaulted] == prev_cnt
  assert ET.IMMEDIATE_DISABLE in sd.state_machine.current_alert_types

  # Disarm MADS with SET-, then re-arm MADS with SET+ while SCAM stays faulted.
  step_with_long(_car_state(True, False, ButtonType.decelCruise, True), (EventName.accFaulted,))
  step_with_long(_car_state(True, False, ButtonType.decelCruise, False), (EventName.accFaulted, EventName.buttonEnable))
  assert not mads.enabled and not sd.enabled

  step_with_long(_car_state(True, False, ButtonType.accelCruise, True), (EventName.accFaulted,))
  step_with_long(_car_state(True, False, ButtonType.accelCruise, False), (EventName.accFaulted, EventName.buttonEnable))
  assert mads.enabled and mads.active
  assert not sd.enabled

  # Second SET+ tries OP-long: blocked by accFaulted (NO_ENTRY), MADS stays active.
  step_with_long(_car_state(True, False, ButtonType.accelCruise, True), (EventName.accFaulted,))
  step_with_long(_car_state(True, False, ButtonType.accelCruise, False), (EventName.accFaulted, EventName.buttonEnable))
  assert not sd.enabled
  assert mads.enabled and mads.active
  assert ET.NO_ENTRY in sd.state_machine.current_alert_types


def test_scam_acc_fault_still_allows_mads_brake_pause_resume(monkeypatch):
  monkeypatch.setattr("openpilot.sunnypilot.mads.mads.Params", _DiskParams)
  sd = _Selfdrive("VINFAST_VF9", mads_on=True)
  sd.params.get = lambda key, **_kw: 1 if key == "MadsSteeringMode" else 0
  sd.state_machine = SelfdriveStateMachine()
  mads = ModularAssistiveDrivingSystem(sd)

  def step(cs, extra_events=()):
    sd.events.clear()
    sd.events_sp.clear()
    for ev in extra_events:
      sd.events.add(ev)
    mads.suppress_vinfast_long_engage(sd.events, cs)
    sd.enabled, sd.active = sd.state_machine.update(sd.events)
    mads.update(cs)
    sd.CS_prev = cs

  step(_car_state(True, False, ButtonType.accelCruise, True), (EventName.accFaulted,))
  assert mads.enabled and mads.active

  # Brake pauses MADS.
  step(_car_state(True, False), (EventName.accFaulted, EventName.pedalPressed))
  assert mads.enabled and not mads.active

  # Releasing brake resumes MADS even though accFaulted is still present.
  step(_car_state(True, False), (EventName.accFaulted,))
  assert mads.enabled and mads.active


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF7_PLUS", "VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF8_PLUS", "VINFAST_VF9"])
def test_carstate_gear_from_chassis_can_0x425(fingerprint):
  CP = vf_interface.CarInterface.get_non_essential_params(fingerprint)
  CP_SP = structs.CarParamsSP()
  cs = vf_carstate.CarState(CP, CP_SP)
  parsers = cs.get_can_parsers(CP, CP_SP)
  cp_chassis = parsers[Bus.chassis]
  assert "VCU_AVAS_GearPosition_ECU" in cp_chassis.vl
  assert cp_chassis.message_states[0x425].ignore_alive is True

  # Before any 0x425 frame arrives, keep safe drive fallback.
  ret, _ = cs.update(parsers)
  assert ret.gearShifter == GearShifter.drive

  packer = CANPacker(cp_chassis.dbc_name)
  t = 1_000_000_000
  for raw_val, expected in [
    (0, GearShifter.unknown),
    (1, GearShifter.reverse),
    (2, GearShifter.neutral),
    (3, GearShifter.drive),
    (4, GearShifter.park),
    (5, GearShifter.unknown),
    (7, GearShifter.unknown),
  ]:
    t += 40_000_000
    addr, dat, bus = packer.make_can_msg("VCU_AVAS_GearPosition_ECU", 0, {"ActualGearShiftPosition": raw_val})
    cp_chassis.update([(t, [(addr, dat, bus)])])
    ret, _ = cs.update(parsers)
    assert ret.gearShifter == expected


@pytest.mark.parametrize("fingerprint", ["VINFAST_VF6", "VINFAST_VF8", "VINFAST_VF9"])
def test_reverse_gear_pauses_mads_and_resumes_in_drive(mads_for, fingerprint):
  mads = mads_for(fingerprint)
  sd = mads.selfdrive
  sd.state_machine = SelfdriveStateMachine()

  def step(gear, v_ego=0.0, button=None, pressed=False, extra_events=()):
    cs = _car_state(True, False, button, pressed)
    cs.gearShifter = gear
    cs.vEgo = v_ego
    sd.events.clear()
    sd.events_sp.clear()
    if gear != GearShifter.drive:
      sd.events.add(EventName.wrongGear)
    if gear == GearShifter.reverse:
      sd.events.add(EventName.reverseGear)
    for ev in extra_events:
      sd.events.add(ev)
    mads.suppress_vinfast_long_engage(sd.events, cs)
    sd.enabled, sd.active = sd.state_machine.update(sd.events)
    mads.update(cs)
    sd.CS_prev = cs

  # Engage both OP-long and MADS in D.
  step(GearShifter.drive, 10.0, ButtonType.accelCruise, True)
  step(GearShifter.drive, 10.0, ButtonType.accelCruise, False, (EventName.buttonEnable,))
  step(GearShifter.drive, 10.0, extra_events=(EventName.pcmEnable,))
  assert sd.enabled and mads.enabled and mads.active

  # Shift into R: OP-long disengages immediately, MADS pauses (latActive=False), even at > 2.5 m/s.
  step(GearShifter.reverse, 0.0)
  assert not sd.enabled
  assert mads.enabled and not mads.active
  assert sd.events_sp.has(EventNameSP.silentReverseGear)

  step(GearShifter.reverse, 4.0)
  assert mads.enabled and not mads.active

  # Shift back to D: MADS resumes automatically, OP-long stays off.
  step(GearShifter.drive, 0.0)
  assert not sd.enabled
  assert mads.enabled and mads.active

  # Shift to P at standstill: MADS pauses silently, resumes in D.
  step(GearShifter.park, 0.0)
  assert mads.enabled and not mads.active
  step(GearShifter.drive, 0.0)
  assert mads.enabled and mads.active

  # SET- while paused in R still disarms MADS completely.
  step(GearShifter.reverse, 0.0)
  assert mads.enabled and not mads.active
  step(GearShifter.reverse, 0.0, ButtonType.decelCruise, True)
  assert not mads.enabled and not mads.active

  # Pressing SET+ while in R puts MADS in paused (no steering) until shifted to D.
  step(GearShifter.reverse, 0.0, ButtonType.accelCruise, True)
  assert mads.enabled and not mads.active
  step(GearShifter.drive, 0.0)
  assert mads.enabled and mads.active


