from cereal import car, custom

from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import VCruiseHelper
from openpilot.selfdrive.car import vf_car_set_speed as choice


def test_only_vf8_and_vf9():
  assert choice.applies_to("VINFAST_VF8")
  assert choice.applies_to("VINFAST_VF9")
  assert choice.applies_to("VINFAST_VF8_ECO")
  assert not choice.applies_to("VINFAST_VF6")
  assert not choice.applies_to("VINFAST_VF8_PLUS")
  assert not choice.applies_to("VINFAST_VF7")


def test_vf8_follows_the_car():
  CP = car.CarParams(brand="vinfast", carFingerprint="VINFAST_VF8", pcmCruise=False)
  CP_SP = custom.CarParamsSP(pcmCruiseSpeed=True)
  helper = VCruiseHelper(CP, CP_SP)
  assert helper._vf8_vf9
  assert not helper.vf6_platform

  CS = car.CarState(cruiseState={"available": True, "speed": 20.0, "speedCluster": 20.0})
  helper.update_v_cruise(CS, enabled=True, is_metric=True)
  assert helper.v_cruise_kph == 20.0 * CV.MS_TO_KPH


def test_vf9_follows_the_car():
  CP = car.CarParams(brand="vinfast", carFingerprint="VINFAST_VF9", pcmCruise=False)
  helper = VCruiseHelper(CP, custom.CarParamsSP(pcmCruiseSpeed=True))
  CS = car.CarState(cruiseState={"available": True, "speed": 25.0, "speedCluster": 25.0})
  helper.update_v_cruise(CS, enabled=True, is_metric=True)
  assert helper.v_cruise_kph == 25.0 * CV.MS_TO_KPH

