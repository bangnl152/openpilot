#!/usr/bin/env python3
from cereal import car, custom
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import Priority, config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.ldw import LaneDepartureWarning
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
import cereal.messaging as messaging

# longitudinalPlan / longitudinalPlanSP inputs, then driverAssistance inputs.
_PLAN_INPUTS = ('carState', 'controlsState', 'selfdriveState', 'radarState')
_ASSIST_INPUTS = ('carState', 'carControl', 'modelV2', 'liveParameters')


def input_faults(sm, services):
  faults = []
  seen = set()
  for name in services:
    if name in seen or sm.all_checks([name]):
      seen.add(name)
      continue
    seen.add(name)
    why = []
    if not sm.alive[name]:
      why.append('alive')
    if not sm.freq_ok[name]:
      why.append('freq')
    if not sm.valid[name]:
      why.append('valid')
    faults.append(f"{name}({'+'.join(why) or 'check'})")
  return faults


def main():
  config_realtime_process(5, Priority.CTRL_LOW)

  cloudlog.info("plannerd is waiting for CarParams")
  params = Params()
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("plannerd got CarParams: %s", CP.brand)

  cloudlog.info("plannerd is waiting for CarParamsSP")
  CP_SP = messaging.log_from_bytes(params.get("CarParamsSP", block=True), custom.CarParamsSP)
  cloudlog.info("plannerd got CarParamsSP")

  gps_location_service = get_gps_location_service(params)
  ignore_services = ["liveMapDataSP", gps_location_service]

  ldw = LaneDepartureWarning()
  longitudinal_planner = LongitudinalPlanner(CP, CP_SP)
  pm = messaging.PubMaster(['longitudinalPlan', 'driverAssistance', 'longitudinalPlanSP'])
  sm = messaging.SubMaster(['carControl', 'carState', 'controlsState', 'liveParameters', 'radarState', 'modelV2', 'selfdriveState',
                            'liveMapDataSP', 'carStateSP', gps_location_service],
                           poll='modelV2', ignore_alive=ignore_services, ignore_avg_freq=ignore_services,
                           ignore_valid=ignore_services)
  # The SubMaster socket conflates, which drops cruise +/- edges when the loop is late.
  car_state_sock = messaging.sub_sock('carState')

  inputs_ok = True
  while True:
    sm.update()
    for evt in messaging.drain_sock(car_state_sock):
      longitudinal_planner.sla.update_car_state(evt.carState)
    if sm.updated['modelV2']:
      longitudinal_planner.update(sm)
      longitudinal_planner.publish(sm, pm)

      ldw.update(sm.frame, sm['modelV2'], sm['carState'], sm['carControl'])
      msg = messaging.new_message('driverAssistance')
      msg.valid = sm.all_checks(list(_ASSIST_INPUTS))
      msg.driverAssistance.leftLaneDeparture = ldw.left
      msg.driverAssistance.rightLaneDeparture = ldw.right
      pm.send('driverAssistance', msg)

      ok = sm.all_checks(list(_PLAN_INPUTS)) and msg.valid
      if ok != inputs_ok:
        if ok:
          cloudlog.info("plannerd inputs recovered")
        else:
          cloudlog.error("plannerd inputs invalid: %s", ", ".join(input_faults(sm, _PLAN_INPUTS + _ASSIST_INPUTS)))
        inputs_ok = ok


if __name__ == "__main__":
  main()
