#!/usr/bin/env python3
import math
import threading
import time
from numbers import Number

import numpy as np

from cereal import car, log
import cereal.messaging as messaging
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process, DT_CTRL, Priority, Ratekeeper
from openpilot.common.swaglog import cloudlog

from opendbc.car.car_helpers import interfaces
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
from openpilot.selfdrive.controls.lib.lane_centering import LaneCenteringController
from openpilot.selfdrive.controls.lib.vf_curve_guard import CurveGuard, curve_offset_fade
from openpilot.selfdrive.controls.lib.vf_stop_straight import StopStraight
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle, STEER_ANGLE_SATURATION_THRESHOLD
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.radar_path_nudge import RadarPathNudge, lanes_from_model
from openpilot.selfdrive.locationd.helpers import PoseCalibrator, Pose

from openpilot.sunnypilot.modeld_v2.modeld_base import ModelStateBase
from openpilot.sunnypilot.models.helpers import get_active_bundle, get_lat_smooth_seconds
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt

State = log.SelfdriveState.OpenpilotState
LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

# Custom-model curvature: +5% winding, -5% sharp turn (steer > 150 deg)
# Applied to PMV2, TCPMV3 (The Cool Peoples Model v3), FM (Firehose Model),
# and OPMV3 (Off Policy Model v3).
CURVATURE_TUNE_MODELS = {"PMV2", "TCPMV3", "FM", "OPMV3"}
PMV2_WINDING_CURVATURE_BOOST = 1.05
PMV2_SHARP_STEER_DEG = 150.0
PMV2_SHARP_CURVATURE_SCALE = 0.95
PMV2_WINDING_KAPPA_MIN = 0.004
PMV2_WINDING_KAPPA_MAX = 0.05
PMV2_WINDING_MIN_SPEED_KPH = 15.0
PMV2_WINDING_MAX_STEER_DEG = 80.0


def _pmv2_is_winding_road(steer_deg: float, abs_kappa: float, v_ego_kph: float) -> bool:
  return (abs(steer_deg) < PMV2_WINDING_MAX_STEER_DEG and
          PMV2_WINDING_KAPPA_MIN <= abs_kappa <= PMV2_WINDING_KAPPA_MAX and
          v_ego_kph >= PMV2_WINDING_MIN_SPEED_KPH)


def _pmv2_adjust_curvature(curvature: float, steer_deg: float, v_ego_kph: float) -> float:
  if abs(steer_deg) > PMV2_SHARP_STEER_DEG:
    return curvature * PMV2_SHARP_CURVATURE_SCALE
  if _pmv2_is_winding_road(steer_deg, abs(curvature), v_ego_kph):
    return curvature * PMV2_WINDING_CURVATURE_BOOST
  return curvature


ACTUATOR_FIELDS = tuple(car.CarControl.Actuators.schema.fields.keys())


class Controls(ControlsExt, ModelStateBase):
  def __init__(self) -> None:
    self.params = Params()
    cloudlog.info("controlsd is waiting for CarParams")
    self.CP = messaging.log_from_bytes(self.params.get("CarParams", block=True), car.CarParams)
    cloudlog.info("controlsd got CarParams")

    # Initialize sunnypilot controlsd extension and base model state
    ControlsExt.__init__(self, self.CP, self.params)
    ModelStateBase.__init__(self)

    self.CI = interfaces[self.CP.carFingerprint](self.CP, self.CP_SP)

    sm_services = ['liveParameters', 'liveTorqueParameters', 'modelV2', 'selfdriveState',
                   'liveCalibration', 'livePose', 'longitudinalPlan', 'lateralManeuverPlan', 'carState', 'carOutput',
                   'driverMonitoringState', 'onroadEvents', 'driverAssistance', 'liveDelay'] + self.sm_services_ext
    # VF8/VF9: adjacent-lane radar path nudge needs raw tracks.
    self.radar_nudge = RadarPathNudge(self.CP.carFingerprint)
    if self.radar_nudge.enabled:
      sm_services = sm_services + ['liveTracks']
    self.sm = messaging.SubMaster(sm_services, poll='selfdriveState')
    self.pm = messaging.PubMaster(['carControl', 'controlsState'] + self.pm_services_ext)

    self.steer_limited_by_safety = False
    self.curvature = 0.0
    self.desired_curvature = 0.0
    self.lane_centering = LaneCenteringController()
    self.curve_guard = CurveGuard() if self.CP.brand == "vinfast" else None
    self.stop_straight = StopStraight() if self.CP.brand == "vinfast" else None

    active_bundle = get_active_bundle(self.params)
    self.use_curvature_tune_model = (
      active_bundle is not None and active_bundle.internalName in CURVATURE_TUNE_MODELS
    )
    self.lat_smooth_seconds = get_lat_smooth_seconds(active_bundle)

    self.pose_calibrator = PoseCalibrator()
    self.calibrated_pose: Pose | None = None

    self.LoC = LongControl(self.CP, self.CP_SP)
    self.VM = VehicleModel(self.CP)
    self.LaC: LatControl
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      self.LaC = LatControlAngle(self.CP, self.CP_SP, self.CI, DT_CTRL)
    elif self.CP.lateralTuning.which() == 'pid':
      self.LaC = LatControlPID(self.CP, self.CP_SP, self.CI, DT_CTRL)
    elif self.CP.lateralTuning.which() == 'torque':
      self.LaC = LatControlTorque(self.CP, self.CP_SP, self.CI, DT_CTRL)

    self.LaC = ControlsExt.initialize_lateral_control(self, self.LaC, self.CI, DT_CTRL)

  def update(self):
    self.sm.update(15)
    if self.sm.updated["liveCalibration"]:
      self.pose_calibrator.feed_live_calib(self.sm['liveCalibration'])
    if self.sm.updated["livePose"]:
      device_pose = Pose.from_live_pose(self.sm['livePose'])
      self.calibrated_pose = self.pose_calibrator.build_calibrated_pose(device_pose)

  def state_control(self):
    CS = self.sm['carState']

    # Update VehicleModel
    lp = self.sm['liveParameters']
    x = max(lp.stiffnessFactor, 0.1)
    sr = max(lp.steerRatio, 0.1)
    self.VM.update_params(x, sr)

    steer_angle_without_offset = math.radians(CS.steeringAngleDeg - lp.angleOffsetDeg)
    self.curvature = -self.VM.calc_curvature(steer_angle_without_offset, CS.vEgo, lp.roll)

    # Update Torque Params
    if self.CP.lateralTuning.which() == 'torque':
      torque_params = self.sm['liveTorqueParameters']
      if self.sm.all_checks(['liveTorqueParameters']) and torque_params.useParams:
        self.LaC.update_live_torque_params(torque_params.latAccelFactorFiltered, torque_params.latAccelOffsetFiltered,
                                           torque_params.frictionCoefficientFiltered)

        self.LaC.extension.update_limits()

      self.LaC.extension.update_model_v2(self.sm['modelV2'])

      self.LaC.extension.update_lateral_lag(self.lat_delay)

    long_plan = self.sm['longitudinalPlan']
    model_v2 = self.sm['modelV2']

    CC = car.CarControl.new_message()
    CC.enabled = self.sm['selfdriveState'].enabled

    # Check which actuators can be enabled
    standstill = abs(CS.vEgo) <= max(self.CP.minSteerSpeed, 0.3) or CS.standstill

    # Get which state to use for active lateral control
    _lat_active = self.get_lat_active(self.sm)

    CC.latActive = _lat_active and not CS.steerFaultTemporary and not CS.steerFaultPermanent and \
                   (not standstill or self.CP.steerAtStandstill) and \
                   not any(e.overrideLateral for e in self.sm['onroadEvents'])
    CC.longActive = CC.enabled and not any(e.overrideLongitudinal for e in self.sm['onroadEvents']) and \
                    (self.CP.openpilotLongitudinalControl or not self.CP_SP.pcmCruiseSpeed)

    actuators = CC.actuators
    actuators.longControlState = self.LoC.long_control_state

    # Enable blinkers while lane changing
    if model_v2.meta.laneChangeState != LaneChangeState.off:
      CC.leftBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.left
      CC.rightBlinker = model_v2.meta.laneChangeDirection == LaneChangeDirection.right

    if not CC.latActive:
      self.LaC.reset()
      self.lane_centering.reset()
      if self.curve_guard is not None:
        self.curve_guard.reset()
    if not CC.longActive:
      self.LoC.reset()

    # accel PID loop
    pid_accel_limits = self.CI.get_pid_accel_limits(self.CP, self.CP_SP, CS.vEgo, CS.vCruise * CV.KPH_TO_MS)
    self.LoC.vf_pitch = float(self.calibrated_pose.orientation.y) if self.calibrated_pose is not None else None
    accel_cmd = float(self.LoC.update(CC.longActive, CS, long_plan.aTarget, long_plan.shouldStop, pid_accel_limits))
    # VF9: light accel bias only. Avoid large brake gain — it made stops start too early.
    if self.CP.brand == "vinfast" and getattr(self.CP, "carFingerprint", "") == "VINFAST_VF9":
      if accel_cmd < 0:
        accel_cmd *= 1.05
      elif accel_cmd > 0:
        accel_cmd *= 1.08
    actuators.accel = accel_cmd

    # Steering PID loop and lateral MPC
    # Reset desired curvature to current to avoid violating the limits on engage
    if self.sm.valid['lateralManeuverPlan']:
      new_desired_curvature = self.sm['lateralManeuverPlan'].desiredCurvature if CC.latActive else self.curvature
    else:
      new_desired_curvature = model_v2.action.desiredCurvature if CC.latActive else self.curvature
    v_ego_kph = CS.vEgo * CV.MS_TO_KPH

    if self.use_curvature_tune_model and CC.latActive:
      new_desired_curvature = _pmv2_adjust_curvature(
        new_desired_curvature, CS.steeringAngleDeg, v_ego_kph,
      )

    # vf: LaneCenterOffset only on straights; in a bend an offset toward the inside pushes the car over the line
    lane_center_offset = self.lane_center_offset
    if self.curve_guard is not None:
      lane_center_offset *= curve_offset_fade(new_desired_curvature)
    new_desired_curvature = self.lane_centering.update(
      new_desired_curvature, model_v2, CS.vEgo,
      self.lane_centering_enabled,
      lane_center_offset,
      self.lane_centering_e2e_authority,
      CC.latActive,
      bool(self.sm.all_checks(['modelV2'])),
    )

    # vf: keep the body off the inside lane line in curves (the big models cut them)
    if self.curve_guard is not None:
      new_desired_curvature = self.curve_guard.update(
        new_desired_curvature, model_v2, CS.vEgo, CC.latActive,
        blinker=bool(CS.leftBlinker or CS.rightBlinker),
      )

    # Apply lateral offset adjustment for VinFast to shift path left
    # Negative curvature = turn left (shift path left), Positive = turn right (shift path right)
    # Skip when vision lane centering is on so the two biases do not fight.
    if self.CP.brand == "vinfast" and CC.latActive and not self.use_curvature_tune_model and not self.lane_centering_enabled:
      v_ego = max(float(CS.vEgo), 0.0)
      v_ego_kph = v_ego * CV.MS_TO_KPH  # Convert to km/h for threshold checks
      
      # Only apply offset when v_ego < 60 km/h
      if v_ego_kph < 60.0:
        # Different max offsets for different speed ranges
        if v_ego_kph < 20.0:
          offset_max = -0.0015  # Stronger left bias below 20 km/h
        elif v_ego_kph < 40.0:
          offset_max = -0.001  # Moderate left bias between 20-40 km/h
        else:
          # Exponential decay from -0.0004 to zero between 40-60 km/h
          v_scale_kph = 10.0  # km/h, controls decay rate (smaller = faster decay)
          v_normalized = (v_ego_kph - 40.0) / (60.0 - 40.0)  # 0 at 40 km/h, 1 at 60 km/h
          offset_max = -0.0005 * math.exp(-v_normalized * (40.0 / v_scale_kph))
        
        # Apply constant offset below 40 km/h, exponential fade above 40 km/h
        if v_ego_kph < 40.0:
          base_offset = offset_max  # Constant offset below 40 km/h
        else:
          base_offset = offset_max  # Already calculated exponential decay above
        
        # Fade out the offset when already turning (avoid adding bias in tighter curves)
        curv_scale = 0.002
        fade = math.exp(-abs(float(new_desired_curvature)) / curv_scale)
        lateral_offset_curvature = base_offset * fade

        new_desired_curvature = new_desired_curvature + lateral_offset_curvature

    # VF8/VF9: width-aware radar path nudge (separate from static VF bias).
    if self.radar_nudge.enabled:
      if not CC.latActive:
        self.radar_nudge.reset()
        radar_nudge_kappa = 0.0
      else:
        path_x = path_y = None
        pos = model_v2.position
        if len(pos.x) >= 2 and len(pos.y) >= 2:
          path_x = np.asarray(pos.x, dtype=float)
          path_y = np.asarray(pos.y, dtype=float)
        points = self.sm['liveTracks'].points if self.sm.valid['liveTracks'] else []
        lane_changing = model_v2.meta.laneChangeState != LaneChangeState.off
        radar_nudge_kappa = self.radar_nudge.update(
          points, CS.vEgo, float(new_desired_curvature),
          path_x=path_x, path_y=path_y,
          lat_active=CC.latActive, lane_changing=lane_changing,
          lanes=lanes_from_model(model_v2) if self.radar_nudge.infocan else None,
        )
      new_desired_curvature = new_desired_curvature + radar_nudge_kappa

    # vf: wheel straight when the car stops (braking to a stop / stopped), not while it drives slow
    if self.stop_straight is not None:
      new_desired_curvature = self.stop_straight.update(
        new_desired_curvature, CS.vEgo, CS.aEgo, CS.standstill, CC.latActive,
        blinker=bool(CS.leftBlinker or CS.rightBlinker), steering_pressed=bool(CS.steeringPressed),
      )

    self.desired_curvature, curvature_limited = clip_curvature(CS.vEgo, self.desired_curvature, new_desired_curvature, lp.roll)

    actuators.curvature = self.desired_curvature
    lat_delay = float(self.sm["liveDelay"].lateralDelay) + self.lat_smooth_seconds
    steer, steeringAngleDeg, lac_log = self.LaC.update(CC.latActive, CS, self.VM, lp,
                                                       self.steer_limited_by_safety, self.desired_curvature,
                                                       self.calibrated_pose, curvature_limited, lat_delay)
    actuators.torque = float(steer)
    actuators.steeringAngleDeg = float(steeringAngleDeg)
    # Ensure no NaNs/Infs
    for p in ACTUATOR_FIELDS:
      attr = getattr(actuators, p)
      if not isinstance(attr, Number):
        continue

      if not math.isfinite(attr):
        cloudlog.error(f"actuators.{p} not finite {actuators.to_dict()}")
        setattr(actuators, p, 0.0)

    return CC, lac_log

  def publish(self, CC, lac_log):
    CS = self.sm['carState']

    # Orientation and angle rates can be useful for carcontroller
    # Only calibrated (car) frame is relevant for the carcontroller
    CC.currentCurvature = self.curvature
    if self.calibrated_pose is not None:
      CC.orientationNED = self.calibrated_pose.orientation.xyz.tolist()
      CC.angularVelocity = self.calibrated_pose.angular_velocity.xyz.tolist()

    CC.cruiseControl.override = CC.enabled and not CC.longActive and (self.CP.openpilotLongitudinalControl or not self.CP_SP.pcmCruiseSpeed)
    CC.cruiseControl.cancel = CS.cruiseState.enabled and (not CC.enabled or not self.CP.pcmCruise)
    CC.cruiseControl.resume = CC.enabled and CS.cruiseState.standstill and not self.sm['longitudinalPlan'].shouldStop

    hudControl = CC.hudControl
    hudControl.setSpeed = float(CS.vCruiseCluster * CV.KPH_TO_MS)
    hudControl.speedVisible = CC.enabled
    hudControl.lanesVisible = CC.enabled
    hudControl.leadVisible = self.sm['longitudinalPlan'].hasLead
    hudControl.leadDistanceBars = self.sm['selfdriveState'].personality.raw + 1
    hudControl.visualAlert = self.sm['selfdriveState'].alertHudVisual

    hudControl.rightLaneVisible = True
    hudControl.leftLaneVisible = True
    if self.sm.valid['driverAssistance']:
      hudControl.leftLaneDepart = self.sm['driverAssistance'].leftLaneDeparture
      hudControl.rightLaneDepart = self.sm['driverAssistance'].rightLaneDeparture

    if self.get_lat_active(self.sm):
      CO = self.sm['carOutput']
      if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
        # Use brand-specific saturation threshold (20.0 for VinFast, 2.5 for others)
        saturation_threshold = 20.0 if self.CP.brand == "vinfast" else STEER_ANGLE_SATURATION_THRESHOLD
        self.steer_limited_by_safety = abs(CC.actuators.steeringAngleDeg - CO.actuatorsOutput.steeringAngleDeg) > \
                                              saturation_threshold
      else:
        self.steer_limited_by_safety = abs(CC.actuators.torque - CO.actuatorsOutput.torque) > 1e-2

    # TODO: both controlsState and carControl valids should be set by
    #       sm.all_checks(), but this creates a circular dependency

    # controlsState
    dat = messaging.new_message('controlsState')
    dat.valid = CS.canValid
    cs = dat.controlsState

    cs.curvature = self.curvature
    cs.longitudinalPlanMonoTime = self.sm.logMonoTime['longitudinalPlan']
    cs.lateralPlanMonoTime = self.sm.logMonoTime['modelV2']
    cs.desiredCurvature = self.desired_curvature
    cs.longControlState = self.LoC.long_control_state
    cs.upAccelCmd = float(self.LoC.pid.p)
    cs.uiAccelCmd = float(self.LoC.pid.i)
    cs.ufAccelCmd = float(self.LoC.pid.f)
    cs.forceDecel = bool((self.sm['driverMonitoringState'].alertLevel == log.DriverMonitoringState.AlertLevel.three) or
                         (self.sm['selfdriveState'].state == State.softDisabling))

    lat_tuning = self.CP.lateralTuning.which()
    if self.CP.steerControlType == car.CarParams.SteerControlType.angle:
      cs.lateralControlState.angleState = lac_log
    elif lat_tuning == 'pid':
      cs.lateralControlState.pidState = lac_log
    elif lat_tuning == 'torque':
      cs.lateralControlState.torqueState = lac_log

    self.pm.send('controlsState', dat)

    # carControl
    cc_send = messaging.new_message('carControl')
    cc_send.valid = CS.canValid
    cc_send.carControl = CC
    self.pm.send('carControl', cc_send)

  def params_thread(self, evt):
    while not evt.is_set():
      self.get_params_sp(self.sm)
      time.sleep(0.1)

  def run(self):
    rk = Ratekeeper(100, print_delay_threshold=None)
    e = threading.Event()
    t = threading.Thread(target=self.params_thread, args=(e,))
    try:
      t.start()
      while True:
        self.update()
        CC, lac_log = self.state_control()
        self.publish(CC, lac_log)
        self.run_ext(self.sm, self.pm)
        rk.monitor_time()
    finally:
      e.set()
      t.join()


def main():
  config_realtime_process(4, Priority.CTRL_HIGH)
  controls = Controls()
  controls.run()


if __name__ == "__main__":
  main()
