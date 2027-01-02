import numpy as np
from cereal import car
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.common.pid import PIDController
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.vf_limo_stop import VfLimoStop
from openpilot.selfdrive.controls.lib.vf_limo_start import VfLimoRelease, grade_of

CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

LongCtrlState = car.CarControl.Actuators.LongControlState


def long_control_state_trans(CP, CP_SP, active, long_control_state, v_ego,
                             should_stop, brake_pressed, cruise_standstill):
  # Gas Interceptor
  cruise_standstill = cruise_standstill and not CP_SP.enableGasInterceptor

  stopping_condition = should_stop
  starting_condition = (not should_stop and
                        not cruise_standstill and
                        not brake_pressed)
  started_condition = v_ego > CP.vEgoStarting

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      if not starting_condition:
        long_control_state = LongCtrlState.stopping
      else:
        if starting_condition and CP.startingState:
          long_control_state = LongCtrlState.starting
        else:
          long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition and CP.startingState:
        long_control_state = LongCtrlState.starting
      elif starting_condition:
        long_control_state = LongCtrlState.pid

    elif long_control_state in [LongCtrlState.starting, LongCtrlState.pid]:
      if stopping_condition:
        long_control_state = LongCtrlState.stopping
      elif started_condition:
        long_control_state = LongCtrlState.pid
  return long_control_state

class LongControl:
  def __init__(self, CP, CP_SP):
    self.CP = CP
    self.CP_SP = CP_SP
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController((CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV),
                             (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             rate=1 / DT_CTRL)
    self.last_output_accel = 0.0
    # VinFast: ease the brake off as the car rolls to a stop, then hold (see vf_limo_stop)
    self.vf_limo = VfLimoStop(DT_CTRL) if CP.brand == "vinfast" else None
    # VinFast: ease the standstill hold off and a light startAccel (see vf_limo_start, switch, off by default)
    self.vf_release = VfLimoRelease(DT_CTRL) if CP.brand == "vinfast" else None
    self.vf_pitch = None  # calibrated pitch, set by controlsd each frame

  def reset(self):
    self.pid.reset()

  def update(self, active, CS, a_target, should_stop, accel_limits):
    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    self.long_control_state = long_control_state_trans(self.CP, self.CP_SP, active, self.long_control_state, CS.vEgo,
                                                       should_stop, CS.brakePressed,
                                                       CS.cruiseState.standstill)
    if self.vf_limo is not None and self.long_control_state != LongCtrlState.stopping:
      self.vf_limo.reset()
    grade = grade_of(self.vf_pitch)
    if self.vf_release is not None:
      self.vf_release.poll()
      if self.long_control_state != LongCtrlState.stopping:
        self.vf_release.reset()
    release = None
    if self.vf_release is not None and self.long_control_state == LongCtrlState.stopping:
      release = self.vf_release.hold(self.last_output_accel, should_stop=should_stop, standstill=CS.standstill,
                                     grade=grade, stop_accel=self.CP.stopAccel)

    if self.long_control_state == LongCtrlState.off:
      self.reset()
      output_accel = 0.

    elif release is not None:
      output_accel = release
      self.reset()

    elif self.long_control_state == LongCtrlState.stopping and self.vf_limo is not None:
      output_accel = self.vf_limo.update(self.last_output_accel, a_target, v_ego=CS.vEgo, standstill=CS.standstill,
                                         stop_accel=self.CP.stopAccel, stopping_decel_rate=self.CP.stoppingDecelRate)
      self.reset()

    elif self.long_control_state == LongCtrlState.stopping:
      output_accel = self.last_output_accel
      if output_accel > self.CP.stopAccel:
        output_accel = min(output_accel, 0.0)
        output_accel -= self.CP.stoppingDecelRate * DT_CTRL
      self.reset()

    elif self.long_control_state == LongCtrlState.starting:
      output_accel = self.CP.startAccel
      if self.vf_release is not None:
        output_accel = self.vf_release.start_accel(output_accel, grade)
      self.reset()

    else:  # LongCtrlState.pid
      error = a_target - CS.aEgo
      output_accel = self.pid.update(error, speed=CS.vEgo,
                                     feedforward=a_target)

    self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
    return self.last_output_accel
