"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from pathlib import Path

from openpilot.common.params import Params
from openpilot.selfdrive.car.vf_car_set_speed import car_set_speed_enabled, set_car_set_speed
from opendbc.car.vinfast.steer_torque import adaptive_torque_enabled, set_adaptive_torque
from openpilot.selfdrive.controls.lib.vf_curve_guard import curve_guard_enabled, set_curve_guard
from openpilot.selfdrive.controls.lib.vf_stop_straight import set_stop_straight, stop_straight_enabled
from openpilot.selfdrive.controls.lib.vf_limo_start import limo_start_enabled, set_limo_start
from openpilot.common.vf_switch import (comfort_can_enabled, cpu_freq_guard_enabled, jetlink_lan_ahead_enabled, set_comfort_can,
                                        set_cpu_freq_guard, set_jetlink_lan_ahead)
from openpilot.selfdrive.ui.vf_quiet_blip import quiet_blip_enabled, set_quiet_blip
from openpilot.selfdrive.controls.lib.vn_follow import set_vn_follow, vn_follow_enabled
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp

PARAM = "VinFastReengage"
PARAM_PATH = Path("/data/params/d") / PARAM
TITLE = tr_noop("VinFast - Auto Reengage")
DESC = tr_noop(
  "Automatically resume after a full stop in traffic when the car ahead starts moving. "
  "Every VinFast uses the new stop-and-go latch. "
  "Turn this off if you want to press Resume / ACC yourself. The car will stay stopped "
  "at a light until you resume."
)
SET_SPEED_TITLE = tr_noop("VinFast - Car set speed")
SET_SPEED_DESC = tr_noop(
  "VF8 and VF9 follow the car's cruise set speed, the same way VF6 does. "
  "SET+ and SET- change the speed on the cluster, and qmpilot uses that number. "
  "Turn this off and qmpilot keeps its own set speed."
)
FOLLOW_TITLE = tr_noop("VinFast - VN follow distance")
FOLLOW_DESC = tr_noop(
  "Above 60 km/h, keep at least the legal gap (35, 55, 70, or 100 m). "
  "Turn this off to use only the personality gap."
)
CURVE_TITLE = tr_noop("VinFast - Curve guard")
CURVE_DESC = tr_noop(
  "In curves, keep the car's body off both lane lines when the model cuts or runs wide. "
  "Turn this off to let the model steer the curve on its own."
)
TORQUE_TITLE = tr_noop("VinFast - Adaptive torque")
TORQUE_DESC = tr_noop(
  "In a bend the model holds, raise the steering torque factor (up to 0.8 on VF8/VF9) so the wheel keeps up. "
  "Drops at once when you hold the wheel, and lets go with the blinker or a lane change. On by default."
)
LAN_AHEAD_TITLE = tr_noop("Jetlink - LAN datagrams + early warp")
LAN_AHEAD_DESC = tr_noop(
  "Over the LAN cable to a Jetson: frames go as UDP datagrams (a lost packet costs one frame instead of a TCP retransmit "
  "stall) and the image is sent before camerad publishes it (zoompilot's early warp). The Jetson needs "
  "JETLINK_DATAGRAMS_ANY_PEER=1; without it nothing changes. On by default; takes effect on the next drive."
)
CPU_TITLE = tr_noop("CPU frequency guard")
CPU_DESC = tr_noop(
  "Some boots cap the big CPU cores at 1.69 GHz and openpilot starts to lag. While driving, put them back "
  "to full speed when the CPU is not hot (checked every 30 s, never against real heat)."
)
QUIET_TITLE = tr_noop("VinFast - Mute short TAKE CONTROL")
QUIET_DESC = tr_noop(
  "No sound for a TAKE CONTROL IMMEDIATELY that clears by itself within 1 s (locationd / communication blip): "
  "openpilot keeps driving and the text still shows. A soft disable that lasts sounds as usual, then the disengage sound."
)
CLIMATE_TITLE = tr_noop("VinFast - Climate over CAN")
CLIMATE_DESC = tr_noop(
  "Let the comma send climate requests to the car (fan level, intake, temperature; nothing else) on the red panda, "
  "e.g. turn the row 3 fan off 30 s after the car starts. Off by default."
)
STOP_TITLE = tr_noop("VinFast - Straight wheel at stops")
STOP_DESC = tr_noop(
  "When the car brakes to a stop (a red light, behind another car) straighten the wheel and hold it straight. "
  "Pulling away, the wheel stays within about 10 deg and turns slowly up to 20 km/h, unless the blinker is on. "
  "Turn this off to let the model steer at stops."
)

LIMO_START_TITLE = tr_noop("VinFast - Limo start")
LIMO_START_DESC = tr_noop(
  "Pull away from a stop gently, like Creep mode: the brake eases off, the car creeps for a moment, then the "
  "throttle comes on smoothly. Behind a car that is still pulling away it coasts instead of braking again. "
  "On a hill the car's own hold stays until it goes. Off by default."
)


def _reengage_enabled() -> bool:
  """Default ON. Avoid Params.get_bool — a missing file reads as False."""
  try:
    val = Params().get(PARAM, return_default=True)
    if val is None:
      return True
    if isinstance(val, bool):
      return val
    return str(val).strip().lower() in ("1", "true")
  except Exception:
    try:
      return PARAM_PATH.read_text(encoding="utf-8").strip().lower() in ("1", "true")
    except OSError:
      return True


def _set_reengage(on: bool) -> None:
  try:
    Params().put_bool(PARAM, on)
    return
  except Exception:
    pass
  try:
    PARAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARAM_PATH.write_text("1" if on else "0", encoding="utf-8")
  except OSError:
    pass


class VinFastSettings(BrandSettings):
  def __init__(self):
    super().__init__()
    self.reengage_toggle = toggle_item_sp(
      lambda: tr(TITLE),
      description=lambda: tr(DESC),
      initial_state=_reengage_enabled(),
      callback=_set_reengage,
      enabled=lambda: not ui_state.engaged,
    )
    self.follow_toggle = toggle_item_sp(
      lambda: tr(FOLLOW_TITLE),
      description=lambda: tr(FOLLOW_DESC),
      initial_state=vn_follow_enabled(),
      callback=set_vn_follow,
      enabled=lambda: not ui_state.engaged,
    )
    self.curve_toggle = toggle_item_sp(
      lambda: tr(CURVE_TITLE),
      description=lambda: tr(CURVE_DESC),
      initial_state=curve_guard_enabled(),
      callback=set_curve_guard,
      enabled=lambda: not ui_state.engaged,
    )
    self.stop_toggle = toggle_item_sp(
      lambda: tr(STOP_TITLE),
      description=lambda: tr(STOP_DESC),
      initial_state=stop_straight_enabled(),
      callback=set_stop_straight,
      enabled=lambda: not ui_state.engaged,
    )
    self.limo_start_toggle = toggle_item_sp(
      lambda: tr(LIMO_START_TITLE),
      description=lambda: tr(LIMO_START_DESC),
      initial_state=limo_start_enabled(),
      callback=set_limo_start,
      enabled=lambda: not ui_state.engaged,
    )
    self.torque_toggle = toggle_item_sp(
      lambda: tr(TORQUE_TITLE),
      description=lambda: tr(TORQUE_DESC),
      initial_state=adaptive_torque_enabled(),
      callback=set_adaptive_torque,
      enabled=lambda: not ui_state.engaged,
    )
    self.cpu_toggle = toggle_item_sp(
      lambda: tr(CPU_TITLE),
      description=lambda: tr(CPU_DESC),
      initial_state=cpu_freq_guard_enabled(),
      callback=set_cpu_freq_guard,
      enabled=lambda: not ui_state.engaged,
    )
    self.quiet_toggle = toggle_item_sp(
      lambda: tr(QUIET_TITLE),
      description=lambda: tr(QUIET_DESC),
      initial_state=quiet_blip_enabled(),
      callback=set_quiet_blip,
      enabled=lambda: not ui_state.engaged,
    )
    self.set_speed_toggle = toggle_item_sp(
      lambda: tr(SET_SPEED_TITLE),
      description=lambda: tr(SET_SPEED_DESC),
      initial_state=car_set_speed_enabled(),
      callback=set_car_set_speed,
      enabled=lambda: not ui_state.engaged,
    )
    self.climate_toggle = toggle_item_sp(
      lambda: tr(CLIMATE_TITLE),
      description=lambda: tr(CLIMATE_DESC),
      initial_state=comfort_can_enabled(),
      callback=set_comfort_can,
      enabled=lambda: not ui_state.engaged,
    )
    self.lan_ahead_toggle = toggle_item_sp(
      lambda: tr(LAN_AHEAD_TITLE),
      description=lambda: tr(LAN_AHEAD_DESC),
      initial_state=jetlink_lan_ahead_enabled(),
      callback=set_jetlink_lan_ahead,
      enabled=lambda: not ui_state.engaged,
    )
    self.items = [self.reengage_toggle, self.follow_toggle, self.curve_toggle, self.stop_toggle, self.limo_start_toggle,
                  self.quiet_toggle, self.torque_toggle, self.set_speed_toggle, self.cpu_toggle,
                  self.climate_toggle, self.lan_ahead_toggle]

  def update_settings(self):
    offroad = not ui_state.engaged
    self.reengage_toggle.action_item.set_enabled(offroad)
    self.follow_toggle.action_item.set_enabled(offroad)
    self.follow_toggle.action_item.set_state(vn_follow_enabled())
    self.curve_toggle.action_item.set_enabled(offroad)
    self.curve_toggle.action_item.set_state(curve_guard_enabled())
    self.stop_toggle.action_item.set_enabled(offroad)
    self.stop_toggle.action_item.set_state(stop_straight_enabled())
    self.limo_start_toggle.action_item.set_enabled(offroad)
    self.limo_start_toggle.action_item.set_state(limo_start_enabled())
    self.torque_toggle.action_item.set_enabled(offroad)
    self.torque_toggle.action_item.set_state(adaptive_torque_enabled())
    self.set_speed_toggle.action_item.set_enabled(offroad)
    self.cpu_toggle.action_item.set_enabled(offroad)
    self.cpu_toggle.action_item.set_state(cpu_freq_guard_enabled())
    self.quiet_toggle.action_item.set_enabled(offroad)
    self.quiet_toggle.action_item.set_state(quiet_blip_enabled())
    self.set_speed_toggle.action_item.set_state(car_set_speed_enabled())
    self.climate_toggle.action_item.set_enabled(offroad)
    self.climate_toggle.action_item.set_state(comfort_can_enabled())
    self.lan_ahead_toggle.action_item.set_enabled(offroad)
    self.lan_ahead_toggle.action_item.set_state(jetlink_lan_ahead_enabled())
