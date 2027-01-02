"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

bang-vf9-c4: only the switches still under test stay here (limo start, soft stop end, lane change from 20 km/h, climate,
Jetlink LAN). Auto Reengage, Curve guard, Straight
wheel at stops, Mute short TAKE CONTROL, Adaptive torque, Car set speed and CPU frequency guard
are always on, VN follow distance always off; their old files/params are no longer read.
"""
from openpilot.selfdrive.controls.lib.vf_limo_start import limo_start_enabled, set_limo_start
from openpilot.selfdrive.controls.lib.vf_limo_stop import set_soft_end, soft_end_enabled
from openpilot.common.vf_switch import (comfort_can_enabled, jetlink_lan_ahead_enabled, lane_change_20_enabled, set_comfort_can,
                                        set_jetlink_lan_ahead, set_lane_change_20)
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp

LIMO_START_TITLE = tr_noop("VinFast - Limo start")
LIMO_START_DESC = tr_noop(
  "Pull away from a stop gently, like Creep mode: the brake eases off, the car creeps for a moment, then the "
  "throttle comes on smoothly. Behind a car that is still pulling away it coasts instead of braking again. "
  "On a hill the car's own hold stays until it goes. Off by default."
)

SOFT_STOP_TITLE = tr_noop("VinFast - Soft stop end")
SOFT_STOP_DESC = tr_noop(
  "At the end of a stop, ease the brake with speed to about -0.1 m/s² and do not bring the hard ramp back "
  "before the car stands, so it stops without rocking. On by default."
)

LC20_TITLE = tr_noop("VinFast - Lane change from 20 km/h")
LC20_DESC = tr_noop(
  "Allow a lane change (blinker + nudge) from 20 km/h instead of 33 km/h. Turning at a junction at 20-33 km/h with "
  "the blinker on and a hand pushing the wheel can now start a lane change. Blinker Pause Lateral, when on, still "
  "pauses steering below its own speed. On by default."
)

CLIMATE_TITLE = tr_noop("VinFast - Climate over CAN")
CLIMATE_DESC = tr_noop(
  "Let the comma send climate requests to the car (fan level, intake, temperature; nothing else) on the red panda, "
  "e.g. turn the row 3 fan off 30 s after the car starts. Off by default."
)

LAN_AHEAD_TITLE = tr_noop("Jetlink - LAN datagrams + early warp")
LAN_AHEAD_DESC = tr_noop(
  "Over the LAN cable to a Jetson: frames go as UDP datagrams (a lost packet costs one frame instead of a TCP retransmit "
  "stall) and the image is sent before camerad publishes it (zoompilot's early warp). The Jetson needs "
  "JETLINK_DATAGRAMS_ANY_PEER=1; without it nothing changes. On by default; takes effect on the next drive."
)


class VinFastSettings(BrandSettings):
  def __init__(self):
    super().__init__()
    self.limo_start_toggle = toggle_item_sp(
      lambda: tr(LIMO_START_TITLE),
      description=lambda: tr(LIMO_START_DESC),
      initial_state=limo_start_enabled(),
      callback=set_limo_start,
      enabled=lambda: not ui_state.engaged,
    )
    self.soft_stop_toggle = toggle_item_sp(
      lambda: tr(SOFT_STOP_TITLE),
      description=lambda: tr(SOFT_STOP_DESC),
      initial_state=soft_end_enabled(),
      callback=set_soft_end,
      enabled=lambda: not ui_state.engaged,
    )
    self.lc20_toggle = toggle_item_sp(
      lambda: tr(LC20_TITLE),
      description=lambda: tr(LC20_DESC),
      initial_state=lane_change_20_enabled(),
      callback=set_lane_change_20,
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
    self.items = [self.limo_start_toggle, self.soft_stop_toggle, self.lc20_toggle, self.climate_toggle, self.lan_ahead_toggle]

  def update_settings(self):
    offroad = not ui_state.engaged
    self.limo_start_toggle.action_item.set_enabled(offroad)
    self.limo_start_toggle.action_item.set_state(limo_start_enabled())
    self.soft_stop_toggle.action_item.set_enabled(offroad)
    self.soft_stop_toggle.action_item.set_state(soft_end_enabled())
    self.lc20_toggle.action_item.set_enabled(offroad)
    self.lc20_toggle.action_item.set_state(lane_change_20_enabled())
    self.climate_toggle.action_item.set_enabled(offroad)
    self.climate_toggle.action_item.set_state(comfort_can_enabled())
    self.lan_ahead_toggle.action_item.set_enabled(offroad)
    self.lan_ahead_toggle.action_item.set_state(jetlink_lan_ahead_enabled())
