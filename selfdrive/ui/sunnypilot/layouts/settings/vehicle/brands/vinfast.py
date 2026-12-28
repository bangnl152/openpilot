"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from pathlib import Path

from openpilot.common.params import Params
from openpilot.selfdrive.car.vf_car_set_speed import car_set_speed_enabled, set_car_set_speed
from openpilot.selfdrive.controls.lib.vn_follow import set_vn_follow, vn_follow_enabled
from openpilot.selfdrive.ui.vf_big_model_colors import big_model_colors_enabled, set_big_model_colors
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
COLORS_TITLE = tr_noop("Jetlink - Magenta big model")
COLORS_DESC = tr_noop(
  "While Jetlink's big model drives (a phone or a Jetson), draw the path, the lane lines and the steering wheel in magenta "
  "and keep the chestnut icon on screen in magenta, so you can see at a glance which model drives. "
  "Display only: driving is not changed."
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
    self.set_speed_toggle = toggle_item_sp(
      lambda: tr(SET_SPEED_TITLE),
      description=lambda: tr(SET_SPEED_DESC),
      initial_state=car_set_speed_enabled(),
      callback=set_car_set_speed,
      enabled=lambda: not ui_state.engaged,
    )
    self.colors_toggle = toggle_item_sp(
      lambda: tr(COLORS_TITLE),
      description=lambda: tr(COLORS_DESC),
      initial_state=big_model_colors_enabled(),
      callback=set_big_model_colors,
    )
    self.items = [self.reengage_toggle, self.follow_toggle, self.set_speed_toggle, self.colors_toggle]

  def update_settings(self):
    offroad = not ui_state.engaged
    self.reengage_toggle.action_item.set_enabled(offroad)
    self.follow_toggle.action_item.set_enabled(offroad)
    self.follow_toggle.action_item.set_state(vn_follow_enabled())
    self.set_speed_toggle.action_item.set_enabled(offroad)
    self.set_speed_toggle.action_item.set_state(car_set_speed_enabled())
    self.colors_toggle.action_item.set_state(big_model_colors_enabled())
