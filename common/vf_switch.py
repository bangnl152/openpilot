"""On/off switches kept as /data/qmpilot/<name> = 0/1 (manager deletes unknown keys in /data/params/d).

Used for Climate over CAN (VfComfortCan) and Jetlink LAN datagrams (JetlinkLanAhead).
"""
import os
from pathlib import Path

STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))


def switch_enabled(name: str, default: bool = True) -> bool:
  for d in STORE_DIRS:
    try:
      text = (d / name).read_text(encoding="utf-8").strip().lower()
    except OSError:
      continue
    if text in ("0", "false"):
      return False
    if text in ("1", "true"):
      return True
  return default


def set_switch(name: str, on: bool) -> None:
  for d in STORE_DIRS:
    dest = d / name
    try:
      d.mkdir(parents=True, exist_ok=True)
      tmp = dest.with_name(dest.name + ".tmp")
      tmp.write_text("1" if on else "0", encoding="utf-8")
      os.replace(tmp, dest)
    except OSError:
      pass


# pandad (selfdrive/pandad/vf_comfort_can) sends a climate request on the red panda only while
# /data/qmpilot/VfComfortCan is "1"; missing = off. Requests come from vf9-comma-tools/comfort.
COMFORT_CAN = "VfComfortCan"


def comfort_can_enabled() -> bool:
  return switch_enabled(COMFORT_CAN, False)


def set_comfort_can(on: bool) -> None:
  set_switch(COMFORT_CAN, on)


# Jetlink over the LAN cable: frames as UDP datagrams + early warp (jetlink settings.lan_ahead).
# On unless set to 0; takes effect at the next drive (modeld reads it when it dials).
JETLINK_LAN_AHEAD = "JetlinkLanAhead"


def jetlink_lan_ahead_enabled() -> bool:
  return switch_enabled(JETLINK_LAN_AHEAD, True)


def set_jetlink_lan_ahead(on: bool) -> None:
  set_switch(JETLINK_LAN_AHEAD, on)


# Lane change from 20 km/h instead of 33 km/h (VinFast only; from qmpilot vf-release-c4-tai).
# On unless set to 0; modeld re-reads it every few seconds.
LANE_CHANGE_20 = "VfLaneChange20"


def lane_change_20_enabled() -> bool:
  return switch_enabled(LANE_CHANGE_20, True)


def set_lane_change_20(on: bool) -> None:
  set_switch(LANE_CHANGE_20, on)
