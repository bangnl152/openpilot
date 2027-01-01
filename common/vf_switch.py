"""On/off switches kept as /data/qmpilot/<name> = 0/1 (manager deletes unknown keys in /data/params/d).

Used for switches whose consumer lives outside openpilot, e.g. CpuFreqGuard, read by
vf9-comma-tools/cpufreq-guard/guard.sh.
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


CPU_FREQ_GUARD = "CpuFreqGuard"


def cpu_freq_guard_enabled() -> bool:
  return switch_enabled(CPU_FREQ_GUARD, True)


def set_cpu_freq_guard(on: bool) -> None:
  set_switch(CPU_FREQ_GUARD, on)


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
