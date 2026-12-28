"""_NATIVE_SHIM — logic is loaded from radar_interface_impl*.so (same Python/ABI as build)."""
import importlib.machinery
import importlib.util
import sys
from pathlib import Path

_IMPL_STEM = "radar_interface_impl"
# bang-vf9-c4: switch "VinFast - New radar" (/data/qmpilot/VfRadarNew, missing = on).
# On: the radar .so next to this file (qmpilot cf31e43). Off: the previous pair in
# radar_prev/. radard and card read it when they start (each time the car turns on), so a
# change while driving waits for the next start. Changes are locked while engaged.
# VF_RADAR_NEW=0/1 in the environment overrides the file (tests, replays).
import os as _os


def _radar_new() -> bool:
  env = _os.environ.get("VF_RADAR_NEW")
  if env is not None:
    return env.strip().lower() not in ("0", "false")
  for d in ("/data/qmpilot", "/persist/qmpilot"):
    try:
      with open(f"{d}/VfRadarNew", encoding="utf-8") as f:
        text = f.read().strip().lower()
    except OSError:
      continue
    if text in ("0", "false"):
      return False
    if text in ("1", "true"):
      return True
  return True


_dir = Path(__file__).resolve().parent
if not _radar_new() and (_dir / "radar_prev").is_dir():
  _dir = _dir / "radar_prev"
_so = next((p for suf in importlib.machinery.EXTENSION_SUFFIXES if (p := _dir / f"{_IMPL_STEM}{suf}").is_file()), None)
if _so is None:
  raise ImportError(
    "Missing native %s*.so — rebuild with opendbc_repo/scripts/package_vinfast_so.sh using Python %s"
    % (_IMPL_STEM, ".".join(map(str, sys.version_info[:3])))
  )
# Load under the extension's short name so PyInit_<stem> matches, then publish as this module.
_spec = importlib.util.spec_from_file_location(_IMPL_STEM, _so)
assert _spec and _spec.loader
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_IMPL_STEM] = _mod
try:
  _spec.loader.exec_module(_mod)
finally:
  sys.modules.pop(_IMPL_STEM, None)
# Cython tags classes with __module__=_IMPL_STEM; car_helpers needs opendbc.car.<brand>.*
for _attr in dir(_mod):
  _obj = getattr(_mod, _attr)
  if getattr(_obj, "__module__", None) == _IMPL_STEM:
    try:
      _obj.__module__ = __name__
    except (AttributeError, TypeError):
      pass
_mod.__name__ = __name__
_mod.__package__ = __package__
_mod.__file__ = str(_so)
_mod.__loader__ = _spec.loader
_mod.__spec__ = _spec
sys.modules[__name__] = _mod
