"""Magenta onroad colours while Jetlink's big model drives.

With the switch on, while modelV2.big is set (the big model on a phone or a Jetson
drives the frames):
  - the path is drawn in magenta in place of the throttle green;
  - the two lane lines closest to the car (or the road edges) are magenta while
    engaged (mici);
  - the chestnut icon stays on screen, tinted magenta, for as long as Jetlink's
    big model drives, in place of a 2.5 s green flash (mici).
  - the steering wheel is magenta in place of the blue big-model wheel (mici).
On the small model, or with the switch off, nothing changes.

The switch is /data/qmpilot/VfBigModelColors = 0/1 (missing = on), kept there because
manager deletes unknown keys in /data/params/d on every start. The UI reads it at
most once a second.
"""
import os
import time
from pathlib import Path

import pyray as rl

PARAM = "VfBigModelColors"
STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))
CHECK_S = 1.0

# magenta: no status colour of openpilot's or sunnypilot's is near it
TINT_RGB = (255, 110, 200)
PATH_COLORS = [
  rl.Color(255, 110, 200, 102),
  rl.Color(255, 140, 215, 89),
  rl.Color(255, 140, 215, 0),
]
LANE_LINE_COLOR = rl.Color(255, 110, 200, 255)  # bright enough to read as boldly as the green

_cache = {"at": None, "on": True}


def big_model_colors_enabled(dirs=STORE_DIRS) -> bool:
  """Default ON. The first readable 0/1 wins."""
  for d in dirs:
    try:
      text = (Path(d) / PARAM).read_text(encoding="utf-8").strip().lower()
    except OSError:
      continue
    if text in ("0", "false"):
      return False
    if text in ("1", "true"):
      return True
  return True


def set_big_model_colors(on: bool, dirs=STORE_DIRS) -> None:
  for d in dirs:
    dest = Path(d) / PARAM
    try:
      dest.parent.mkdir(parents=True, exist_ok=True)
      tmp = dest.with_name(dest.name + ".tmp")
      tmp.write_text("1" if on else "0", encoding="utf-8")
      os.replace(tmp, dest)
    except OSError:
      pass
  _cache["at"] = None


def colors_on(now=None) -> bool:
  """The switch, read from disk at most once every CHECK_S."""
  now = time.monotonic() if now is None else now
  if _cache["at"] is None or now - _cache["at"] >= CHECK_S:
    _cache["at"] = now
    _cache["on"] = big_model_colors_enabled()
  return _cache["on"]


def big_model_drives(sm) -> bool:
  """Does Jetlink's big model drive the frames now (modelV2.big)?"""
  return bool(sm.alive['modelV2'] and sm['modelV2'].big)


def magenta(sm) -> bool:
  """Draw in magenta now: the switch is on and the big model drives."""
  return big_model_drives(sm) and colors_on()
