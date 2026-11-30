"""Vietnamese legal following-distance floor (Thông tư 38/2024 Điều 11).

Steady MPC gap is T_FOLLOW * v + STOP_DISTANCE (6 m). These helpers return the
meter floor and the equivalent t_follow so VinFast alpha long never sits closer
than the dry-road table above 60 km/h. Personality may still command a longer gap.

The floor is on unless VinFastVnFollow is 0. The on-device params blob does not
know that key, and manager clearAll deletes unknown files under /data/params/d.
/persist is read-only on the comma 4, so the choice is stored in /data/qmpilot,
the same place as the other qmpilot settings.
"""

import os
from pathlib import Path

# Matches openpilot.common.constants.CV.MS_TO_KPH (kept numeric to stay import-light).
MS_TO_KPH = 3.6

PARAM = "VinFastVnFollow"
# /data/qmpilot is writable. /persist/qmpilot is kept for a device where it is not read-only.
STORE_DIRS = (Path("/data/qmpilot"), Path("/persist/qmpilot"))
_params_known = None

# Must match long_mpc.STOP_DISTANCE.
STOP_DISTANCE = 6.0

VN_FOLLOW_RAMP_KPH = 55.0
VN_FOLLOW_MIN_KPH = 60.0
# Smooth piecewise-linear curve anchored at Thông tư 38/2024 Điều 11 dry-road gaps:
#   60 km/h -> 35 m (T = 1.74 s), 80 -> 55 m (2.21 s), 100 -> 70 m (2.30 s), 120 -> 100 m (2.82 s).
# Ramp-in from (55 km/h, 25 m) -> T_floor = 1.24 s (< Aggressive 1.25 s) keeps T continuous
# across all personalities with zero step jumps at 60 / 80 / 100 km/h.
VN_FOLLOW_TABLE = (
  (55.0, 25.0),
  (60.0, 35.0),
  (80.0, 55.0),
  (100.0, 70.0),
  (120.0, 100.0),
)


def vn_legal_follow_m(v_kph):
  """Continuous legal min gap (m) from Thông tư 38/2024, or None below 55 km/h."""
  v = float(v_kph)
  if v < VN_FOLLOW_RAMP_KPH:
    return None
  if v >= VN_FOLLOW_TABLE[-1][0]:
    return VN_FOLLOW_TABLE[-1][1]
  for (v0, d0), (v1, d1) in zip(VN_FOLLOW_TABLE, VN_FOLLOW_TABLE[1:], strict=False):
    if v <= v1:
      return d0 + (d1 - d0) * (v - v0) / (v1 - v0)
  return VN_FOLLOW_TABLE[-1][1]


def vn_min_follow_m(v_ego, prev_gap=None):
  """Continuous legal min gap (m) for v_ego (m/s). prev_gap kept for API compatibility."""
  del prev_gap
  return vn_legal_follow_m(float(v_ego) * MS_TO_KPH)


def vn_t_follow_floor(v_ego, d_vn, stop_distance=STOP_DISTANCE):
  """t_follow that makes T_FOLLOW*v + stop_distance == d_vn. None if no floor."""
  if d_vn is None:
    return None
  v = max(float(v_ego), 0.1)
  return max(0.0, (float(d_vn) - stop_distance) / v)


def _parse_on(val):
  if val is None:
    return None
  if isinstance(val, bool):
    return val
  if isinstance(val, bytes):
    val = val.decode()
  text = str(val).strip().lower()
  if text in ("1", "true"):
    return True
  if text in ("0", "false"):
    return False
  return None


def _choice_paths(path=None):
  if path is not None:
    return [Path(path)]
  return [directory / PARAM for directory in STORE_DIRS]


def _stored_param():
  """Read the key once. The shipped params blob does not have it, and Params() takes the params lock."""
  global _params_known
  if _params_known is False:
    return None
  try:
    from openpilot.common.params import Params
    params = Params()
    if _params_known is None:
      _params_known = bool(params.check_key(PARAM))
    if not _params_known:
      return None
    return _parse_on(params.get(PARAM, return_default=True))
  except Exception:
    _params_known = False
    return None


def _atomic_write(dest: Path, text: str) -> bool:
  try:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)
    return True
  except OSError:
    return False


def vn_follow_enabled(path=None) -> bool:
  """Default on. A missing or unreadable choice keeps the legal floor."""
  for dest in _choice_paths(path):
    try:
      parsed = _parse_on(dest.read_text(encoding="utf-8"))
    except Exception:
      continue
    if parsed is not None:
      return parsed
  if path is None:
    parsed = _stored_param()
    if parsed is not None:
      return parsed
  return True


def set_vn_follow(on: bool, path=None) -> None:
  global _params_known
  text = "1" if on else "0"
  if path is None and _params_known is not False:
    try:
      from openpilot.common.params import Params
      params = Params()
      if params.check_key(PARAM):
        params.put_bool(PARAM, bool(on))
      else:
        _params_known = False
    except Exception:
      pass
  for dest in _choice_paths(path):
    _atomic_write(dest, text)


def effective_t_follow(v_ego, t_personality, d_vn=None, stop_distance=STOP_DISTANCE):
  """Personality T_FOLLOW, raised to the VN legal floor when one applies."""
  t_floor = vn_t_follow_floor(v_ego, d_vn, stop_distance=stop_distance)
  if t_floor is None:
    return t_personality
  return max(t_personality, t_floor)
