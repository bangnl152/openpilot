"""VF8/VF9 take the set speed from the car, the way VF6 does.

bang-vf9-c4: always on (qmpilot cf31e43 defaults it on). The switch "VinFast -
Car set speed" is gone, and an old /data/qmpilot/VinFastCarSetSpeed file is no
longer read.
"""

# VF8 Plus is already on the VF6 safety platform, so its set speed follows the car.
VF8_VF9 = ("VINFAST_VF8", "VINFAST_VF9", "VINFAST_VF8_ECO")


def _fingerprint_name(fingerprint) -> str:
  if isinstance(fingerprint, str):
    return fingerprint
  return getattr(fingerprint, "name", None) or str(fingerprint or "")


def applies_to(fingerprint) -> bool:
  return _fingerprint_name(fingerprint) in VF8_VF9
