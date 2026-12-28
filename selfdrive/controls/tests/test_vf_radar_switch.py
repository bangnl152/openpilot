"""Switch "VinFast - New radar": radard and radar_interface load the same .so pair (new or radar_prev/)."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
NEW = {"radard": "ac45bef3b8626e60", "radar_interface": "ed67c9f86221a9e0"}   # qmpilot cf31e43
PREV = {"radard": "f647570b3b680f48", "radar_interface": "9608c2f0d32474c8"}  # the pair before


def _sha(path: str) -> str:
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _loaded(env_value):
  code = ("import openpilot.selfdrive.controls.radard as r; import opendbc.car.vinfast.radar_interface as ri; "
          "print(r.__file__); print(ri.__file__); print(hasattr(r, 'RadarD'), hasattr(ri, 'RadarInterface'))")
  env = dict(os.environ)
  env.pop("VF_RADAR_NEW", None)
  if env_value is not None:
    env["VF_RADAR_NEW"] = env_value
  out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=300)
  assert out.returncode == 0, out.stderr[-2000:]
  lines = [x for x in out.stdout.splitlines() if x.strip()][-3:]
  return lines[0], lines[1], lines[2]


@pytest.mark.parametrize("value,want", [("1", NEW), ("0", PREV)])
def test_switch_picks_one_pair(value, want):
  rd, ri, ok = _loaded(value)
  assert ok == "True True"
  assert _sha(rd) == want["radard"] and _sha(ri) == want["radar_interface"]
  assert ("radar_prev" in rd) == ("radar_prev" in ri) == (want is PREV)


def test_files_on_disk_are_the_two_pairs():
  assert _sha(ROOT / "selfdrive/controls/radard_impl.cpython-312-aarch64-linux-gnu.so") == NEW["radard"]
  assert _sha(ROOT / "opendbc_repo/opendbc/car/vinfast/radar_interface_impl.cpython-312-aarch64-linux-gnu.so") == NEW["radar_interface"]
  assert _sha(ROOT / "selfdrive/controls/radar_prev/radard_impl.cpython-312-aarch64-linux-gnu.so") == PREV["radard"]
  assert _sha(ROOT / "opendbc_repo/opendbc/car/vinfast/radar_prev/radar_interface_impl.cpython-312-aarch64-linux-gnu.so") == PREV["radar_interface"]
