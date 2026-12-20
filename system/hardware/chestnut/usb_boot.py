#!/usr/bin/env python3
"""Bring chestnut USB up before manager starts.

Keep the Genesys hub awake, flash the bundled firmware when the product string
does not match, recover a cold-boot USB 2 latch back to USB 3, then leave a
watcher running. Flash and recovery stay off while the car is onroad. A missing
chestnut or a failed recover must not stop boot.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# launch runs this under sudo, which drops PYTHONPATH. Resolve the tree from
# this file so other devices can import openpilot and flash on boot.
ROOT = HERE.parents[2]
for path in (str(ROOT), "/data/pydeps"):
  if path not in sys.path:
    sys.path.insert(0, path)

from openpilot.common.hardware.usb import CHESTNUT_FW_VERSION, CHESTNUT_USB_PRODUCT
from openpilot.system.hardware.chestnut import usb3

FLASH = HERE / "flash.py"
USB3 = HERE / "usb3.py"


def chestnut_product() -> str | None:
  info = usb3.find_chestnut()
  if info is None:
    return None
  try:
    return Path(info["syspath"], "product").read_text().strip()
  except OSError:
    return None


def flash_if_needed() -> None:
  if usb3.is_onroad():
    usb3.log("usb_boot skip flash: onroad")
    return
  product = chestnut_product()
  if product is None:
    usb3.log("usb_boot skip flash: chestnut absent")
    return
  if product == CHESTNUT_USB_PRODUCT:
    usb3.log(f"usb_boot firmware already {product}")
    return

  usb3.log(f"usb_boot flashing chestnut firmware {product!r} -> {CHESTNUT_USB_PRODUCT}")
  cmd = [sys.executable, str(FLASH), CHESTNUT_FW_VERSION]
  if os.geteuid() != 0:
    cmd = ["sudo", "-n", *cmd]
  try:
    subprocess.run(cmd, check=False, timeout=620)
  except (OSError, subprocess.TimeoutExpired) as e:
    usb3.log(f"usb_boot flash failed: {e}")


def recover_usb3() -> str:
  if not usb3.is_onroad():
    usb3.wait_for_chestnut()
  res = usb3.recover_once()
  if res in ("absent", "error", "skip_no_ss_hub") and not usb3.is_onroad():
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline and res not in ("recovered", "already_usb3", "skip_onroad", "skip_claimed"):
      time.sleep(1.0)
      res = usb3.recover_once()
  usb3.log(f"usb_boot recover {res}")
  return res


def start_watcher() -> None:
  cmd = [sys.executable, str(USB3), "--watch"]
  subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def main() -> int:
  if not Path("/AGNOS").exists():
    return 0
  usb3.run_keepawake()
  flash_if_needed()
  recover_usb3()
  start_watcher()
  return 0


if __name__ == "__main__":
  sys.exit(main())
