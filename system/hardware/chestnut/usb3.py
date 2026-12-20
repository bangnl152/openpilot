#!/usr/bin/env python3
"""Recover Chestnut (ASM2464PD, 3801:0001) when cold-boot timing drops it to USB 2.0 (480M).

Comma C4 starts USB host mode ~14s after boot. Chestnut powers on earlier, fails
initial SuperSpeed LFPS training, and latches REG_CPU_MODE (0xCC30) = 0x00 and
REG_USB_PHY_CTRL_91C0 (0x91C0) = 0x10 with RAM flag is_usb2 = 1.

Host-side port resets cannot clear that device-side latch. Writing 0xCC30 = 0x01,
powering down downstream PCIe (0xF3 wValue=0) for 1s, and triggering an 8051 CPU
reset (0xCC31 = 0x01) over USB 2 EP0 causes Chestnut to re-enumerate cleanly on
SuperSpeed (5000M) in ~1s without affecting the hub, panda, or Ethernet.

Safety guards:
  - Never acts while /data/params/d/IsOnroad == "1".
  - Never acts while interface 0 has a bound driver (e.g. usbfs / modeld active).
  - Never acts unless a SuperSpeed host/hub exists on the external bus.
  - Caps consecutive failed recovery attempts at MAX_ATTEMPTS (default 2).
"""

from __future__ import annotations

import ctypes
import fcntl
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

VID = "3801"
PID = "0001"
USBDEVFS_CONTROL = 0xC0185500
MAX_ATTEMPTS = 2
POLL_INTERVAL_S = 5.0
LOG_PATH = Path("/tmp/chestnut-usb3.log")
LOCK_PATH = Path("/tmp/chestnut-usb3.lock")
_HERE = Path(__file__).resolve().parent
KEEPAWAKE_CANDIDATES = (
  _HERE / "usbhub_keepawake.sh",
  Path("/data/usbhub-keepawake.sh"),
)
ONROAD_PARAM = Path("/data/params/d/IsOnroad")


class UsbCtrlTransfer(ctypes.Structure):
  _fields_ = [
    ("bRequestType", ctypes.c_ubyte),
    ("bRequest", ctypes.c_ubyte),
    ("wValue", ctypes.c_ushort),
    ("wIndex", ctypes.c_ushort),
    ("wLength", ctypes.c_ushort),
    ("timeout", ctypes.c_uint),
    ("data", ctypes.c_void_p),
  ]


def log(msg: str) -> None:
  ts = time.strftime("%Y-%m-%d %H:%M:%S")
  line = f"[{ts}] {msg}\n"
  try:
    if LOG_PATH.exists() and LOG_PATH.stat().st_size > 65536:
      LOG_PATH.write_text(LOG_PATH.read_text()[-16384:])
    with LOG_PATH.open("a") as f:
      f.write(line)
  except OSError:
    pass


def is_onroad() -> bool:
  try:
    return ONROAD_PARAM.read_text().strip() == "1"
  except OSError:
    return False


def has_superspeed_hub() -> bool:
  for p in glob.glob("/sys/bus/usb/devices/4-*"):
    if ":" in os.path.basename(p):
      continue
    try:
      if int(Path(p, "speed").read_text().strip()) >= 5000:
        return True
    except (OSError, ValueError):
      pass
  return False


def find_chestnut() -> dict | None:
  for d in sorted(glob.glob("/sys/bus/usb/devices/*")):
    if ":" in os.path.basename(d):
      continue
    try:
      if Path(d, "idVendor").read_text().strip().lower() != VID:
        continue
      if Path(d, "idProduct").read_text().strip().lower() != PID:
        continue
      bus = int(Path(d, "busnum").read_text().strip())
      dev = int(Path(d, "devnum").read_text().strip())
      speed = int(Path(d, "speed").read_text().strip())
      claimed = Path(f"{d}:1.0", "driver").exists()
      return {
        "sysname": os.path.basename(d),
        "syspath": d,
        "devnode": f"/dev/bus/usb/{bus:03d}/{dev:03d}",
        "bus": bus,
        "dev": dev,
        "speed": speed,
        "claimed": claimed,
      }
    except (OSError, ValueError):
      continue
  return None


def xwrite(fd: int, addr: int, val: int, timeout_ms: int = 1000) -> None:
  c = UsbCtrlTransfer(0x40, 0xE5, addr, val & 0xFF, 0, timeout_ms, 0)
  fcntl.ioctl(fd, USBDEVFS_CONTROL, c)


def xread(fd: int, addr: int, timeout_ms: int = 1000) -> int:
  buf = (ctypes.c_ubyte * 1)()
  c = UsbCtrlTransfer(0xC0, 0xE4, addr, 0, 1, timeout_ms, ctypes.addressof(buf))
  fcntl.ioctl(fd, USBDEVFS_CONTROL, c)
  return int(buf[0])


def pcie_power(fd: int, on: bool, timeout_ms: int = 1000) -> None:
  c = UsbCtrlTransfer(0x40, 0xF3, 1 if on else 0, 0, 0, timeout_ms, 0)
  fcntl.ioctl(fd, USBDEVFS_CONTROL, c)



def open_chestnut(devnode: str, timeout_s: float = 12.0) -> int | None:
  """Open the usbfs node. Early boot nodes can be 0600 until udev finishes."""
  deadline = time.monotonic() + timeout_s
  last = ""
  chmod_tried = False
  while time.monotonic() < deadline:
    try:
      return os.open(devnode, os.O_RDWR)
    except OSError as e:
      last = str(e)
      if e.errno in (2, 13) and not chmod_tried:
        subprocess.run(["sudo", "-n", "chmod", "666", devnode], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        chmod_tried = True
        continue
      if e.errno in (2, 13, 16):
        time.sleep(0.4)
        continue
      break
  log(f"open {devnode} failed: {last}")
  return None


def wait_for_chestnut(timeout_s: float = 40.0) -> dict | None:
  deadline = time.monotonic() + timeout_s
  while time.monotonic() < deadline:
    info = find_chestnut()
    if info is not None and (info["speed"] >= 5000 or has_superspeed_hub()):
      return info
    time.sleep(0.4)
  return find_chestnut()


def sample_boot(tag: str, seconds: float = 45.0) -> None:
  """Log the short offroad window around chestnut enumeration."""
  t0 = time.monotonic()
  last = None
  while time.monotonic() - t0 < seconds:
    info = find_chestnut()
    row = (
      Path("/proc/uptime").read_text().split()[0],
      "1" if is_onroad() else "0",
      "none" if info is None else info["sysname"],
      "none" if info is None else str(info["speed"]),
      "1" if info is not None and info["claimed"] else "0",
    )
    if row[1:] != last:
      log(f"{tag} up={row[0]} onroad={row[1]} dev={row[2]} speed={row[3]} claimed={row[4]}")
      last = row[1:]
    time.sleep(0.25)

def run_keepawake() -> None:
  for keepawake in KEEPAWAKE_CANDIDATES:
    if keepawake.is_file() and os.access(keepawake, os.X_OK):
      subprocess.run([str(keepawake)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
      return


def recover_once() -> str:
  """Attempt one USB 2 -> USB 3 recovery. Returns status string."""
  if is_onroad():
    return "skip_onroad"

  info = find_chestnut()
  if info is None:
    return "absent"
  if info["speed"] >= 5000:
    return "already_usb3"
  if info["claimed"]:
    return "skip_claimed"
  if not has_superspeed_hub():
    return "skip_no_ss_hub"

  log(f"Detected Chestnut at USB {info['speed']}M ({info['sysname']} {info['devnode']}); triggering soft-reset to USB 3")

  fd = open_chestnut(info["devnode"])
  if fd is None:
    return "error"

  try:
    # 1. Restore USB3 capability bit (preserved across CPU reset).
    xwrite(fd, 0xCC30, 0x01)
    # 2. Power off downstream PCIe GPU and wait 1s for clean discharge.
    pcie_power(fd, False)
    time.sleep(1.0)
    # Re-check safety right before triggering reset.
    if is_onroad():
      pcie_power(fd, True)
      log("Aborted before CPU reset: car went onroad")
      return "skip_onroad"
    # 3. Trigger 8051 CPU reset (clears is_usb2, re-runs main() + PCIe power-on + SS train).
    try:
      xwrite(fd, 0xCC31, 0x01, timeout_ms=500)
    except OSError:
      pass
  except OSError as e:
    log(f"control transfer failed: {e}")
    return "error"
  finally:
    os.close(fd)

  # Wait up to 6s for SuperSpeed re-enumeration.
  fallback_sent = False
  deadline = time.monotonic() + 6.0
  t_start = time.monotonic()
  while time.monotonic() < deadline:
    time.sleep(0.5)
    cur = find_chestnut()
    if cur is not None and cur["speed"] >= 5000:
      ltssm = -1
      try:
        fd2 = os.open(cur["devnode"], os.O_RDWR)
        try:
          ltssm = xread(fd2, 0xB450)
        finally:
          os.close(fd2)
      except OSError:
        pass
      run_keepawake()
      log(f"Recovered Chestnut to {cur['speed']}M ({cur['sysname']} {cur['devnode']}, PCIe LTSSM=0x{ltssm:02X})")
      return "recovered"

    # Fallback if CPU reset alone did not detach USB after 2.0s.
    if not fallback_sent and (time.monotonic() - t_start) >= 2.0 and cur is not None and cur["speed"] < 5000 and not cur["claimed"] and not is_onroad():
      fallback_sent = True
      try:
        fd2 = os.open(cur["devnode"], os.O_RDWR)
        try:
          xwrite(fd2, 0x91D1, 0x0F)
          xwrite(fd2, 0x91C0, 0x00)
          xwrite(fd2, 0xCC28, 0x00)
          time.sleep(0.03)
          try:
            xwrite(fd2, 0xCC28, 0x01, timeout_ms=500)
          except OSError:
            pass
        finally:
          os.close(fd2)
        log("Sent USB power-cycle (0xCC28) fallback")
      except OSError:
        pass

  cur = find_chestnut()
  log(f"Recovery did not reach USB 3 within 6s; current={cur['sysname'] if cur else None} speed={cur['speed'] if cur else None}")
  return "failed"


def watch_loop() -> int:
  lock_fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o644)
  try:
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    return 0

  os.ftruncate(lock_fd, 0)
  os.write(lock_fd, f"{os.getpid()}\n".encode())
  log(f"Watcher started (pid={os.getpid()})")

  consecutive_failures = 0
  while True:
    try:
      info = find_chestnut()
      if info is not None and info["speed"] >= 5000:
        if consecutive_failures > 0:
          consecutive_failures = 0
      elif info is not None and info["speed"] < 5000:
        if consecutive_failures < MAX_ATTEMPTS and not is_onroad() and not info["claimed"] and has_superspeed_hub():
          res = recover_once()
          if res == "recovered":
            consecutive_failures = 0
          elif res == "failed":
            consecutive_failures += 1
          elif res == "error":
            # Permission/udev races are retried; do not treat them as a USB2-only cable.
            log("Recovery open/control failed; will retry")
            if consecutive_failures >= MAX_ATTEMPTS:
              log(f"Giving up after {MAX_ATTEMPTS} failed attempts until Chestnut reaches USB 3 or reboot")
    except Exception as e:
      log(f"Watcher exception: {e}")
    time.sleep(POLL_INTERVAL_S)


def main() -> int:
  mode = sys.argv[1] if len(sys.argv) > 1 else "--once"
  if mode == "--watch":
    import threading
    threading.Thread(target=sample_boot, args=("watch",), daemon=True).start()
    return watch_loop()
  sample_boot("once", 8.0)
  if not is_onroad():
    wait_for_chestnut()
  res = recover_once()
  if res in ("absent", "error", "skip_no_ss_hub") and not is_onroad():
    # udev and the external hub can still be settling when continue.sh starts.
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline and res not in ("recovered", "already_usb3", "skip_onroad", "skip_claimed"):
      time.sleep(1.0)
      res = recover_once()
  log(f"--once result {res}")
  if "--verbose" in sys.argv:
    print(res)
  return 0


if __name__ == "__main__":
  sys.exit(main())
