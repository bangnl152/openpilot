#!/usr/bin/env python3
# simple pandad wrapper that updates the panda first
import os
import usb1
import time
import signal
import subprocess

from panda import Panda, PandaDFU, PandaProtocolMismatch, FW_PATH, McuType
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params, UnknownKeyName
from openpilot.system.hardware import HARDWARE
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.pandad.rivian_long_flasher import flash_rivian_long


def _params_remove(params: Params, key: str) -> None:
  try:
    params.remove(key)
  except UnknownKeyName:
    pass


def _params_put_bytes(params: Params, key: str, val: bytes) -> None:
  try:
    params.put(key, val)
  except UnknownKeyName:
    pass


def _params_put_bool(params: Params, key: str, val: bool) -> None:
  try:
    params.put_bool(key, val)
  except UnknownKeyName:
    pass


def _params_get_bool(params: Params, key: str, default: bool = False) -> bool:
  try:
    return params.get_bool(key)
  except UnknownKeyName:
    return default


def get_expected_signature(panda: Panda) -> bytes:
  try:
    # Older pandacan wheels may not define Panda.get_mcu_type; H7 matches Panda.flash().
    mcu = panda.get_mcu_type() if hasattr(panda, "get_mcu_type") else McuType.H7
    fn = os.path.join(FW_PATH, mcu.config.app_fn)
    return Panda.get_signature_from_firmware(fn)
  except Exception:
    cloudlog.exception("Error computing expected signature")
    return b""

def flash_panda(panda_serial: str) -> Panda | None:
  try:
    panda = Panda(panda_serial)
  except PandaProtocolMismatch:
    cloudlog.warning("detected protocol mismatch, reflashing panda")
    HARDWARE.recover_internal_panda()
    raise
  except ValueError as e:
    # A broken USB panda can enumerate but report an unknown HW type, which would
    # otherwise crash the flash loop before pandad ever starts.
    cloudlog.warning(f"Panda {panda_serial} skipped: {e}")
    return None

  # skip flashing if the detected panda is not supported
  supported_panda = check_panda_support(panda)
  if not supported_panda:
    cloudlog.warning(f"Panda {panda_serial} is not supported (hw_type: {panda.get_type()}), skipping flash...")
    return panda

  fw_signature = get_expected_signature(panda)
  internal_panda = panda.is_internal()

  panda_version = "bootstub" if panda.bootstub else panda.get_version()
  panda_signature = b"" if panda.bootstub else panda.get_signature()
  cloudlog.warning(f"Panda {panda_serial} connected, version: {panda_version}, signature {panda_signature.hex()[:16]}, expected {fw_signature.hex()[:16]}")

  if panda.bootstub or panda_signature != fw_signature:
    cloudlog.info("Panda firmware out of date, update required")
    panda.flash()
    cloudlog.info("Done flashing")

  if panda.bootstub:
    bootstub_version = panda.get_version()
    cloudlog.info(f"Flashed firmware not booting, flashing development bootloader. {bootstub_version=}, {internal_panda=}")
    if internal_panda:
      HARDWARE.recover_internal_panda()
    panda.recover(reset=(not internal_panda))
    cloudlog.info("Done flashing bootstub")

  if panda.bootstub:
    cloudlog.info("Panda still not booting, exiting")
    raise AssertionError

  panda_signature = panda.get_signature()
  if panda_signature != fw_signature:
    cloudlog.info("Version mismatch after flashing, exiting")
    raise AssertionError

  return panda


def check_panda_support(panda) -> bool:
  hw_type = panda.get_type()
  if hw_type in Panda.SUPPORTED_DEVICES:
    return True

  return False


def main() -> None:
  # signal pandad to close the relay and exit
  def signal_handler(signum, frame):
    cloudlog.info(f"Caught signal {signum}, exiting")
    nonlocal do_exit
    do_exit = True
    if process is not None:
      process.send_signal(signal.SIGINT)

  process = None
  do_exit = False
  signal.signal(signal.SIGINT, signal_handler)

  count = 0
  params = Params()
  no_internal_panda_count = 0

  while not do_exit:
    try:
      count += 1
      cloudlog.event("pandad.flash_and_connect", count=count)
      _params_remove(params, "PandaSignatures")

      # Handle missing internal panda
      if no_internal_panda_count > 0:
        if no_internal_panda_count == 3:
          cloudlog.info("No pandas found, putting internal panda into DFU")
          HARDWARE.recover_internal_panda()
        else:
          cloudlog.info("No pandas found, resetting internal panda")
          HARDWARE.reset_internal_panda()
        time.sleep(3)  # wait to come back up

      # Flash all Pandas in DFU mode
      dfu_serials = PandaDFU.list()
      if len(dfu_serials) > 0:
        for serial in dfu_serials:
          cloudlog.info(f"Panda in DFU mode found, flashing recovery {serial}")
          PandaDFU(serial).recover()
        time.sleep(1)

      panda_serials = Panda.list()
      if len(panda_serials) == 0:
        no_internal_panda_count += 1
        continue

      cloudlog.info(f"{len(panda_serials)} panda(s) found, connecting - {panda_serials}")

      # custom flasher for xnor's Rivian Longitudinal Upgrade Kit
      flash_rivian_long(panda_serials)

      # Flash pandas
      pandas: list[Panda] = []
      for serial in panda_serials:
        panda = flash_panda(serial)
        if panda is not None:
          pandas.append(panda)

      # Ensure internal panda is present if expected
      internal_pandas = [panda for panda in pandas if panda.is_internal()]
      if HARDWARE.has_internal_panda() and len(internal_pandas) == 0:
        cloudlog.error("Internal panda is missing, trying again")
        no_internal_panda_count += 1
        continue
      no_internal_panda_count = 0

      # sort pandas to have deterministic order
      # * the internal one is always first
      # * then sort by hardware type
      # * as a last resort, sort by serial number
      pandas.sort(key=lambda x: (not x.is_internal(), x.get_type(), x.get_usb_serial()))
      panda_serials = [p.get_usb_serial() for p in pandas]

      # Dual-Panda A/B: try internal (SPI) Panda only first — isolates bus 0–3 / VinFast path without
      # USB second Panda (logical bus 4+). Either unplug USB Red, or set SINGLE_PANDA=1 (e.g. in
      # launch_env.sh) so manager-spawned pandad sees it; restart manager after changing env.
      if os.environ.get("SINGLE_PANDA"):
        pandas = pandas[:1]
        panda_serials = [p.get_usb_serial() for p in pandas]
        cloudlog.warning("SINGLE_PANDA: using first Panda only (internal first after sort): %s", panda_serials)

      # log panda fw versions
      _params_put_bytes(params, "PandaSignatures", b','.join(p.get_signature() for p in pandas))

      for panda in pandas:
        # skip health check if the detected panda is not supported
        supported_panda = check_panda_support(panda)
        if not supported_panda:
          cloudlog.warning(f"Panda {panda.get_usb_serial()} is not supported (hw_type: {panda.get_type()}), skipping health check...")
          continue

        # check health for lost heartbeat
        health = panda.health()
        if health["heartbeat_lost"]:
          params.put_bool("PandaHeartbeatLost", True)
          cloudlog.event("heartbeat lost", deviceState=health, serial=panda.get_usb_serial())
        if health["som_reset_triggered"]:
          _params_put_bool(params, "PandaSomResetTriggered", True)
          cloudlog.event("panda.som_reset_triggered", health=health, serial=panda.get_usb_serial())

      # No panda.reset() here. The 0xd8 reboot re-enumerates the USB hub while
      # the second USB panda is still absent, and the chestnut / usbgpu drops
      # with it. The C++ process sets safety, and a panda that appears later
      # is picked up by the USB rescan below.

      for p in pandas:
        p.close()
    # TODO: wrap all panda exceptions in a base panda exception
    except (usb1.USBErrorNoDevice, usb1.USBErrorPipe):
      # a panda was disconnected while setting everything up. let's try again
      cloudlog.exception("Panda USB exception while setting up")
      continue
    except PandaProtocolMismatch:
      cloudlog.exception("pandad.protocol_mismatch")
      continue
    except Exception:
      cloudlog.exception("pandad.uncaught_exception")
      continue

    if not os.environ.get("SINGLE_PANDA"):
      deadline = time.monotonic() + 2.0
      usb_now = Panda.usb_list()
      if not usb_now:
        cloudlog.warning("No USB panda in %s, waiting for enumeration", panda_serials)
        while not do_exit and not usb_now and time.monotonic() < deadline:
          time.sleep(0.25)
          usb_now = Panda.usb_list()
      usb_serials = [s for s in usb_now if s not in panda_serials]
      if usb_serials:
        # Internal panda stays first so it keeps buses 0-3. USB panda is bus 4+.
        panda_serials = [*panda_serials, *usb_serials]
        cloudlog.warning("USB panda ready, connecting %s", panda_serials)
      elif not usb_now:
        cloudlog.warning("USB panda still absent, connecting %s", panda_serials)

    # run pandad with all connected serials as arguments
    os.environ['MANAGER_DAEMON'] = 'pandad'
    # C++ swaglog defaults to suppressing LOGW on stdout for pandad; enable with Params or env (see launch_env.sh).
    logprint = os.environ.get("PANDAD_LOGPRINT") == "1"
    if not logprint:
      try:
        logprint = _params_get_bool(params, "PandadLogprintWarning")
      except Exception:
        logprint = False
    if logprint:
      os.environ["LOGPRINT"] = "warning"

    process = subprocess.Popen(["./pandad", *panda_serials], cwd=os.path.join(BASEDIR, "selfdrive/pandad"))
    process.wait()


if __name__ == "__main__":
  main()
