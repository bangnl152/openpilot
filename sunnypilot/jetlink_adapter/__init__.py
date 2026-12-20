"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

jetlink on this fork: the one module that holds every openpilot import
jetlink needs, and the functions the hooks call (jetlink API 4,
jetlink_repo/docs/porting.md).

jetlink (jetlink_repo) runs the large driving model on an attached Jetson,
Mac or iPhone and never imports openpilot. Its Stock class is the adapter
over stock openpilot's paths; Adapter below overrides what qmpilot does
differently: its param names, its model manager, MADS, the camera and Paths
under system.hardware, cereal at the top level, and a warp of its own
(compile_warp.py), since qmpilot's modeld builds no driving warp.

Every hook line calls hooks(), which answers as the link off when jetlink is
missing, speaks another API, or fails: a jetlink bug never takes manager,
modeld, hardwared or the UI down.

manager imports this module to build the process list, and runs it as
jetlinkd, the resident gadget owner, which stays at about 10 MB for the whole
drive. So the top level is the standard library only; everything else is
imported where it is used. tests/test_adapter.py holds the line.
"""
from __future__ import annotations

import functools
import os
import time
from collections import namedtuple
from pathlib import Path

# the version of jetlink.openpilot's API this adapter is written to
API = 4

# the gadget owner, as manager names the process and selfdrived lists it
OWNER = 'jetlinkd'

# the Jetlink setting, stored as an index into jetlink.openpilot.MODES. The
# panels offer all four. 3 is Wi-Fi: the newest phone beacon, else the gateway
# on wlan0, else 172.20.10.1. /data/jetlink_tcp_server still names another
# server, or auto:<id> for one phone
MODES = ('off', 'usb', 'ios', 'wifi')

# the params jetlink reads and writes, all declared in params_keys.h. big_model
# and catalog are the model manager's big-model slot and catalog
# (models.helpers.ACTIVE_BUNDLE_KEYS['chestnut'] and ModelFetcher's cache)
_Keys = namedtuple('_Keys', 'link offroad progress spec pointers big_model catalog charge_phone')
KEYS = _Keys(link='JetlinkLink', offroad='IsOffroad', progress='AcceleratorProgress', spec='JetlinkSpec',
             pointers='JetlinkModelPointers', big_model='ModelManager_ActiveBundleChestnut',
             catalog='ModelManager_ModelsCacheChestnut', charge_phone='JetlinkChargePhone')

# comma's chestnut, running and in its ROM (common.hardware.usb)
CHESTNUT_IDS = frozenset({(0xADD1, 0x0001), (0x3801, 0x0001), (0x174C, 0x2464), (0x174C, 0x2463)})

# what the adapter's in_control() reads; carState too, so a dead card counts as in control
IN_CONTROL = ('carState', 'carControl', 'carControlSP')

# where the build puts the warp for each camera (SConscript, compile_warp.py)
# and jetlink loads it from: in the fork's tree, never in jetlink_repo, and
# under the *.pkl ignore. Not Paths.comma_home(), a tmpfs overlay on AGNOS
WARP_DIR = Path(__file__).resolve().parent / 'models'

OWNER_LOG = Path('/data/log/jetlink-owner.log')

_AGNOS = os.path.isfile('/AGNOS')

# modeld's own SubMaster (share_submaster), which in_control() reads when
# there is one. A SubMaster of the adapter's own is one more reader on
# carState: msgq has 15 a queue, and past them it evicts every reader, over
# and over, so calibrationd and locationd lose carState and nothing engages
_MODELD_SM = None


def share_submaster(sm) -> None:
  """modeld, once: its SubMaster, which has IN_CONTROL's services and is
  updated every frame, so in_control() opens no reader of its own."""
  global _MODELD_SM
  _MODELD_SM = sm


def _params_dir() -> Path:
  """The params store's directory, by params.cc and hw.h's rule. The
  environment only, so it never raises."""
  prefix = os.environ.get('OPENPILOT_PREFIX', '')
  root = os.environ.get('PARAMS_ROOT')
  if root is None:
    root = '/data/params' if _AGNOS else os.path.join(os.environ.get('HOME', ''), '.comma' + prefix, 'params')
  return Path(root) / os.environ.get('OPENPILOT_PREFIX', 'd')


def warp_path(cam_w: int, cam_h: int, model_w: int, model_h: int) -> Path:
  """The warp for one geometry: the build's target and what jetlink loads."""
  return WARP_DIR / f'jetlink_warp_{cam_w}x{cam_h}_{model_w}x{model_h}_tinygrad.pkl'


def link_on() -> bool:
  """The Jetlink setting, read as a file, so it works with no jetlink at all."""
  try:
    return (_params_dir() / KEYS.link).read_text().strip() not in ('', '0')
  except (OSError, ValueError):
    return False


@functools.cache
def adapter_class():
  """Adapter, defined on first use: its base is jetlink's."""
  from jetlink.openpilot.interface import Keys
  from jetlink.openpilot.stock import RETRY_S, Stock

  class Adapter(Stock):
    """jetlink.openpilot.stock.Stock over qmpilot."""
    ADAPTER_MODULE = __name__
    KEYS = Keys(**KEYS._asdict())
    CHESTNUT_IDS = CHESTNUT_IDS
    IN_CONTROL_SERVICES = IN_CONTROL
    OWNER_LOG = OWNER_LOG

    def params_dir(self) -> Path:
      return _params_dir()

    def camera(self) -> tuple[int, int, int, int]:
      # the choice SConscript makes for a source build
      from openpilot.common.transformations.camera import _ar_ox_fisheye, _os_fisheye
      from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE
      from openpilot.system.hardware import HARDWARE
      camera = _os_fisheye if HARDWARE.get_device_type() == "mici" else _ar_ox_fisheye
      return camera.width, camera.height, *MEDMODEL_INPUT_SIZE

    def warp_path(self, cam_w: int, cam_h: int, model_w: int, model_h: int) -> Path:
      return warp_path(cam_w, cam_h, model_w, model_h)

    def model_root(self) -> Path:
      from openpilot.system.hardware.hw import Paths
      return Path(Paths.model_root())

    @property
    def catalog_selector(self) -> int:
      from openpilot.sunnypilot.models.helpers import REQUIRED_JSON_VERSION
      return REQUIRED_JSON_VERSION

    def model_constants(self):
      # modeld_v2's, which its tinygrad runner reads off the model
      from openpilot.sunnypilot.modeld_v2.constants import ModelConstants
      return ModelConstants

    def engaged(self, sm) -> bool:
      # selfdrived's own answer (enabled or mads.enabled), as controlsd
      # republishes it. MADS counts with its lateral paused: it steers again on its own
      return bool(sm['carControl'].enabled or sm['carControlSP'].mads.enabled)

    def small_reset(self, small):
      # Native modeld_v2 swaps each recurrent state with its output buffer every
      # frame. jetlink's prepare_reset snapshots the tensors then in input_queues,
      # so about half of the hand-backs clear the idle buffer and the small model
      # resumes on the history from when the large model took over. Capture both
      # sides of every pair, plus prev_desire. Other shapes stay with jetlink.
      pairs = getattr(small, '_state_pairs', None)
      outputs = getattr(small, '_native_outputs', None)
      queues = getattr(small, 'input_queues', None)
      if not pairs or outputs is None or queues is None:
        return None
      held = []
      for name, next_name in pairs.items():
        if name not in queues or next_name not in outputs:
          return None
        held.append(queues[name])
        held.append(outputs[next_name])
      from jetlink.openpilot.warp import reset_queues
      return reset_queues(held, (), getattr(small, 'prev_desire', None))

    def in_control(self) -> bool:
      # Stock's, over cereal at the top level (qmpilot has no openpilot.cereal):
      # a poll that never waits; late, invalid or failing counts as in control
      try:
        if _MODELD_SM is not None:
          # modeld's, updated by modeld: read, never updated here
          sm = _MODELD_SM
          return bool(not (sm.all_alive(IN_CONTROL) and sm.all_valid(IN_CONTROL)) or self.engaged(sm))
        if self._sm is None:
          if time.monotonic() < self._sm_after:
            return True
          self._sm_after = time.monotonic() + RETRY_S
          from cereal import messaging
          self._sm = messaging.SubMaster(list(IN_CONTROL))
        self._sm.update(0)
        result = not (self._sm.all_alive(IN_CONTROL) and self._sm.all_valid(IN_CONTROL)) or self.engaged(self._sm)
      except Exception as e:
        if self._in_control_error != (text := f"{type(e).__name__}: {e}"):
          self._in_control_error = text
          try:
            self.log.exception("jetlink: in_control() failed: %s", text)
          except Exception:
            pass
        return True
      self._in_control_error = None
      return bool(result)

  return Adapter


def adapter():
  """The adapter, for jetlink's entry points that run as their own process."""
  return adapter_class()()


def owner_config():
  return adapter_class().owner_config()


def main() -> None:
  """jetlinkd: hold the USB gadget until manager stops this process."""
  adapter_class().main()


def _cloudlog():
  from openpilot.common.swaglog import cloudlog
  return cloudlog


class _NoJetlink:
  """The hooks with no usable jetlink checkout: the link off on every one."""

  def __init__(self, why: str | None):
    self._why = why

  def should_run(self, started, params, CP) -> bool:
    return False

  def status(self):
    return None

  def reason(self) -> str | None:
    return self._why if self._why and link_on() else None

  def prepare(self, chestnut: bool) -> bool:
    return False

  def attach(self, model, small, cam_w: int, cam_h: int):
    return model

  def handed_over(self, model) -> bool:
    return False

  def state(self, model) -> str:
    return 'none'

  def shutdown_step(self, should_shutdown: bool, reason: str = '') -> bool:
    return should_shutdown

  def request_shutdown(self, reason: str = '') -> bool:
    return False

  def shutdown_pending(self) -> bool:
    return False

  def model_state(self, ref: str) -> str | None:
    return None

  def lists_big_models(self) -> bool:
    return False

  def big_catalog(self, selector: int) -> dict | None:
    return None

  def listed_ref(self, ref: str) -> str | None:
    return None

  def runtime(self):
    return None

  def swap_events(self, tick_s: float):
    return None


def _log_failure(what: str, error: Exception) -> None:
  try:
    _cloudlog().error("jetlink: %s", what, exc_info=error)
  except Exception:
    pass


@functools.cache
def hooks():
  """What every hook line calls, one per process. Never raises."""
  try:
    import jetlink
    if getattr(jetlink, '__file__', None) is None:
      return _NoJetlink(None)   # an empty jetlink_repo, which Python takes for a namespace package
  except ModuleNotFoundError:
    return _NoJetlink(None)     # no checkout: the link does not exist on this device
  except Exception as e:
    _log_failure("jetlink failed to load", e)
    return _NoJetlink(f"jetlink failed to load: {type(e).__name__}: {e}")
  try:
    from jetlink.openpilot.hooks import Hooks
    return Hooks(API, adapter, link_on=link_on, log=_cloudlog)
  except Exception as e:
    _log_failure("jetlink unusable", e)
    try:
      from jetlink.openpilot.hooks import Off
    except Exception:
      return _NoJetlink(f"jetlink package too old for this build: {e}")
    return Off(str(e), link_on=link_on)


# -- what the hook lines call ----------------------------------------------------
# hooks() answers each as the link off on any failure; these only name them.

def should_run(started: bool, params, CP) -> bool:
  """manager's rule for jetlinkd: the link is on and no chestnut is fitted.
  jetlinkd runs onroad too: a gadget whose owner exits leaves the bus."""
  return hooks().should_run(started, params, CP)


def status():
  """One snapshot for the UI (jetlink.openpilot.Status), or None."""
  return hooks().status()


def reason() -> str | None:
  """Why the link the user turned on cannot run: hardwared's offroad alert."""
  return hooks().reason()


def prepare(chestnut: bool = False) -> bool:
  """modeld, before config_realtime_process: will the link join this modeld?"""
  return hooks().prepare(chestnut)


def attach(model, small, cam_w: int, cam_h: int):
  """modeld, once `small` is built: the model to run, `model` unless the link joined."""
  return hooks().attach(model, small, cam_w, cam_h)


def handed_over(model) -> bool:
  """modeld, after every run(): did the joining model change which model drives?"""
  return hooks().handed_over(model)


def state(model) -> str:
  """The big model's state, one of jetlink.openpilot.interface.STATES."""
  return hooks().state(model)


def request_shutdown(reason: str = '') -> bool:
  """hardwared, once, when the comma is about to power off for good."""
  return hooks().request_shutdown(reason)


def shutdown_pending() -> bool:
  """hardwared, every loop after request_shutdown(), until it puts DoShutdown."""
  return hooks().shutdown_pending()


def model_state(ref: str) -> str | None:
  """The big-model list: 'ready', 'downloaded' or None."""
  return hooks().model_state(ref)


def lists_big_models() -> bool:
  """Is the big-model list jetlink's model index (no chestnut fitted)?"""
  return hooks().lists_big_models()


def big_catalog(selector: int) -> dict | None:
  """The model index as a big-model catalog in sunnypilot's shape; None keeps the list."""
  return hooks().big_catalog(selector)


def listed_ref(ref: str) -> str | None:
  """The ref the list names a pick's ONNX under, for a pick it no longer names."""
  return hooks().listed_ref(ref)
