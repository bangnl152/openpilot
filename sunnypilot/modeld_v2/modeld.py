#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import os
from openpilot.system.hardware import TICI
from openpilot.selfdrive.modeld.helpers import chestnut_present
os.environ['DEV'] = 'QCOM' if TICI else 'CPU'
if chestnut_present():
  # this tinygrad takes the interface in DEV; AMD_IFACE is rejected
  os.environ['DEV'] += ';USB+AMD'
  os.environ['HCQDEV_WAIT_TIMEOUT_MS'] = '3000'
  # the GPU firmware is fetched once into the cache; ~/.cache is wiped every boot
  os.environ.setdefault('XDG_CACHE_HOME', '/data/tinycache')
from openpilot.selfdrive.modeld.chestnut_state import ChestnutState
import pickle
import threading
import time
import numpy as np
import cereal.messaging as messaging
from cereal import car, log
from cereal.services import SERVICE_LIST
from setproctitle import setproctitle
from cereal.messaging import PubMaster, SubMaster
from msgq.visionipc import VisionIpcClient, VisionStreamType, VisionBuf
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.system import sentry
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, smooth_value

from openpilot.sunnypilot.modeld_v2.fill_model_msg import fill_model_msg, fill_pose_msg, PublishState, get_curvature_from_output
from openpilot.sunnypilot.modeld_v2.constants import Plan
from openpilot.sunnypilot.modeld_v2.meta_helper import load_meta_constants
from openpilot.sunnypilot.modeld_v2.camera_offset_helper import CameraOffsetHelper
from openpilot.sunnypilot.modeld_v2.light_frame import get_light_warp_matrix

from openpilot.sunnypilot.livedelay.helpers import get_lat_delay
from openpilot.sunnypilot.modeld_v2.modeld_base import ModelStateBase
from openpilot.sunnypilot.models.helpers import get_active_bundle
from openpilot.sunnypilot import jetlink_adapter

PROCESS_NAME = "selfdrive.modeld.modeld_tinygrad"
BIG_MODEL_TIMEOUT = 60
# Cold boot: chestnut is in sysfs at SuperSpeed while the USB hub / companion
# panda are still settling; tinygrad's first libusb_open then returns Access
# denied (36ee93bfc09fde71 00000151). Retry inside the load budget instead of
# marking ChestnutModelError on that one shot.
CHESTNUT_USB_RETRY_S = 0.5
_CHESTNUT_USB_RETRY_MARKERS = (
  "access denied",
  "libusb_open",
  "insufficient permissions",
  "resource busy",
  "could not claim interface",
  "no device",
  "usberror",
)


def _chestnut_usb_retryable(exc: BaseException) -> bool:
  text = str(exc).lower()
  if any(m in text for m in _CHESTNUT_USB_RETRY_MARKERS):
    return True
  if isinstance(exc, ExceptionGroup):
    return any(_chestnut_usb_retryable(e) for e in exc.exceptions)
  return any(_chestnut_usb_retryable(e) for e in getattr(exc, "exceptions", ()) or ())


def _pkl_exists(path):
  from openpilot.common.file_chunker import get_manifest_path
  return os.path.exists(path) or os.path.exists(get_manifest_path(path))


def _find_driving_pkl(bundle):
  if (override := os.environ.get('COMBINED_MODEL_PKL')) and _pkl_exists(override):
    return override
  if bundle is None or not bundle.models:
    return None
  from openpilot.system.hardware.hw import Paths
  model_root = Paths.model_root()

  pkl_name = bundle.models[0].artifact.fileName
  pkl_path = os.path.join(model_root, pkl_name)
  if _pkl_exists(pkl_path):
    return pkl_path


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


class ModelState(ModelStateBase):
  inputs: dict[str, np.ndarray]
  prev_desire: np.ndarray

  def __init__(self, cam_w: int, cam_h: int, chestnut: bool = False):
    ModelStateBase.__init__(self)
    self.chestnut = chestnut

    env_pkl = os.environ.get('COMBINED_MODEL_PKL')
    if env_pkl and os.path.exists(env_pkl):
      model_bundle = None
    else:
      model_bundle = get_active_bundle(chestnut=chestnut)
    self.generation = model_bundle.generation if model_bundle is not None else None
    overrides = {override.key: override.value for override in model_bundle.overrides} if model_bundle else {}

    self.LAT_SMOOTH_SECONDS = float(overrides.get('lat', ".0"))
    self.LONG_SMOOTH_SECONDS = float(overrides.get('long', ".0"))
    self.MIN_LAT_CONTROL_SPEED = 0.3
    self.PLANPLUS_CONTROL: float = 1.0

    pkl_path = _find_driving_pkl(model_bundle)
    which = "big model" if chestnut else "small model"
    assert pkl_path is not None, f"No driving pkl found for {which} — all models must be compiled with compile_modeld.py"
    self._init_combined(pkl_path, cam_w, cam_h, model_bundle)

  def _init_combined(self, pkl_path, cam_w, cam_h, bundle):
    from tinygrad.tensor import Tensor
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
    from openpilot.sunnypilot.modeld_v2.compile_modeld import derive_frame_skip, make_split_input_queues
    from openpilot.sunnypilot.modeld_v2.plain_artifact import is_plain_artifact, load_plain_model
    from openpilot.common.file_chunker import open_file_chunked
    from openpilot.selfdrive.modeld.helpers import load_oob

    cloudlog.warning(f"loading combined pkl: {pkl_path} chestnut={self.chestnut}")
    if is_plain_artifact(pkl_path):
      dev_map = None if TICI else {'AMD': 'CPU', 'QCOM': 'CPU'}
      jits = load_plain_model(pkl_path, device_map=dev_map, verify=False)
    else:
      with open_file_chunked(pkl_path) as f:
        is_oob = f.read(10)[8:10] == b'\x80\x05'
      with open_file_chunked(pkl_path) as f:
        jits = load_oob(f) if is_oob else pickle.load(f)

    self.DEV = ('AMD' if self.chestnut else 'QCOM') if TICI else 'CPU'
    if TICI and 'input_devices' in jits and 'model' in jits['input_devices']:
      self.DEV = jits['input_devices']['model']

    metadata = jits['metadata']
    self._native = 'input_specs' in jits and 'run' in jits
    self._packed = 'run_policy' in jits
    resolution_runner = jits.get((cam_w, cam_h))
    resolution_names = set(getattr(resolution_runner, 'input_names', None) or ())
    # A camera-size entry is the fused model when every input it declares is a
    # packed queue. Warp entries declare frame/tfm, so they stay with run_policy.
    # The declared set may omit a queue; it does not have to be CTMV2's full list.
    fused_inputs = {'img_q', 'big_img_q', 'feat_q', 'desire_q', 'packed_npy_inputs'}
    self._resolution_fused = (
      not self._native and not self._packed and 'run_model' not in jits
      and 'packed_npy_inputs' in resolution_names
      and resolution_names <= fused_inputs
    )
    self._fused = 'run_model' in jits or self._resolution_fused
    self.WARP_DEV = metadata.get('warp_dev', 'QCOM') if TICI and self._packed else self.DEV
    nv12_info = get_nv12_info(cam_w, cam_h)
    self._fused_frame_bytes = nv12_info[0] * (nv12_info[1] + nv12_info[2])
    if self._native:
      self._init_native(jits, cam_w, cam_h, nv12_info, bundle)
      return
    if self._fused:
      from openpilot.sunnypilot.modeld_v2.compile_modeld import make_fused_input_queues
    elif self._packed:
      from openpilot.sunnypilot.modeld_v2.compile_modeld import make_packed_input_queues

    if 'model' in metadata:
      model_metadata = metadata['model']
      self.vision_output_slices = model_metadata['output_slices']
      self.policy_output_slices = {}
      self._policy_slices_list = []
      self._combined_model_type = 'supercombo'
      self._vision_input_names = [k for k in model_metadata['input_shapes'] if 'img' in k]
      from openpilot.sunnypilot.modeld_v2.compile_modeld import make_supercombo_input_queues
      frame_skip = derive_frame_skip({}, model_metadata['input_shapes'])
      if self._fused:
        self.input_queues, self.numpy_inputs = make_fused_input_queues(
          model_metadata['input_shapes'], frame_skip, self.DEV, self._fused_frame_bytes, is_supercombo=True)
      elif self._packed:
        self.input_queues, self.numpy_inputs = make_packed_input_queues(
          model_metadata['input_shapes'], frame_skip, self.DEV, is_supercombo=True, warp_device=self.WARP_DEV)
      else:
        self.input_queues, self.numpy_inputs = make_supercombo_input_queues(model_metadata['input_shapes'], frame_skip, device=self.DEV)
    else:
      vision_metadata = metadata['vision']
      policy_keys = [k for k in metadata if k not in ('vision', 'warp_dev')]
      if policy_keys == ['policy']:
        self._combined_model_type = 'split'
      else:
        self._combined_model_type = 'multi_policy'
      self.vision_output_slices = vision_metadata['output_slices']
      self._policy_keys = policy_keys
      self._policy_slices_list = [metadata[k]['output_slices'] for k in policy_keys]
      self.policy_output_slices = self._policy_slices_list[0]
      self._has_on_policy = any('on' in k.lower() for k in policy_keys)
      self._on_policy_has_plan = any('plan' in s for k, s in zip(policy_keys, self._policy_slices_list, strict=True) if 'on' in k.lower())
      first_policy_metadata = metadata[policy_keys[0]]
      vision_input_shapes = vision_metadata['input_shapes']
      policy_input_shapes = first_policy_metadata['input_shapes']
      self._vision_input_names = [k for k in vision_input_shapes if 'img' in k]
      frame_skip = derive_frame_skip(vision_input_shapes, policy_input_shapes)
      if self._fused:
        self.input_queues, self.numpy_inputs = make_fused_input_queues(
          {**vision_input_shapes, **policy_input_shapes}, frame_skip, self.DEV, self._fused_frame_bytes)
      elif self._packed:
        self.input_queues, self.numpy_inputs = make_packed_input_queues(
          {**vision_input_shapes, **policy_input_shapes}, frame_skip, self.DEV, warp_device=self.WARP_DEV)
      else:
        self.input_queues, self.numpy_inputs = make_split_input_queues(vision_input_shapes, policy_input_shapes, frame_skip, device=self.DEV)

    from openpilot.sunnypilot.modeld_v2.parse_model_outputs_split import Parser as SplitParser
    from openpilot.sunnypilot.modeld_v2.parse_model_outputs import Parser as CombinedParser
    self.parser = SplitParser() if self._combined_model_type != 'supercombo' else CombinedParser()

    is_20hz = bundle.is20hz if bundle else self._combined_model_type in ('split', 'multi_policy')
    if is_20hz:
      from openpilot.sunnypilot.models.split_model_constants import SplitModelConstants
      self.constants = SplitModelConstants()
    else:
      from openpilot.sunnypilot.modeld_v2.constants import ModelConstants
      self.constants = ModelConstants()

    self.prev_desire = np.zeros(self.constants.DESIRE_LEN, dtype=np.float32)
    self.full_frames: dict = {}
    self._blob_cache: dict = {}
    self.frame_buf_params = dict.fromkeys(self._vision_input_names, nv12_info)

    if self._fused:
      from tinygrad.device import Device
      named = jits.get('run_model')
      if self._resolution_fused:
        self._run_model = resolution_runner
      elif isinstance(named, dict):
        self._run_model = named[(cam_w, cam_h)]
      else:
        self._run_model = named
      self._run_model(**self._fused_kwargs())
      Device[self.DEV].synchronize()
      return

    road_name = next(k for k in self._vision_input_names if 'big' not in k)
    yuv_size = self.frame_buf_params[road_name][3]
    if self._packed:
      self._run_policy = jits['run_policy']
      self._warp = jits[(cam_w, cam_h)]
      self._packed_uploads = [
        (self.input_queues[qk].uop.base.realized.ensure_allocated(), memoryview(self.numpy_inputs[nk]).cast('B'))
        for qk, nk in (('tfm', 'tfm'), ('big_tfm', 'big_tfm'), ('packed_npy_inputs', '_packed'))
        if qk in self.input_queues and nk in self.numpy_inputs
      ]
      self._warp(
        tfm=self.input_queues['tfm'], big_tfm=self.input_queues['big_tfm'],
        frame=Tensor(np.zeros(yuv_size, dtype=np.uint8), device=self.WARP_DEV).contiguous().realize(),
        big_frame=Tensor(np.zeros(yuv_size, dtype=np.uint8), device=self.WARP_DEV).contiguous().realize())
      return

    self._run_policy = jits[(cam_w, cam_h)]['run_policy']
    self._warp_enqueue = jits[(cam_w, cam_h)]['warp_enqueue']
    self._warp_enqueue(
      **self.input_queues,
      frame=Tensor(np.zeros(yuv_size, dtype=np.uint8), device=self.DEV).contiguous().realize(),
      big_frame=Tensor(np.zeros(yuv_size, dtype=np.uint8), device=self.DEV).contiguous().realize())

  def _init_native(self, jits, cam_w, cam_h, nv12_info, bundle):
    import base64
    import math
    from pathlib import Path
    from tinygrad.device import Buffer, Device
    from tinygrad.dtype import dtypes
    from tinygrad.helpers import round_up
    from tinygrad.tensor import Tensor
    from tinygrad.uop.ops import UOp
    from openpilot.sunnypilot.modeld_v2.plain_artifact import load_plain_model
    from openpilot.sunnypilot.modeld_v2.parse_model_outputs import Parser as CombinedParser

    def _input_view(buffer: Buffer, shape: tuple[int, ...], dtype, offset: int) -> Tensor:
      view = buffer.view(math.prod(shape), dtype, offset).ensure_allocated()
      return Tensor(UOp.from_buffer(view)).reshape(shape)

    dev_map = None if TICI else {'AMD': 'CPU', 'QCOM': 'CPU'}
    self.DEV = jits['input_specs']['new_img'][2] if TICI else 'CPU'
    self.WARP_DEV = self.DEV
    self._combined_model_type = 'supercombo'
    self.vision_output_slices = pickle.loads(base64.b64decode(jits['metadata']['metadata']['output_slices']))
    self.policy_output_slices = {}
    self._policy_slices_list = []
    self._vision_input_names = ['img', 'big_img']

    input_shapes = {name: (tuple(shape), np.dtype(dtype)) for name, (shape, dtype, _) in jits['input_specs'].items()}
    self._state_pairs = {name: f'next_{name}' for name in input_shapes if f'next_{name}' in jits['metadata']['output_shapes']}

    models_dir = Path(__file__).resolve().parent / 'models'
    warp_prefix = 'big_' if self.chestnut else ''
    warp_path = models_dir / f'{warp_prefix}driving_warp_{cam_w}x{cam_h}_tinygrad.pkl'
    assert warp_path.is_file(), f"Missing warp artifact: {warp_path}"
    self._run_warp = load_plain_model(str(warp_path), device_map=dev_map, verify=False)['run']
    self._run_lightwarp = None
    has_light_img = 'light_img' in input_shapes
    if has_light_img:
      light_warp_path = models_dir / f'{warp_prefix}driving_lightwarp_{cam_w}x{cam_h}_tinygrad.pkl'
      assert light_warp_path.is_file(), f"Missing lightwarp artifact: {light_warp_path}"
      self._run_lightwarp = load_plain_model(str(light_warp_path), device_map=dev_map, verify=False)['run']
    self._run_model = jits['run']

    self.input_queues = {
      name: Tensor(np.zeros(shape, dtype=dtype), device=self.DEV).realize()
      for name, (shape, dtype) in input_shapes.items() if name in self._state_pairs
    }
    from tinygrad.dtype import _from_np_dtype
    warped_inputs = {'new_img', 'light_img'} if has_light_img else {'new_img'}
    packed_specs = {'tfm_pair': ((2, 3, 3), np.dtype(np.float32))}
    if has_light_img:
      packed_specs['light_tfm'] = ((1, 3, 3), np.dtype(np.float32))
    packed_specs |= {
      name: (shape, dt) for name, (shape, dt) in input_shapes.items()
      if name not in self._state_pairs and name not in warped_inputs
    }
    npy_size = sum(round_up(math.prod(shape) * dt.itemsize, 128) for shape, dt in packed_specs.values())
    self._native_packed = np.zeros(npy_size + 2 * self._fused_frame_bytes, dtype=np.uint8)
    self._native_host = Buffer('PYTHON', len(self._native_packed), dtypes.uint8, opaque=memoryview(self._native_packed))
    self._native_device = Buffer(self.DEV, len(self._native_packed), dtypes.uint8).ensure_allocated()

    self.numpy_inputs = {}
    light_tfm_view = None
    offset = 0
    for name, (shape, dt) in packed_specs.items():
      arr = np.ndarray(shape, dtype=dt, buffer=self._native_packed, offset=offset)
      tg_dt = _from_np_dtype(dt)
      if name == 'tfm_pair':
        self.numpy_inputs['tfm'] = arr[0]
        self.numpy_inputs['big_tfm'] = arr[1]
        tfm_view = _input_view(self._native_device, shape, tg_dt, offset)
      elif name == 'light_tfm':
        self.numpy_inputs['light_tfm'] = arr[0]
        light_tfm_view = _input_view(self._native_device, shape, tg_dt, offset)
      else:
        self.numpy_inputs[name] = arr
        self.input_queues[name] = _input_view(self._native_device, shape, tg_dt, offset)
      offset += round_up(arr.nbytes, 128)
    self._native_frames = self._native_packed[npy_size:].reshape(2, self._fused_frame_bytes)
    if 'input_frame' in self._run_warp.input_names:
      self._native_warp_inputs = {
        'input_frame': _input_view(self._native_device, self._native_frames.shape, dtypes.uint8, npy_size),
        'M_inv': tfm_view,
      }
    else:
      self._native_warp_inputs = {
        'frame': _input_view(self._native_device, (self._fused_frame_bytes,), dtypes.uint8, npy_size),
        'big_frame': _input_view(self._native_device, (self._fused_frame_bytes,), dtypes.uint8, npy_size + self._fused_frame_bytes),
        'M_inv': tfm_view,
      }
    self._native_lightwarp_inputs = None
    if self._run_lightwarp is not None:
      if 'input_frame' in self._run_lightwarp.input_names:
        light_frame_view = self._native_warp_inputs['input_frame'] if 'input_frame' in self._native_warp_inputs else _input_view(
          self._native_device, self._native_frames.shape, dtypes.uint8, npy_size)
        self._native_lightwarp_inputs = {'input_frame': light_frame_view, 'M_inv': light_tfm_view}
      else:
        light_frame_view = self._native_warp_inputs['frame'] if 'frame' in self._native_warp_inputs else _input_view(
          self._native_device, (self._fused_frame_bytes,), dtypes.uint8, npy_size)
        self._native_lightwarp_inputs = {'frame': light_frame_view, 'M_inv': light_tfm_view}

    # Double-buffer state_* and next_state_* to avoid read-write races inside temporal shift kernels.
    self._native_outputs = {
      name: Tensor(np.zeros(shape, dtype=dtype), device=self.DEV).realize()
      for name, (shape, dtype, _) in jits['output_specs'].items()
    }

    self.parser = CombinedParser()
    is_20hz = bundle.is20hz if bundle else False
    if is_20hz:
      from openpilot.sunnypilot.models.split_model_constants import SplitModelConstants
      self.constants = SplitModelConstants()
    else:
      from openpilot.sunnypilot.modeld_v2.constants import ModelConstants
      self.constants = ModelConstants()

    self.prev_desire = np.zeros(self.constants.DESIRE_LEN, dtype=np.float32)
    self.full_frames = {}
    self._blob_cache = {}
    self.frame_buf_params = dict.fromkeys(self._vision_input_names, nv12_info)

    # Warm up warp + model once, then reset recurrent state to clean zeros.
    self.numpy_inputs['tfm'][:, :] = np.eye(3, dtype=np.float32)
    self.numpy_inputs['big_tfm'][:, :] = np.eye(3, dtype=np.float32)
    if 'light_tfm' in self.numpy_inputs:
      self.numpy_inputs['light_tfm'][:, :] = np.eye(3, dtype=np.float32)
    self._native_device.copy_from(self._native_host)
    self.input_queues['new_img'] = self._run_warp(**self._native_warp_inputs)
    if self._run_lightwarp is not None:
      self.input_queues['light_img'] = self._run_lightwarp(**self._native_lightwarp_inputs)
    self._run_model(output_buffers=self._native_outputs, **self.input_queues)
    Device[self.DEV].synchronize()
    self._native_packed[:] = 0
    for name, next_name in self._state_pairs.items():
      self.input_queues[name].assign(0).realize()
      self._native_outputs[next_name].assign(0).realize()
    Device[self.DEV].synchronize()


  @property
  def mlsim(self) -> bool:
    return bool(self.generation is not None and self.generation >= 11)

  @property
  def vision_input_names(self) -> list[str]:
    return self._vision_input_names

  @property
  def desire_key(self) -> str:
    return next(k for k in self.numpy_inputs if k.startswith('desire'))


  def _fused_kwargs(self) -> dict:
    """Pass the inputs this runner declares. Older fakes have no input_names."""
    names = getattr(self._run_model, 'input_names', None)
    if not names:
      from openpilot.sunnypilot.modeld_v2.compile_modeld import PACKED_POLICY_INPUTS
      names = [name for name in PACKED_POLICY_INPUTS if name in self.input_queues]
    missing = [name for name in names if name not in self.input_queues]
    if missing:
      raise RuntimeError(f"fused model inputs not queued: {missing}")
    return {name: self.input_queues[name] for name in names}

  def run(self, bufs: dict[str, VisionBuf], transforms: dict[str, np.ndarray],
                inputs: dict[str, np.ndarray], prepare_only: bool) -> dict[str, np.ndarray] | None:
    from tinygrad.tensor import Tensor

    if not self._fused and not self._native:
      for key in bufs.keys():
        ptr = np.frombuffer(bufs[key].data, dtype=np.uint8).ctypes.data
        yuv_size = self.frame_buf_params[key][3]
        cache_key = (key, ptr)
        if cache_key not in self._blob_cache:
          self._blob_cache[cache_key] = Tensor.from_blob(ptr, (yuv_size,), dtype='uint8', device=self.WARP_DEV)
        self.full_frames[key] = self._blob_cache[cache_key]

    desire_key = self.desire_key
    inputs[desire_key][0] = 0
    self.numpy_inputs[desire_key][:] = np.where(inputs[desire_key] - self.prev_desire > .99, inputs[desire_key], 0)
    self.prev_desire[:] = inputs[desire_key]
    for key in ('traffic_convention', 'lateral_control_params', 'action_t'):
      if key in self.numpy_inputs and key in inputs:
        self.numpy_inputs[key][:] = inputs[key]

    road_key = next(n for n in bufs if 'big' not in n)
    wide_key = next(n for n in bufs if 'big' in n)
    self.numpy_inputs['tfm'][:, :] = transforms[road_key].reshape(3, 3)
    self.numpy_inputs['big_tfm'][:, :] = transforms[wide_key].reshape(3, 3)
    if 'light_tfm' in self.numpy_inputs and 'light' in transforms:
      self.numpy_inputs['light_tfm'][:, :] = transforms['light'].reshape(3, 3)
    if self._packed:
      # Policy/warp tensors live on DEV/WARP_DEV; copy numpy views directly into
      # the realized buffers without running tinygrad's scheduler every frame.
      for buf, mv in self._packed_uploads:
        buf.allocator._copyin(buf._buf, mv)

    if self._native:
      from tinygrad.device import Device
      road_buf = bufs[road_key].data if hasattr(bufs[road_key], 'data') else bufs[road_key]
      wide_buf = bufs[wide_key].data if hasattr(bufs[wide_key], 'data') else bufs[wide_key]
      np.copyto(self._native_frames[0], np.frombuffer(road_buf, dtype=np.uint8, count=self._fused_frame_bytes))
      np.copyto(self._native_frames[1], np.frombuffer(wide_buf, dtype=np.uint8, count=self._fused_frame_bytes))
      self._native_device.copy_from(self._native_host)
      self.input_queues['new_img'] = self._run_warp(**self._native_warp_inputs)
      if self._run_lightwarp is not None:
        self.input_queues['light_img'] = self._run_lightwarp(**self._native_lightwarp_inputs)
      self._run_model(output_buffers=self._native_outputs, **self.input_queues)
      for name, next_name in self._state_pairs.items():
        self.input_queues[name], self._native_outputs[next_name] = self._native_outputs[next_name], self.input_queues[name]
      if prepare_only:
        Device[self.DEV].synchronize()
        return None
      raw_outputs = self._native_outputs['outputs']
    elif self._fused:
      from tinygrad.device import Device
      self.numpy_inputs['frame'][:] = np.frombuffer(bufs[road_key].data, dtype=np.uint8, count=self._fused_frame_bytes)
      self.numpy_inputs['big_frame'][:] = np.frombuffer(bufs[wide_key].data, dtype=np.uint8, count=self._fused_frame_bytes)
      # the queues only advance inside run_model, so it must run on dropped frames too
      raw_outputs = self._run_model(**self._fused_kwargs())
      if prepare_only:
        Device[self.DEV].synchronize()
        return None
    elif self._packed:
      from openpilot.sunnypilot.modeld_v2.compile_modeld import PACKED_WARP_INPUTS, PACKED_POLICY_INPUTS
      warped = self._warp(**{k: self.input_queues[k] for k in PACKED_WARP_INPUTS},
                          frame=self.full_frames[road_key], big_frame=self.full_frames[wide_key])
      # the queues only advance inside run_policy, so it must run on dropped frames too
      raw_outputs = self._run_policy(**{k: self.input_queues[k] for k in PACKED_POLICY_INPUTS if k in self.input_queues}, warped=warped)
      if prepare_only:
        if self.chestnut:
          from tinygrad.device import Device
          Device[self.DEV].synchronize()
        return None
    elif prepare_only:
      self._warp_enqueue(**self.input_queues, frame=self.full_frames[road_key], big_frame=self.full_frames[wide_key])
      return None
    else:
      raw_outputs = self._run_policy(**self.input_queues, frame=self.full_frames[road_key], big_frame=self.full_frames[wide_key])

    if self._combined_model_type == 'supercombo':
      if isinstance(raw_outputs, tuple):
        raw_outputs = raw_outputs[0]
      model_output = raw_outputs.numpy().flatten()
      if self.chestnut and not np.all(np.isfinite(model_output)):
        raise RuntimeError("chestnut model output not finite")
      sliced = {k: model_output[np.newaxis, v] for k, v in self.vision_output_slices.items()}
      outputs = self.parser.parse_outputs(sliced)
      if 'prev_feat' in self.numpy_inputs and 'hidden_state' in self.vision_output_slices:
        self.numpy_inputs['prev_feat'][:] = model_output[self.vision_output_slices['hidden_state']]
    else:
      vision_output = raw_outputs[0].numpy().flatten()
      vision_sliced = {k: vision_output[np.newaxis, v] for k, v in self.vision_output_slices.items()}
      outputs = self.parser.parse_vision_outputs(vision_sliced)

      for i, policy_slices in enumerate(self._policy_slices_list):
        policy_output = raw_outputs[i + 1].numpy().flatten()
        policy_sliced = {k: policy_output[np.newaxis, v] for k, v in policy_slices.items()}
        parsed = self.parser.parse_policy_outputs(policy_sliced)
        if 'off' in self._policy_keys[i] and self._on_policy_has_plan:
          parsed.pop('plan', None)
        outputs.update(parsed)

      if 'planplus' in outputs and 'plan' in outputs:
        outputs['plan'] = outputs['plan'] + outputs['planplus']

    if 'desired_curvature' in outputs and 'prev_desired_curv' in self.numpy_inputs:
      buf = self.numpy_inputs['prev_desired_curv']
      buf[0, :-1] = buf[0, 1:]
      buf[0, -1, :] = outputs['desired_curvature'][0, :] if not self.mlsim else 0

    return outputs

  def get_action_from_model(self, model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                            lat_action_t: float, long_action_t: float, v_ego: float) -> log.ModelDataV2.Action:
    if 'action' not in model_output:
      plan = model_output['plan'][0]
      desired_accel, should_stop = get_accel_from_plan(plan[:, Plan.VELOCITY][:, 0], plan[:, Plan.ACCELERATION][:, 0], self.constants.T_IDXS,
                                                       action_t=long_action_t)
      curvature_plan = (plan + (self.PLANPLUS_CONTROL - 1.0) * model_output['planplus'][0]
                        if 'planplus' in model_output and self.PLANPLUS_CONTROL != 1.0 else plan)
      desired_curvature = get_curvature_from_output(model_output, curvature_plan, v_ego, lat_action_t, self.mlsim)
    else:
      desired_accel = model_output['action'][0, 1]
      desired_curvature = model_output['action'][0, 0] / (max(1.0, v_ego))**2
      should_stop = v_ego < 0.3 and desired_accel < 0.1
    desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, self.LONG_SMOOTH_SECONDS)

    if self.generation is not None and self.generation >= 10: # smooth curvature for post FOF models
      if v_ego > self.MIN_LAT_CONTROL_SPEED:
        desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, self.LAT_SMOOTH_SECONDS)
      else:
        desired_curvature = prev_action.desiredCurvature

    return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature),desiredAcceleration=float(desired_accel), shouldStop=bool(should_stop))


def _enable_chestnut_realtime() -> None:
  if TICI:
    try:
      from openpilot.system.hardware.tici.hardware import affine_irq
      affine_irq(6, "xhci-hcd:usb3")
    except Exception:
      cloudlog.exception("failed to affine chestnut USB3 IRQ")
  config_realtime_process(7, 54)


def main(demo=False):
  cloudlog.warning("modeld init")

  sentry.set_tag("daemon", PROCESS_NAME)
  cloudlog.bind(daemon=PROCESS_NAME)
  setproctitle(PROCESS_NAME)
  CHESTNUT = chestnut_present()
  if not CHESTNUT:
    # before going realtime: prepare() starts tinygrad's device thread
    jetlink_adapter.prepare(CHESTNUT)
    # The eGPU saturates a core, so leave realtime scheduling off while it is attached.
    config_realtime_process(7, 54)

  params = Params()
  params.put_bool("ChestnutLoading", CHESTNUT)
  params.remove("ChestnutActive")

  # visionipc clients
  while True:
    available_streams = VisionIpcClient.available_streams("camerad", block=False)
    if available_streams:
      use_extra_client = VisionStreamType.VISION_STREAM_WIDE_ROAD in available_streams and VisionStreamType.VISION_STREAM_ROAD in available_streams
      main_wide_camera = VisionStreamType.VISION_STREAM_ROAD not in available_streams
      break
    time.sleep(.1)

  vipc_client_main_stream = VisionStreamType.VISION_STREAM_WIDE_ROAD if main_wide_camera else VisionStreamType.VISION_STREAM_ROAD
  vipc_client_main = VisionIpcClient("camerad", vipc_client_main_stream, True)
  vipc_client_extra = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, False)
  cloudlog.warning(f"vision stream set up, main_wide_camera: {main_wide_camera}, use_extra_client: {use_extra_client}")

  while not vipc_client_main.connect(False):
    time.sleep(0.1)
  while use_extra_client and not vipc_client_extra.connect(False):
    time.sleep(0.1)

  cloudlog.warning(f"connected main cam with buffer size: {vipc_client_main.buffer_len} ({vipc_client_main.width} x {vipc_client_main.height})")
  if use_extra_client:
    cloudlog.warning(f"connected extra cam with buffer size: {vipc_client_extra.buffer_len} ({vipc_client_extra.width} x {vipc_client_extra.height})")

  cloudlog.warning("loading model")
  st = time.monotonic()
  model = None
  small_model = None
  if CHESTNUT:
    big_model = None

    def load_big():
      nonlocal big_model
      deadline = time.monotonic() + BIG_MODEL_TIMEOUT
      attempt = 0
      while True:
        attempt += 1
        try:
          big_model = ModelState(cam_w=vipc_client_main.width, cam_h=vipc_client_main.height, chestnut=True)
          if attempt > 1:
            cloudlog.warning(f"chestnut load succeeded on attempt {attempt}")
          return
        except Exception as e:
          remaining = deadline - time.monotonic()
          if remaining <= CHESTNUT_USB_RETRY_S or not _chestnut_usb_retryable(e):
            cloudlog.exception("chestnut load failed")
            return
          cloudlog.warning(f"chestnut USB not ready (attempt {attempt}): {e}; retry in {CHESTNUT_USB_RETRY_S:.1f}s")
          time.sleep(CHESTNUT_USB_RETRY_S)

    loader = threading.Thread(target=load_big, daemon=True)
    loader.start()
    loader.join(BIG_MODEL_TIMEOUT + 1.0)
    model = big_model
    if model is None:
      params.put_bool("ChestnutModelError", True)
    params.put_bool("ChestnutActive", model is not None)
    if model is not None:
      params.remove("ChestnutModelError")

  if model is None or CHESTNUT:
    try:
      small_model = ModelState(cam_w=vipc_client_main.width, cam_h=vipc_client_main.height, chestnut=False)
    except Exception:
      if model is None:
        raise
      cloudlog.exception("small model load failed")
      small_model = None
  if model is None:
    model = small_model
  # chestnut owns the big model; jetlink must not replace it
  joined = None
  if not CHESTNUT and small_model is not None:
    # the joining model drives as small_model until the big model is ready
    unjoined = model
    model = jetlink_adapter.attach(model, small_model, vipc_client_main.width, vipc_client_main.height)
    joined = model if model is not unjoined else None
  params.put_bool("ChestnutLoading", False)
  assert model is not None
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting")

  # messaging
  pm = PubMaster(["modelV2", "drivingModelData", "cameraOdometry", "modelDataV2SP"] + (["chestnutState"] if CHESTNUT else []))
  sm = SubMaster(["deviceState", "carState", "roadCameraState", "liveCalibration", "driverMonitoringState", "carControl", "carControlSP", "liveDelay"])
  # jetlink asks this one whether anything is in control: no reader of its own on carState
  jetlink_adapter.share_submaster(sm)

  publish_state = PublishState()
  chestnut_state = ChestnutState(pm, model.chestnut) if CHESTNUT else None

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., 1. / model.constants.MODEL_FREQ)
  frame_id = 0
  last_vipc_frame_id = 0
  run_count = 0

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  model_transform_extra = np.zeros((3, 3), dtype=np.float32)
  model_transform_light = np.zeros((3, 3), dtype=np.float32)
  live_calib_seen = False
  buf_main, buf_extra = None, None
  meta_main = FrameMeta()
  meta_extra = FrameMeta()
  camera_offset_helper = CameraOffsetHelper()


  if demo:
    CP = get_demo_car_params()
  else:
    CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("modeld got CarParams: %s", CP.brand)

  # TODO Move smooth seconds to action function
  long_delay = CP.longitudinalActuatorDelay + model.LONG_SMOOTH_SECONDS
  prev_action = log.ModelDataV2.Action()

  DH = DesireHelper()
  meta_constants = load_meta_constants()

  if CHESTNUT:
    # Enable RT + gc.disable() after big-model load finishes so startup cannot trip RT throttling;
    # the 20 Hz loop runs on core 7 alongside dmonitoringmodeld (RT 5) while xhci-hcd:usb3 IRQs run on core 6.
    _enable_chestnut_realtime()

  while True:
    # Keep receiving frames until we are at least 1 frame ahead of previous extra frame
    while meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
      buf_main = vipc_client_main.recv()
      meta_main = FrameMeta(vipc_client_main)
      if buf_main is None:
        break

    if buf_main is None:
      cloudlog.debug("vipc_client_main no frame")
      continue

    if use_extra_client:
      # Keep receiving extra frames until frame id matches main camera
      while True:
        buf_extra = vipc_client_extra.recv()
        meta_extra = FrameMeta(vipc_client_extra)
        if buf_extra is None or meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
          break

      if buf_extra is None:
        cloudlog.debug("vipc_client_extra no frame")
        continue

      if abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > 10000000:
        cloudlog.error(f"frames out of sync! main: {meta_main.frame_id} ({meta_main.timestamp_sof / 1e9:.5f}),\
                       extra: {meta_extra.frame_id} ({meta_extra.timestamp_sof / 1e9:.5f})")

    else:
      # Use single camera
      buf_extra = buf_main
      meta_extra = meta_main

    sm.update(0)
    desire = DH.desire
    is_rhd = sm["driverMonitoringState"].isRHD
    frame_id = sm["roadCameraState"].frameId
    v_ego = max(sm["carState"].vEgo, 0.)
    if sm.frame % 60 == 0:
      model.lat_delay = get_lat_delay(params, sm["liveDelay"].lateralDelay)
      model.PLANPLUS_CONTROL = params.get("PlanplusControl", return_default=True)
      camera_offset_helper.set_offset(params.get("CameraOffset", return_default=True))
    lat_delay = model.lat_delay + model.LAT_SMOOTH_SECONDS
    if sm.updated["liveCalibration"] and sm.seen['roadCameraState'] and sm.seen['deviceState']:
      device_from_calib_euler = np.array(sm["liveCalibration"].rpyCalib, dtype=np.float32)
      dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['roadCameraState'].sensor))]
      main_intrinsics = dc.ecam.intrinsics if main_wide_camera else dc.fcam.intrinsics
      model_transform_main = get_warp_matrix(device_from_calib_euler, main_intrinsics, False).astype(np.float32)
      model_transform_extra = get_warp_matrix(device_from_calib_euler, dc.ecam.intrinsics, True).astype(np.float32)
      model_transform_main, model_transform_extra = camera_offset_helper.update(model_transform_main, model_transform_extra, sm, main_wide_camera)
      model_transform_light = get_light_warp_matrix(device_from_calib_euler, main_intrinsics)
      live_calib_seen = True

    traffic_convention = np.zeros(2)
    traffic_convention[int(is_rhd)] = 1

    vec_desire = np.zeros(model.constants.DESIRE_LEN, dtype=np.float32)
    if desire >= 0 and desire < model.constants.DESIRE_LEN:
      vec_desire[desire] = 1

    # tracked dropped frames
    vipc_dropped_frames = max(0, meta_main.frame_id - last_vipc_frame_id - 1)
    frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
    if run_count < 10: # let frame drops warm up
      frame_dropped_filter.x = 0.
      frames_dropped = 0.
    run_count = run_count + 1

    frame_drop_ratio = frames_dropped / (1 + frames_dropped)
    prepare_only = vipc_dropped_frames > 0
    if prepare_only:
      cloudlog.error(f"skipping model eval. Dropped {vipc_dropped_frames} frames")

    bufs = {name: buf_extra if 'big' in name else buf_main for name in model.vision_input_names}
    transforms = {name: model_transform_extra if 'big' in name else model_transform_main for name in model.vision_input_names}
    transforms['light'] = model_transform_light
    inputs:dict[str, np.ndarray] = {
      model.desire_key: vec_desire,
      'traffic_convention': traffic_convention,
    }

    if 'lateral_control_params' in model.numpy_inputs:
      inputs['lateral_control_params'] = np.array([v_ego, lat_delay], dtype=np.float32)

    # the joining model shows the small model's inputs, but its large model may take action_t
    if 'action_t' in model.numpy_inputs or joined is not None:
      frame_delay = DT_MDL # compensate for time passed since the frame was captured: current_time - timestamp_eof is 50ms on average
      action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
      inputs['action_t'] = np.array([lat_delay + frame_delay + action_delay, long_delay + frame_delay + action_delay], dtype=np.float32)

    model.v_ego = v_ego  # vf: jetlink's large model allows more held frames below 60 km/h
    model.steer_deg = sm['carState'].steeringAngleDeg  # vf: jetlink's shadow join takes over near straight
    model.frame_drop_ratio = frame_drop_ratio

    mt1 = time.perf_counter()
    try:
      model_output = model.run(bufs, transforms, inputs, prepare_only)
      if jetlink_adapter.handed_over(model):
        # a swap or a hand-back stalls a frame or two: those drops are not lag
        run_count = 0
    except Exception:
      if not model.chestnut:
        raise
      cloudlog.exception("chestnut failed, falling back to small")
      params.put_bool("ChestnutModelError", True)
      params.put_bool("ChestnutActive", False)
      assert small_model is not None
      model = small_model
      if chestnut_state is not None:
        chestnut_state.big = False
      long_delay = CP.longitudinalActuatorDelay + model.LONG_SMOOTH_SECONDS
      run_count = 0
      model_output = None
    mt2 = time.perf_counter()
    model_execution_time = mt2 - mt1

    if model_output is not None:
      modelv2_send = messaging.new_message('modelV2')
      drivingdata_send = messaging.new_message('drivingModelData')
      posenet_send = messaging.new_message('cameraOdometry')
      mdv2sp_send = messaging.new_message('modelDataV2SP')

      action = model.get_action_from_model(model_output, prev_action, lat_delay + DT_MDL, long_delay + DT_MDL, v_ego)
      prev_action = action
      fill_model_msg(drivingdata_send, modelv2_send, model_output, action,
                     publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                     frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, live_calib_seen, meta_constants)
      modelv2_send.modelV2.big = model.chestnut
      drivingdata_send.drivingModelData.big = model.chestnut

      desire_state = modelv2_send.modelV2.meta.desireState
      l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
      lane_change_prob = l_lane_change_prob + r_lane_change_prob
      DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob)
      modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
      modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction
      mdv2sp_send.modelDataV2SP.laneTurnDirection = DH.lane_turn_direction
      drivingdata_send.drivingModelData.meta.laneChangeState = DH.lane_change_state
      drivingdata_send.drivingModelData.meta.laneChangeDirection = DH.lane_change_direction

      fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, live_calib_seen)
      pm.send('modelV2', modelv2_send)
      pm.send('drivingModelData', drivingdata_send)
      pm.send('cameraOdometry', posenet_send)
      pm.send('modelDataV2SP', mdv2sp_send)
    if chestnut_state is not None and run_count % round(model.constants.MODEL_FREQ / SERVICE_LIST['chestnutState'].frequency) == 0:
      chestnut_state.send()
    last_vipc_frame_id = meta_main.frame_id


if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    cloudlog.warning(f"child {PROCESS_NAME} got SIGINT")
  except Exception:
    sentry.capture_exception()
    raise
