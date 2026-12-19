#!/usr/bin/env python3
"""
The warp jetlink's large model runs on the comma, built as openpilot's
driving_warp pickle: {'run': TinyJit, 'input_specs': {name: (shape, dtype, device)}}.

jetlink (API 4) loads openpilot's own driving warp (jetlink.openpilot.warp.Warps.load):
both camera frames in as one (2, frame size) uint8 `input_frame`, their
transforms as one (2, 3, 3) float32 `M_inv`, and out the (2, 6, h/2, w/2)
uint8 frame the link sends. qmpilot's modeld warps inside its own JIT and
has no such pickle, so this builds one from qmpilot's frame_prepare, the
same warp its small model runs.
"""
import argparse
import os
import pickle

# compile_modeld first: it patches tinygrad's firmware fetch as it loads
from openpilot.selfdrive.modeld.compile_modeld import NV12Frame, _parse_size, make_frame_prepare
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

from tinygrad.device import Device
from tinygrad.engine.jit import TinyJit
from tinygrad.tensor import Tensor

WARMUP_RUNS = 3


def frame_bytes(cam_w: int, cam_h: int) -> int:
  """What the warp reads of a camera buffer: the Y and UV planes, short of
  the buffer's end (upstream SConscript's stride * (y_height + uv_height))."""
  stride, y_height, uv_height, _ = get_nv12_info(cam_w, cam_h)
  return stride * (y_height + uv_height)


def make_warp(cam_w: int, cam_h: int, model_w: int, model_h: int):
  nv12 = NV12Frame(cam_w, cam_h, *get_nv12_info(cam_w, cam_h))
  frame_prepare = make_frame_prepare(nv12, model_w, model_h)

  def warp(M_inv, input_frame):
    return Tensor.stack(frame_prepare(input_frame[0], M_inv[0]), frame_prepare(input_frame[1], M_inv[1]))

  return warp


def compile_warp(cam_w: int, cam_h: int, model_w: int, model_h: int, output: str) -> None:
  size = frame_bytes(cam_w, cam_h)
  device = Device.DEFAULT
  jit = TinyJit(make_warp(cam_w, cam_h, model_w, model_h), prune=True)
  frames = Tensor.randint((2, size), low=0, high=256, dtype='uint8', device=device).realize()
  M_inv = Tensor.randn(2, 3, 3, device=device).realize()
  for _ in range(WARMUP_RUNS):
    out = jit(M_inv=M_inv, input_frame=frames).realize()
  Device[device].synchronize()
  assert tuple(out.shape) == (2, 6, model_h // 2, model_w // 2), out.shape
  specs = {'input_frame': ((2, size), '|u1', device), 'M_inv': ((2, 3, 3), '<f4', device)}
  tmp = output + '.tmp'
  with open(tmp, 'wb') as f:
    pickle.dump({'metadata': {'camera': (cam_w, cam_h), 'model': (model_w, model_h)}, 'run': jit, 'input_specs': specs}, f)
  os.replace(tmp, output)
  print(f"  jetlink warp {cam_w}x{cam_h} -> {model_w}x{model_h}: {output}")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument('--camera', type=_parse_size, required=True, help='camera WxH')
  p.add_argument('--model', type=_parse_size, required=True, help='model input WxH')
  p.add_argument('--output', required=True)
  args = p.parse_args()
  compile_warp(*args.camera, *args.model, args.output)
