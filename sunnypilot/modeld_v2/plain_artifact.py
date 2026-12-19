"""Loader for sunnypilot plain tinygrad artifacts (SPTGPLN1) on this runtime.

Plain artifacts store compiled GPU binaries, raw weights, and kernel metadata
in JSON + mmap blob instead of pickled tinygrad UOps/Buffers, so newer
sunnypilot big models (Cinque Terre V3 through ETCW) run on this device's
tinygrad without breaking legacy QCOM/dmonitoring/V2 pickles.
"""
import bisect
import builtins
import dataclasses
import io
import itertools
import json
import math
import mmap
import os
import pickle
import struct
from typing import Any

MAGIC = b"SPTGPLN1"
ALIGNMENT = 256
METADATA_TYPES = ("slice", "tuple", "list", "dict", "set", "frozenset", "complex")


class ArtifactMismatch(RuntimeError):
  pass


class _MetadataUnpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if module == "builtins" and name in METADATA_TYPES:
      return getattr(builtins, name)
    raise pickle.UnpicklingError(f"{module}.{name} is not allowed in model metadata")


def is_plain_artifact(path: str) -> bool:
  if not os.path.isfile(path):
    return False
  try:
    with open(path, "rb") as f:
      return f.read(len(MAGIC)) == MAGIC
  except OSError:
    return False


def _flatten(value) -> list:
  if isinstance(value, (tuple, list)):
    return [t for item in value for t in _flatten(item)]
  return [] if value is None else [value]


def _open_parts(path: str) -> tuple[dict, dict, mmap.mmap]:
  with open(path, "rb") as file:
    mm = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
  data = memoryview(mm)
  if bytes(data[:len(MAGIC)]) != MAGIC:
    data.release()
    mm.close()
    raise ValueError(f"{path} is not a plain tinygrad model")
  start = len(MAGIC) + 8 + struct.unpack_from("<Q", data, len(MAGIC))[0]
  header = json.loads(bytes(data[len(MAGIC) + 8:start]))
  blob = data[start + (-start % ALIGNMENT):]
  parts = {
    tuple(e["key"]) if isinstance(e["key"], list) else e["key"]: (e["header"], blob[slice(*e["blob"])])
    for e in header["parts"]
  }
  extras = _MetadataUnpickler(io.BytesIO(bytes(blob[slice(*header["extras"])]))).load()
  return parts, extras, mm


def read_parts(path: str) -> tuple[dict, dict]:
  parts, extras, _ = _open_parts(path)
  return parts, extras


def _dtype(text: str):
  from tinygrad.dtype import dtypes
  aliases = {
    "u8": dtypes.uint8, "i8": dtypes.int8,
    "u16": dtypes.uint16, "i16": dtypes.int16,
    "u32": dtypes.uint32, "i32": dtypes.int32,
    "u64": dtypes.uint64, "i64": dtypes.int64,
    "f16": dtypes.float16, "bf16": dtypes.bfloat16,
    "f32": dtypes.float32, "f64": dtypes.float64,
  }
  if text.startswith("dtypes."):
    name = text.split(".", 1)[1]
    if hasattr(dtypes, name):
      return getattr(dtypes, name)
    if name in aliases:
      return aliases[name]
  return eval(text, {"__builtins__": {}}, {"dtypes": dtypes})


def _device(recorded: str, device_map: dict | None) -> str:
  from tinygrad import Device
  device_map = device_map or {}
  return Device.canonicalize(device_map.get(recorded, device_map.get(recorded.split(":", 1)[0], recorded)))


def _fields(what, /, **values):
  known = {f.name for f in dataclasses.fields(what)}
  values = {k: v for k, v in values.items() if k in known}
  return what(**values) if isinstance(what, type) else dataclasses.replace(what, **values)


def _upload_block(buffer, data: memoryview, chunk: int = 8 << 20) -> None:
  from tinygrad.device import Buffer
  from tinygrad.dtype import dtypes
  n = len(data)
  step = min(chunk, n)
  scratch = bytearray(step)
  scratch_mv = memoryview(scratch)
  for offset in range(0, n, step):
    sz = min(step, n - offset)
    scratch_mv[:sz] = data[offset:offset + sz]
    src = Buffer("PYTHON", sz, dtypes.uint8, opaque=scratch_mv[:sz])
    buffer.view(sz, dtypes.uint8, offset).ensure_allocated().copy_from(src)


def _allocate_buffers(header: dict, blob: memoryview, device_map: dict | None, shared: dict) -> list:
  import numpy as np
  from tinygrad import Device
  from tinygrad.device import Buffer
  from tinygrad.dtype import dtypes

  written = {
    call["args"][i]["buffer"]
    for call in header["calls"]
    for i in (call["outs"] if call["kind"] == "program" else (0,))
    if "buffer" in call["args"][i]
  }
  entries = [
    (_device(entry["device"], device_map), _dtype(entry["dtype"]),
     blob[slice(*entry["init"])] if "init" in entry else None, entry)
    for entry in header["buffers"]
  ]
  keys = [
    (device, entry["dtype"], np.frombuffer(data, np.uint8).ctypes.data, len(data))
    if data and index not in written else object()
    for index, (device, _, data, entry) in enumerate(entries)
  ]

  # Group contiguous read-only weights on non-host-mapped devices (e.g. USB AMD)
  # into one contiguous VRAM allocation + bulk upload to minimize USB overhead.
  for device in {key[0] for key in keys if isinstance(key, tuple) and key not in shared}:
    if shared.setdefault(("mapped", device), hasattr(Device[device].allocator, "_as_buffer")):
      continue
    spans = [
      (entry["init"], entry["nbytes"], dt, key)
      for (_, dt, _, entry), key in zip(entries, keys, strict=True)
      if isinstance(key, tuple) and key[0] == device and key not in shared
    ]
    files = getattr(blob, "starts", [0])
    for _, group in itertools.groupby(sorted(spans, key=lambda s: s[0][0]), key=lambda s: bisect.bisect_right(files, s[0][0])):
      group = list(group)
      start = min(s[0][0] for s in group)
      end = max(s[0][1] for s in group)
      block = Buffer(device, end - start, dtypes.uint8).ensure_allocated()
      _upload_block(block, blob[start:end])
      for span, nbytes, dt, key in group:
        shared[key] = block.view(nbytes // dt.itemsize, dt, span[0] - start).ensure_allocated()

  buffers = []
  for (device, dt, data, entry), key in zip(entries, keys, strict=True):
    if key not in shared:
      init = bytes(data) if data else None
      shared[key] = Buffer(device, entry["nbytes"] // dt.itemsize, dt, initial_value=init).ensure_allocated()
    buffers.append(shared[key])
  return buffers


def _program_uop(call: dict, lib: bytes):
  from tinygrad.helpers import Target
  from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp
  parameters = []
  for name, compact_slot, dt_s, shape in call["signature"]:
    parameter = UOp.param(call["globals"][compact_slot], _dtype(dt_s), math.prod(shape))
    image = (shape[0], shape[1]) if len(shape) == 3 and shape[2] == 4 else None
    parameters.append(parameter.replace(arg=_fields(parameter.arg, name=name, image=image)))
  info = _fields(
    ProgramInfo,
    name=call["name"],
    global_size=tuple(call["global_size"]),
    local_size=tuple(call["local_size"]),
    globals=tuple(call["globals"]),
    outs=tuple(call["outs"]),
    ins=tuple(call["ins"]),
    target=_fields(Target, **call["target"]),
  )
  return UOp(
    Ops.PROGRAM,
    src=(
      UOp(Ops.SINK, arg=KernelInfo(name=call["name"])),
      UOp(Ops.LINEAR, src=tuple(parameters)),
      UOp(Ops.SOURCE, arg=""),
      UOp(Ops.BINARY, arg=lib),
    ),
    arg=info,
  )


def _input_tensors(kwargs: dict) -> list:
  from tinygrad import Tensor
  tensors = [t for _, t in sorted(kwargs.items()) if t.__class__ is Tensor]
  for value in kwargs.values():
    it = value.values() if isinstance(value, dict) else value if isinstance(value, (tuple, list)) else ()
    tensors += [t for t in it if t.__class__ is Tensor and not any(t is y for y in tensors)]
  return tensors


class PlainJit:
  def __init__(self, header: dict, blob: memoryview, device_map: dict | None = None, verify: bool = False, shared: dict | None = None):
    import numpy as np
    import tinygrad.engine.jit as jit
    import tinygrad.engine.realize as realize
    from tinygrad import Tensor
    from tinygrad.device import Buffer
    from tinygrad.dtype import dtypes
    from tinygrad.uop.ops import Ops, UOp

    self.input_names = list(header["input_names"])
    inputs = {spec["slot"]: spec for spec in header["inputs"]}
    self.buffers = _allocate_buffers(header, blob, device_map, {} if shared is None else shared)
    bases = [UOp.from_buffer(buf) for buf in self.buffers]

    def argument(described: dict):
      if "input" in described:
        spec = inputs[described["input"]]
        return UOp.param(described["input"], _dtype(spec["dtype"]), spec["numel"], _device(spec["device"], device_map))
      base = bases[described["buffer"]]
      dt = _dtype(described["dtype"])
      offset, nbytes = described["offset"], described["nbytes"]
      if offset == 0 and nbytes == header["buffers"][described["buffer"]]["nbytes"] and dt == base.dtype:
        return base
      u8 = base if base.dtype.itemsize == 1 else base.bitcast(dtypes.uint8)
      return u8.shrink(((offset, offset + nbytes),)).bitcast(dt)

    calls = []
    for call in header["calls"]:
      arguments = [argument(described) for described in call["args"]]
      if call["kind"] == "program":
        calls.append(_program_uop(call, bytes(blob[slice(*call["lib"])])).call(*arguments))
      else:
        calls.append(arguments[1].param_like(1).copy_to_device(arguments[0].device).call(arguments[0], arguments[1]))

    stand_ins = {
      slot: UOp.from_buffer(
        Buffer(_device(spec["device"], device_map), spec["numel"], _dtype(spec["dtype"])).ensure_allocated()
      )
      for slot, spec in inputs.items()
    }
    input_uops = [stand_ins[slot] for slot in range(max(stand_ins, default=-1) + 1)]
    linear = realize.compile_linear(UOp(Ops.LINEAR, src=tuple(calls)), beam=0, input_uops=input_uops)
    if jit.JIT < 2:
      linear = jit.graph_split_rewrite(linear, max_batch_size=0)

    returned = [Tensor(argument(t)).reshape(tuple(t["shape"])) for t in header["returns"]["tensors"]]
    ret = {
      "NoneType": None,
      "Tensor": returned[0] if returned else None,
      "tuple": tuple(returned),
      "list": returned,
    }[header["returns"]["kind"]]
    self.captured = jit.CapturedJit(ret, linear, self.input_names, [])

    if not verify or not (check := header.get("check")):
      return

    def array(stored):
      return np.frombuffer(blob[slice(*stored["data"])], dtype=np.dtype(stored["dtype"])).reshape(stored["shape"]).copy()

    kwargs: dict[str, Any] = {}
    for cpath, stored, device in check["inputs"]:
      tensor = Tensor(array(stored), device=_device(device, device_map)).realize()
      kwargs[cpath[0]] = tensor if len(cpath) == 1 else {**kwargs.get(cpath[0], {}), cpath[1]: tensor}
    result = self(**kwargs)
    outputs = kwargs[check["output_container"]].values() if check["output_container"] else _flatten(result)
    for index, (got, stored) in enumerate(zip([t.numpy() for t in outputs], check["outputs"], strict=True)):
      expected = array(stored)
      if got.shape != expected.shape or not np.allclose(got, expected, rtol=1e-3, atol=1e-3, equal_nan=True):
        raise ArtifactMismatch(f"output {index} differs from compile-time reference frame")

  def __call__(self, *args, **kwargs):
    import tinygrad.engine.jit as jit
    from tinygrad.uop.ops import Ops
    if not args and self.__dict__.get("_names") == sorted(kwargs):
      tensors = _input_tensors(kwargs)
      if all(t.uop.is_realized for t in tensors):
        buf_uops = [u.base for t in tensors for u in ([t.uop.src[0]] if t.uop.op is Ops.UNSHARD else [t.uop])]
        return self.captured(buf_uops, {})
    input_uops, var_vals, names, _ = jit._prepare_jit_inputs(args, kwargs)
    if names != self.input_names:
      raise ValueError(f"expected inputs {self.input_names}, got {names}")
    if not args and not var_vals:
      self._names = sorted(kwargs)
    return self.captured(input_uops, var_vals)


def load_plain_model(path: str, device_map: dict | None = None, verify: bool = False) -> dict:
  parts, extras, mm = _open_parts(path)
  try:
    shared: dict = {}
    jits = {key: PlainJit(header, blob, device_map=device_map, verify=verify, shared=shared) for key, (header, blob) in parts.items()}
    return extras | jits
  finally:
    for _, blob in parts.values():
      blob.release()
    parts.clear()
    try:
      mm.close()
    except BufferError:
      pass
