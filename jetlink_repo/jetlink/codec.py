"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

Lossless compression of the warped frame on the link (Flag.COMPRESSED).

The comma sends a big model 393 KB of warped frame 20 times a second, about
63 Mbit/s, which a phone's hotspot carries in ~18 ms with stalls. On a drive's
real frames a horizontal delta then zstd level 1 takes it to 150 KB (2.57x),
in about 5 ms on the comma's CPU while driving.

A server that can decode lists CODEC in HELLO_RESP's `frame_codecs`; the
client then compresses every INFER_REQ's image and sets Flag.COMPRESSED.
Nothing else in the message changes: the InferReq header, then the encoded
image, then the packed inputs as before.

Encoded image ('zstd-hdelta'), little-endian:
  u32 n                 chunks, each an equal run of whole rows
  u32 size[n]           each chunk's compressed size
  n zstd frames         each decompresses to warped_nbytes / n bytes
A row is the warped frame's last axis (256 for comma's models). Before
compression each row is replaced by its differences: out[0] = in[0],
out[i] = (in[i] - in[i-1]) mod 256; decoding is a running sum mod 256 along
the row. Chunks compress on their own threads (zstd releases the GIL), so a
frame costs about one chunk's time.

zstandard is optional: without it the client never compresses.
"""
from __future__ import annotations

import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CODEC = 'zstd-hdelta'
CHUNKS = 2
LEVEL = 1
# For frames that must leave quickly rather than small: a large model
# proving itself behind the small one (openpilot.joining's shadow), where
# every millisecond on the frame loop counts against a dropped camera frame.
# On road frames zstd at -5 took about 45 % of level 1's time for about 75 %
# of its ratio. A decoder reads any level the same way
FAST_LEVEL = -5
# what a server may ask for instead, in HELLO_RESP's `shadow_codec_level`
# (a phone's setting): zstd's fast levels up to its default
LEVELS = range(-7, 4)


def available() -> bool:
  try:
    import zstandard  # noqa: F401
  except ImportError:
    return False
  return True


class FrameEncoder:
  """Encodes one warped shape, reusing its buffers; one frame at a time."""

  def __init__(self, shape: tuple[int, ...], chunks: int = CHUNKS, level: int = LEVEL, fast_level: int = FAST_LEVEL):
    import zstandard
    self.shape = tuple(shape)
    rows = int(np.prod(self.shape)) // self.shape[-1]
    if rows % chunks:
      raise ValueError(f'{rows} rows do not split into {chunks} chunks')
    self.chunks = chunks
    self._delta = np.empty(self.shape, np.uint8)
    self._compressors = [zstandard.ZstdCompressor(level=level) for _ in range(chunks)]
    self.fast_level = fast_level
    self._fast = [zstandard.ZstdCompressor(level=fast_level) for _ in range(chunks)]
    self._pool = ThreadPoolExecutor(max_workers=chunks, thread_name_prefix='jetlink-codec') if chunks > 1 else None
    # for the log: frames, bytes in and out, seconds spent
    self.frames = 0
    self.raw_bytes = 0
    self.sent_bytes = 0
    self.encode_s = 0.0

  def encode(self, warped, fast: bool = False) -> list:
    """The encoded image as buffers to send in order; at FAST_LEVEL when `fast`."""
    t = time.perf_counter()
    x = np.frombuffer(warped, np.uint8).reshape(self.shape)
    d = self._delta
    d[..., 0] = x[..., 0]
    np.subtract(x[..., 1:], x[..., :-1], out=d[..., 1:])
    flat = d.reshape(self.chunks, -1)
    compressors = self._fast if fast else self._compressors
    if self._pool is None:
      frames = [compressors[0].compress(flat[0])]
    else:
      frames = list(self._pool.map(lambda i: compressors[i].compress(flat[i]), range(self.chunks)))
    head = struct.pack(f'<I{self.chunks}I', self.chunks, *(len(f) for f in frames))
    self.frames += 1
    self.raw_bytes += x.nbytes
    self.sent_bytes += len(head) + sum(len(f) for f in frames)
    self.encode_s += time.perf_counter() - t
    return [head, *frames]

  def close(self) -> None:
    if self._pool is not None:
      self._pool.shutdown(wait=False)


def decode(data, shape: tuple[int, ...]) -> np.ndarray:
  """The warped frame back from encode()'s bytes: what a server does."""
  import zstandard
  mv = memoryview(data)
  (n,) = struct.unpack_from('<I', mv, 0)
  sizes = struct.unpack_from(f'<{n}I', mv, 4)
  at = 4 + 4 * n
  total = int(np.prod(shape))
  each = total // n
  d = np.empty(total, np.uint8)
  dz = zstandard.ZstdDecompressor()
  for i, size in enumerate(sizes):
    chunk = dz.decompress(bytes(mv[at:at + size]), max_output_size=each)
    if len(chunk) != each:
      raise ValueError(f'chunk {i} is {len(chunk)} bytes, expected {each}')
    d[i * each:(i + 1) * each] = np.frombuffer(chunk, np.uint8)
    at += size
  if at != len(mv):
    raise ValueError(f'{len(mv) - at} bytes after the last chunk')
  return np.cumsum(d.reshape(shape), axis=-1, dtype=np.uint8)
