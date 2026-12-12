"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

The warped-frame codec round-trips exactly and its layout is as documented.
"""
import struct
import unittest

import numpy as np
import pytest

from jetlink import codec

pytest.importorskip('zstandard')


class CodecTest(unittest.TestCase):
  shape = (2, 6, 128, 256)

  def test_round_trip_is_exact_for_any_bytes(self):
    rng = np.random.default_rng(0)
    e = codec.FrameEncoder(self.shape)
    for x in (rng.integers(0, 256, self.shape, dtype=np.uint8), np.zeros(self.shape, np.uint8),
              np.full(self.shape, 255, np.uint8)):
      data = b''.join(bytes(b) for b in e.encode(x))
      np.testing.assert_array_equal(codec.decode(data, self.shape), x)
    e.close()

  def test_fast_frames_round_trip_and_are_cheaper_but_larger(self):
    rng = np.random.default_rng(2)
    base = np.linspace(0, 200, self.shape[-1], dtype=np.float32)
    x = (base + rng.normal(0, 2, self.shape)).clip(0, 255).astype(np.uint8)
    e = codec.FrameEncoder(self.shape)
    normal = b''.join(bytes(b) for b in e.encode(x))
    fast = b''.join(bytes(b) for b in e.encode(x, fast=True))
    np.testing.assert_array_equal(codec.decode(fast, self.shape), x)
    self.assertNotEqual(fast, normal, 'a different level')
    e.close()

  def test_layout_count_sizes_then_frames(self):
    e = codec.FrameEncoder(self.shape, chunks=4)
    parts = e.encode(np.zeros(self.shape, np.uint8))
    n, *sizes = struct.unpack('<5I', parts[0])
    self.assertEqual(n, 4)
    self.assertEqual(sizes, [len(p) for p in parts[1:]])
    e.close()

  def test_rows_must_split_evenly(self):
    with self.assertRaises(ValueError):
      codec.FrameEncoder((1, 1, 3, 8), chunks=2)

  def test_trailing_bytes_are_an_error(self):
    e = codec.FrameEncoder(self.shape)
    data = b''.join(bytes(b) for b in e.encode(np.zeros(self.shape, np.uint8)))
    with self.assertRaises(ValueError):
      codec.decode(data + b'x', self.shape)
    e.close()


if __name__ == '__main__':
  unittest.main()
