import struct

import pytest

from jetlink.comma import wifi_ps


def test_an_attribute_is_padded_to_four_bytes():
  a = wifi_ps.attr(2, b'nl80211\0')
  assert len(a) == 12 and struct.unpack_from('HH', a) == (12, 2)
  assert len(wifi_ps.attr(3, b'\1')) == 8


def test_attributes_read_back():
  buf = wifi_ps.attr(3, struct.pack('I', 7)) + wifi_ps.attr(93, struct.pack('I', 1))
  got = wifi_ps.attrs(buf)
  assert struct.unpack('I', got[3])[0] == 7 and struct.unpack('I', got[93])[0] == 1


def _reply(kind: int, payload: bytes) -> bytes:
  return struct.pack('IHHII', 16 + len(payload), kind, 0, 1, 0) + payload


def test_replies_stop_at_the_ack():
  data = _reply(0x1c, struct.pack('BBH', 62, 1, 0) + wifi_ps.attr(93, struct.pack('I', 0))) + _reply(2, struct.pack('i', 0) + b'\0' * 16)
  got, done = wifi_ps.replies(data)
  assert done and struct.unpack('I', got[0][93])[0] == 0


def test_an_error_reply_raises():
  with pytest.raises(OSError):
    wifi_ps.replies(_reply(2, struct.pack('i', -95) + b'\0' * 16))


def test_main_refuses_a_bad_state():
  assert wifi_ps.main(['wifi_ps.py', 'wlan0', 'maybe']) == 2
