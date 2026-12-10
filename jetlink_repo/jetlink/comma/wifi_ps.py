"""Wi-Fi power save of an interface over nl80211, without iw(8), which the
comma does not have: `wifi_ps.py DEV [on|off]` sets it when asked, then prints
what the kernel says. Standard library only; root to set (jetlink-root.sh wifi
tune runs it with `-I`).

Set it every time rather than trust a read: on the comma the read said off
while pings to it were as slow as with it on (63-72 ms against 15-18 ms over
the home Wi-Fi), until power save was set off explicitly; NetworkManager's own
`powersave = disable` in the profile had not taken.
"""
from __future__ import annotations

import os
import socket
import struct
import sys

NETLINK_GENERIC = 16
GENL_ID_CTRL = 0x10
CTRL_CMD_GETFAMILY = 3
CTRL_ATTR_FAMILY_ID = 1
CTRL_ATTR_FAMILY_NAME = 2
NL80211_CMD_SET_POWER_SAVE = 61
NL80211_CMD_GET_POWER_SAVE = 62
NL80211_ATTR_IFINDEX = 3
NL80211_ATTR_PS_STATE = 93
NLM_F_REQUEST = 1
NLM_F_ACK = 4
NLMSG_ERROR = 2
NLMSG_DONE = 3


def attr(kind: int, data: bytes) -> bytes:
  """One netlink attribute, padded to 4 bytes."""
  length = 4 + len(data)
  return struct.pack('HH', length, kind) + data + b'\0' * (-length % 4)


def attrs(buf: bytes) -> dict[int, bytes]:
  """A message's attributes by type (nesting flags dropped)."""
  out, i = {}, 0
  while i + 4 <= len(buf):
    length, kind = struct.unpack_from('HH', buf, i)
    if length < 4:
      break
    out[kind & 0x3fff] = buf[i + 4:i + length]
    i += (length + 3) & ~3
  return out


def message(family: int, cmd: int, payload: bytes, seq: int) -> bytes:
  body = struct.pack('BBH', cmd, 1, 0) + payload
  return struct.pack('IHHII', 16 + len(body), family, NLM_F_REQUEST | NLM_F_ACK, seq, 0) + body


def replies(data: bytes) -> tuple[list[dict[int, bytes]], bool]:
  """The generic-netlink payloads in `data`, and whether the ACK (or an
  error, raised) ended them."""
  out, i = [], 0
  while i + 16 <= len(data):
    length, kind = struct.unpack_from('IH', data, i)
    if kind == NLMSG_ERROR:
      err = struct.unpack_from('i', data, i + 16)[0]
      if err:
        raise OSError(-err, os.strerror(-err))
      return out, True
    if kind == NLMSG_DONE:
      return out, True
    out.append(attrs(data[i + 20:i + length]))
    i += (length + 3) & ~3
  return out, False


class Nl80211:
  def __init__(self):
    self.sock = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_GENERIC)
    self.sock.settimeout(2.0)
    self.sock.bind((0, 0))
    self.seq = 0
    family = self.ask(GENL_ID_CTRL, CTRL_CMD_GETFAMILY, attr(CTRL_ATTR_FAMILY_NAME, b'nl80211\0'))
    self.family = struct.unpack('H', family[0][CTRL_ATTR_FAMILY_ID][:2])[0]

  def ask(self, family: int, cmd: int, payload: bytes) -> list[dict[int, bytes]]:
    self.seq += 1
    self.sock.send(message(family, cmd, payload, self.seq))
    got: list[dict[int, bytes]] = []
    while True:
      more, done = replies(self.sock.recv(65536))
      got += more
      if done:
        return got

  def power_save(self, dev: str, on: bool | None = None) -> bool:
    """Power save on DEV, after setting it to `on` when that is given."""
    index = attr(NL80211_ATTR_IFINDEX, struct.pack('I', socket.if_nametoindex(dev)))
    if on is not None:
      self.ask(self.family, NL80211_CMD_SET_POWER_SAVE, index + attr(NL80211_ATTR_PS_STATE, struct.pack('I', int(on))))
    state = self.ask(self.family, NL80211_CMD_GET_POWER_SAVE, index)
    return bool(struct.unpack('I', state[0][NL80211_ATTR_PS_STATE][:4])[0])


def main(argv: list[str]) -> int:
  if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] not in ('on', 'off')):
    print(f"usage: {argv[0]} DEV [on|off]", file=sys.stderr)
    return 2
  try:
    on = Nl80211().power_save(argv[1], None if len(argv) == 2 else argv[2] == 'on')
  except (OSError, KeyError, IndexError, struct.error) as e:
    print(f"jetlink: wifi power save on {argv[1]}: {e}", file=sys.stderr)
    return 1
  print(f"power save: {'on' if on else 'off'}")
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
