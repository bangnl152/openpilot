"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

The settings jetlink reads straight off openpilot's params files: the Jetlink
setting and whether the car is parked, which every process reads, and whether
the owner charges an iPhone.

The owner cannot construct openpilot's Params: it imports swaglog, which costs
28 MB and brings numpy, capnp and zmq with it. So the fork's adapter says where
the store is and what the keys are called (OwnerConfig), and this reads the
files. params.cc writes a value to a temporary file, fsyncs it and renames it
over the key, so a plain read gets the old value or the new one and never a
torn one. The byte format is params.cc's put: b"1" or b"0" for a BOOL,
decimal ASCII for an INT. The fork's tests write with the real Params and read
back through here, so a change on either side fails there.

Every other process reads these two the same way, so they agree with the owner;
JSON values go through the adapter's get and put, which are the real Params.

The standard library only: the owner imports this module.
"""
from __future__ import annotations

import os
from pathlib import Path

from jetlink.openpilot.interface import MODES, PORT_MODES, WIFI_DIAL, Keys

# With no dial file the wifi setting finds the phone itself, so choosing Wi-Fi
# in the panels is all it takes: the newest beacon a phone's app sends on any
# network the comma is on (discovery), else the gateway on wlan0, which is the
# phone on its own hotspot (an iPhone's is WIFI_DIAL), else WIFI_DIAL.
# Where the wifi setting dials instead: one
# line, "host[:port]" (a LAN with static addresses, 192.168.61.2), a network
# interface whose default gateway is the phone (wlan0, on any phone's hotspot),
# the phone's name on a network both are on (a car's router whose DNS knows
# the phone, jetlink-phone.lan), or `auto` / `auto:<id>`: the phone found by
# the beacons its app sends (discovery), on any network, set once.
# A server named here also makes a usb or ios setting wifi: a fork's comma side
# read this file before the wifi setting existed, with the link set to iOS, and
# that comma must not start holding the port (and drop a red panda on a hub)
# after an update. Absent or empty is the setting as it reads.
DIAL_FILE = Path('/data/jetlink_tcp_server')
DIAL_PORT = WIFI_DIAL[1]
# the kernel's IPv4 routing table, where an interface's default gateway is
ROUTE_FILE = Path('/proc/net/route')
# the network interfaces there are, by name: a name that is none is a host name
NET_DIR = Path('/sys/class/net')
# the dial file's word for: find the phone by its beacons (discovery)
AUTO = 'auto'
# where `auto` falls back to the gateway without a beacon: a phone's own hotspot
AUTO_IFACE = 'wlan0'
# how long a host name may take to resolve before the join tries again
RESOLVE_TIMEOUT = 2.0


class FileParams:
  """openpilot's params store, read as files. Nothing here writes."""

  def __init__(self, directory: Path):
    self.directory = Path(directory)

  def path(self, key: str) -> Path:
    return self.directory / key

  def raw(self, key: str) -> bytes | None:
    """A param's bytes, or None if it is unset or unreadable."""
    try:
      return self.path(key).read_bytes()
    except OSError:
      return None

  def get_bool(self, key: str) -> bool | None:
    """A param openpilot stores with put_bool. None when it is unset."""
    value = self.raw(key)
    if value is None:
      return None
    return value.strip() in (b'1', b'true', b'True')

  def get_int(self, key: str) -> int | None:
    """An INT param. None when it is unset or not a number."""
    value = self.raw(key)
    try:
      return int(value)
    except (TypeError, ValueError):
      return None


class Settings:
  """What jetlink reads of openpilot's params without the Params library."""

  def __init__(self, params: FileParams, keys: Keys):
    self.params = params
    self.keys = keys
    # the pick and the built model's record: a change to either is a reason
    # for the owner to look again. A stat, not a read: the owner does not parse
    # the catalog or the spec, it only notices they moved. Paths once, since
    # the owner stats them twice a second
    watched = (keys.big_model, keys.spec)
    self._watched = {k: str(params.path(k)) for k in watched if k}

  def mode(self) -> str:
    """The Jetlink setting, one of MODES. Unset or unreadable is 'off'; manager
    writes the default before anything runs."""
    index = self.params.get_int(self.keys.link)
    mode = MODES[index] if index is not None and 0 <= index < len(MODES) else 'off'
    if mode in PORT_MODES and dial_configured() is not None:
      return 'wifi'
    return mode

  def holds_port(self, mode: str | None = None) -> bool:
    """Does the setting take the comma's USB port (USB or iOS)? Off and Wi-Fi
    leave it alone. `mode` is the setting when the caller has read it already."""
    return (self.mode() if mode is None else mode) in PORT_MODES

  def offroad(self) -> bool:
    """Is the car parked? The owner runs onroad too, to keep hold of the gadget,
    and everything else jetlink does belongs to a parked car. A missing param
    is manager not having written one yet, which reads as parked."""
    value = self.params.get_bool(self.keys.offroad)
    return True if value is None else value

  def charge_phone(self) -> bool:
    """Is an iPhone on a direct cable asked to charge from the comma? Off when
    the param is unset or the fork declares none."""
    key = self.keys.charge_phone
    return bool(key) and self.params.get_bool(key) is True

  def marks(self) -> dict[str, int]:
    """When each watched param last changed, by key; 0 for one that is unset."""
    out = {}
    for key, path in self._watched.items():
      try:
        out[key] = os.stat(path).st_mtime_ns
      except OSError:
        out[key] = 0
    return out


# vf: over the LAN cable, frames as UDP datagrams (a lost piece is one held
# frame, not a TCP retransmit stall) and the early warp (ahead.AheadWarp) on
# top of them, as over a phone's cable. Needs the Jetson's server to offer
# datagrams (JETLINK_DATAGRAMS_ANY_PEER=1). On unless this file says 0.
LAN_AHEAD_FILES = (Path('/data/qmpilot/JetlinkLanAhead'), Path('/persist/qmpilot/JetlinkLanAhead'))


def lan_ahead(files=None) -> bool:
  """The LAN datagrams / early warp switch: on unless the first readable file says 0."""
  for f in LAN_AHEAD_FILES if files is None else files:
    try:
      text = Path(f).read_text(encoding='utf-8').strip().lower()
    except (OSError, UnicodeDecodeError):
      continue
    if text in ('0', 'false'):
      return False
    if text in ('1', 'true'):
      return True
  return True


def dial_configured() -> str | None:
  """What DIAL_FILE says, or None when it names nothing."""
  try:
    return DIAL_FILE.read_text().strip() or None
  except (OSError, UnicodeDecodeError):
    return None


def _gateway(iface: str) -> str | None:
  """The default gateway on `iface`, from the kernel's routing table, or None."""
  import socket
  import struct
  try:
    rows = ROUTE_FILE.read_text().splitlines()[1:]
  except OSError:
    return None
  for row in rows:
    fields = row.split()
    if len(fields) > 2 and fields[0] == iface and fields[1] == '00000000':
      return socket.inet_ntoa(struct.pack('<L', int(fields[2], 16)))
  return None


def _resolve(name: str, timeout: float = RESOLVE_TIMEOUT) -> str | None:
  """`name`'s IPv4 address, or None when it does not resolve within `timeout`."""
  import socket
  from concurrent.futures import ThreadPoolExecutor
  from concurrent.futures import TimeoutError as Late
  pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='jetlink-resolve')
  try:
    found = pool.submit(socket.getaddrinfo, name, None, socket.AF_INET, socket.SOCK_STREAM).result(timeout)
  except (OSError, UnicodeError, Late):
    return None
  finally:
    pool.shutdown(wait=False)
  return found[0][4][0] if found else None


def _discovered(ident: str | None, fallback: tuple[str, int] | None = None) -> tuple[str, int]:
  """The phone by its beacons (dial file `auto`, or none at all), else the
  gateway on AUTO_IFACE, which is the phone on its own hotspot (an iPhone
  sends no beacons), else `fallback`. Raises ConnectionError when there is
  none of them."""
  from jetlink.openpilot import discovery
  found = discovery.find(ident)
  if found is not None:
    return found
  gateway = _gateway(AUTO_IFACE)
  if gateway is None:
    if fallback is not None:
      return fallback
    raise ConnectionError(f"no beacon from {'phone ' + ident if ident else 'a phone'} and no gateway on {AUTO_IFACE}")
  return gateway, DIAL_PORT


def wifi_dial(default: tuple[str, int] = WIFI_DIAL) -> tuple[str, int]:
  """Where the wifi setting dials now: DIAL_FILE's server, else `default`.
  Raises ConnectionError while an interface the file names is down or has no
  gateway, or a host name it names does not resolve, so the join tries again
  rather than dials somewhere else."""
  import ipaddress
  value = dial_configured()
  if value is None:
    # WIFI_DIAL stands for no server named: find the phone. A caller that
    # names its own server (a bench, a test) is dialed as it says
    return _discovered(None, fallback=WIFI_DIAL) if default == WIFI_DIAL else default
  if value == AUTO or value.startswith(AUTO + ':'):
    return _discovered(value[len(AUTO) + 1:] or None)
  host, sep, port = value.rpartition(':')
  if not sep:
    host, port = value, ''
  try:
    ipaddress.ip_address(host)
  except ValueError:
    if (NET_DIR / host).exists():
      gateway = _gateway(host)
      if gateway is None:
        raise ConnectionError(f"{host} (from {DIAL_FILE}) is down or has no gateway") from None
      host = gateway
    else:
      # not an interface here: the phone's name, on a network whose DNS knows it
      address = _resolve(host)
      if address is None:
        raise ConnectionError(f"{host} (from {DIAL_FILE}) is no interface and does not resolve") from None
      host = address
  return host, int(port) if port.isdigit() else DIAL_PORT
