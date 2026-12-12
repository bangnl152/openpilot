"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

Finding the phone on a Wi-Fi network without its address (dial file `auto`).

On a network the comma and the phone are both on (a car's router), the phone
is not the comma's gateway and its address may change from one drive to the
next. With Connect over Wi-Fi on, the Android app sends a beacon every second
to the broadcast address of each network it is on, UDP port BEACON_PORT:

  {"jetlink": "beacon", "v": 1, "id": "<the app's id>", "port": 5599, "name": "<phone>"}

The comma listens for them while its dial file says `auto` (any phone) or
`auto:<id>` (that phone only: the line the app shows to copy, so a second
phone on the network is never dialed), and dials the newest beacon's sender
on the port it names. A beacon proves nothing: anything on the network can
send one, as it could answer on a fixed address. `auto:<id>` keeps out other
phones running Jetlink, not someone set on taking the link.

The listener is a daemon thread with one UDP socket, started on the first
`find`; a beacon is good for BEACON_TTL.
"""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

BEACON_PORT = 5598
# a beacon older than this names a phone that may have left
BEACON_TTL = 5.0
# how long a dial may wait for a first beacon (they come every second): only
# while the listener is younger than this. After, what it has heard is all
# there is, and a phone that sends none (an iPhone, on its hotspot) is dialed
# at once rather than FIND_WAIT late on every redial
FIND_WAIT = 1.5
MAX_BEACON = 1024
# the kernel's IPv4 routing table: which networks the comma is on now
ROUTE_FILE = Path('/proc/net/route')


def _routes(path: Path | None = None) -> list[tuple[int, int, int]]:
  """(destination, mask, gateway) of each IPv4 route, as ints in address order."""
  try:
    rows = (ROUTE_FILE if path is None else path).read_text().splitlines()[1:]
  except OSError:
    return []
  out = []
  for row in rows:
    f = row.split()
    try:
      # the kernel writes each address as its 32 bits in host (little-endian) order
      dest, gw, mask = (int.from_bytes(bytes.fromhex(x), 'little') for x in (f[1], f[2], f[7]))
    except (IndexError, ValueError):
      continue
    out.append((dest, mask, gw))
  return out


def _addr(host: str) -> int | None:
  try:
    return int.from_bytes(socket.inet_aton(host), 'big')
  except OSError:
    return None


def on_link(host: str, routes: list[tuple[int, int, int]] | None = None) -> bool:
  """Is `host` on a network the comma is on now, with no gateway between?
  A beacon heard on a network the comma has since left (a car's router,
  before it joined the phone's hotspot) names an address it cannot reach.
  Without a routing table to read, every host is."""
  routes = _routes() if routes is None else routes
  if not routes:
    return True
  a = _addr(host)
  if a is None:
    return False
  return any(mask and gw == 0 and a & mask == dest & mask for dest, mask, gw in routes)


def gateways(routes: list[tuple[int, int, int]] | None = None) -> set[str]:
  """The default gateways now: on the phone's hotspot, the phone."""
  routes = _routes() if routes is None else routes
  return {socket.inet_ntoa(gw.to_bytes(4, 'big')) for dest, mask, gw in routes if dest == 0 and mask == 0 and gw}


class Beacon(NamedTuple):
  id: str
  host: str
  port: int
  name: str
  seen: float


def parse(data: bytes, host: str, now: float) -> Beacon | None:
  """A beacon from `host`, or None for anything else on the port."""
  if len(data) > MAX_BEACON:
    return None
  try:
    msg = json.loads(data.decode('utf-8'))
  except (UnicodeDecodeError, ValueError):
    return None
  if not isinstance(msg, dict) or msg.get('jetlink') != 'beacon' or msg.get('v') != 1:
    return None
  ident, port, name = msg.get('id'), msg.get('port'), msg.get('name', '')
  if not isinstance(ident, str) or not ident or len(ident) > 64:
    return None
  if not isinstance(port, int) or isinstance(port, bool) or not 0 < port < 65536:
    return None
  return Beacon(ident, host, port, name if isinstance(name, str) else '', now)


class Listener:
  """The newest beacon from each phone, kept by a daemon thread."""

  def __init__(self, port: int = BEACON_PORT, clock=time.monotonic):
    self.port = port
    self.clock = clock
    # by (phone, address): a phone on two networks the comma hears beacons from both
    self._beacons: dict[tuple[str, str], Beacon] = {}
    self._cond = threading.Condition()
    self._thread: threading.Thread | None = None
    self._error: str | None = None
    self._started: float | None = None

  def start(self) -> None:
    with self._cond:
      if self._thread is not None and self._thread.is_alive():
        return
      self._thread = threading.Thread(target=self._run, name='jetlink-beacons', daemon=True)
      self._thread.start()
      self._started = time.monotonic()

  def _run(self) -> None:
    try:
      sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      sock.bind(('', self.port))
    except OSError as e:
      self._error = str(e)
      log.warning("jetlink: cannot listen for the phone's beacons on UDP %d: %s", self.port, e)
      return
    with sock:
      while True:
        try:
          data, (host, _) = sock.recvfrom(MAX_BEACON + 1)
        except OSError:
          time.sleep(1.0)
          continue
        self.note(data, host)

  def note(self, data: bytes, host: str) -> Beacon | None:
    beacon = parse(data, host, self.clock())
    if beacon is not None:
      with self._cond:
        old = self._beacons.get((beacon.id, beacon.host))
        if old is None or old.port != beacon.port:
          log.warning("jetlink: phone %s (%s) beacons from %s:%d", beacon.id, beacon.name, beacon.host, beacon.port)
        self._beacons[(beacon.id, beacon.host)] = beacon
        self._cond.notify_all()
    return beacon

  def newest(self, ident: str | None = None, routes: list[tuple[int, int, int]] | None = None) -> Beacon | None:
    """The beacon to dial, from phone `ident` or any: fresh, and from a host
    on a network the comma is on now (on_link); of those, the phone that is
    the comma's gateway first (its own hotspot, one Wi-Fi hop), then the
    newest."""
    now = self.clock()
    routes = _routes() if routes is None else routes
    with self._cond:
      fresh = [b for b in self._beacons.values()
               if now - b.seen <= BEACON_TTL and (ident is None or b.id == ident)]
    fresh = [b for b in fresh if on_link(b.host, routes)]
    gws = gateways(routes)
    return max(fresh, key=lambda b: (b.host in gws, b.seen), default=None)

  def find(self, ident: str | None = None, wait: float = FIND_WAIT) -> Beacon | None:
    """The newest fresh beacon, waiting for one up to `wait` after the
    listener started; a listener that has listened that long waits no more."""
    self.start()
    started = self._started if self._started is not None else time.monotonic()
    deadline = min(time.monotonic() + wait, started + wait)
    while True:
      found = self.newest(ident)
      left = deadline - time.monotonic()
      if found is not None or left <= 0:
        return found
      with self._cond:
        self._cond.wait(min(left, 0.25))


_listener: Listener | None = None
_lock = threading.Lock()


def listener() -> Listener:
  global _listener
  with _lock:
    if _listener is None:
      _listener = Listener()
    return _listener


def find(ident: str | None = None, wait: float = FIND_WAIT) -> tuple[str, int] | None:
  """Where the phone is by its beacons, or None."""
  beacon = listener().find(ident, wait)
  return None if beacon is None else (beacon.host, beacon.port)
