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
    self._beacons: dict[str, Beacon] = {}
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
        old = self._beacons.get(beacon.id)
        if old is None or old.host != beacon.host or old.port != beacon.port:
          log.warning("jetlink: phone %s (%s) beacons from %s:%d", beacon.id, beacon.name, beacon.host, beacon.port)
        self._beacons[beacon.id] = beacon
        self._cond.notify_all()
    return beacon

  def newest(self, ident: str | None = None) -> Beacon | None:
    """The newest beacon still fresh, from phone `ident` or any."""
    now = self.clock()
    with self._cond:
      fresh = [b for b in self._beacons.values()
               if now - b.seen <= BEACON_TTL and (ident is None or b.id == ident)]
    return max(fresh, key=lambda b: b.seen, default=None)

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
