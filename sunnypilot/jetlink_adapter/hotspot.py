"""
jetlink_hotspotd: switch the comma's Wi-Fi to the phone's hotspot the moment
the phone asks.

Jetlink over Wi-Fi needs the comma on the phone's own hotspot: on a car's
router each frame crosses the air twice and the link has too little headroom
for the big model. A comma that is already on another network (the car's
Wi-Fi) does not leave it for the hotspot on its own: NetworkManager keeps a
working connection and scans rarely while it has one, so the switch can take
minutes.

The Android app's Call Comma to Hotspot (Settings > Wi-Fi, or its Quick
Settings tile) broadcasts on each Wi-Fi network the phone is on, UDP
REQUEST_PORT:

  {"jetlink": "hotspot", "v": 1, "id": "<phone id>", "ssid": "<hotspot>", "up": true}

This process listens for it and does nothing else; with no call it never runs
nmcli.

- "up": true, the hotspot is on already: switch at once. For NOW_SECONDS,
  join the network as soon as it is listed, scanning for that one SSID every
  SCAN_EVERY seconds until it is; give up after NOW_TRIES failed joins.
- no "up" (an older app; the hotspot may still be off): wait for it for
  ARM_SECONDS, scanning every SCAN_EVERY seconds for FAST_SCAN_SECONDS, then
  every SCAN_EVERY_SLOW, so the current Wi-Fi stutters less; give up after
  SCAN_UP_TRIES failed joins.

Each scan takes the radio off its channel for a second or more, which is why
nothing scans without a call, and a call scans for a bounded time.

The hotspot's name comes from the call ("ssid"). A call without one uses the
name in SSID_FILE, if the comma has one. The comma joins only a network it has
saved, with its password, from joining it once by hand: anything else on the
car's Wi-Fi that sends a call can only move the comma to that same hotspot.

manager runs this on- and offroad (the call comes before the drive starts)
while the Jetlink setting is Wi-Fi (should_run). Only the standard library
here, besides the log; tests/test_hotspot.py.

Before this was part of the fork, the same script ran from /data/continue.sh
out of a clone of the owner's tools. stop_old_copies() ends such a copy, which
would answer every call a second time.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

PROCESS = 'jetlink_hotspotd'
REQUEST_PORT = 5597
MAX_PACKET = 1024
ARM_SECONDS = 120.0
SCAN_EVERY = 3.0
FAST_SCAN_SECONDS = 30.0
SCAN_EVERY_SLOW = 10.0
SCAN_UP_TRIES = 2
NOW_SECONDS = 20.0
NOW_TRIES = 3
SSID_FILE = '/data/jetlink_hotspot_ssid'
NMCLI_TIMEOUT = 25.0
# the Jetlink setting's index for Wi-Fi (jetlink_adapter.MODES)
WIFI_MODE = '3'
# a copy started from /data/continue.sh before this was in the fork
OLD_COPY = 'jetlink-wifi/hotspot-switch/jetlink_hotspot.py'


def _print(msg: str) -> None:
  print(time.strftime('%Y-%m-%d %H:%M:%S'), msg, flush=True)


log: Callable[[str], None] = _print


class Request(NamedTuple):
  phone: str
  ssid: str
  host: str
  up: bool = False  # the phone says its hotspot is on: switch at once


def parse(data: bytes, host: str) -> Request | None:
  """A call from `host`, or None for anything else on the port."""
  if len(data) > MAX_PACKET:
    return None
  try:
    msg = json.loads(data.decode('utf-8'))
  except (UnicodeDecodeError, ValueError):
    return None
  if not isinstance(msg, dict) or msg.get('jetlink') != 'hotspot' or msg.get('v') != 1:
    return None
  phone, ssid = msg.get('id', ''), msg.get('ssid', '')
  if not isinstance(phone, str) or len(phone) > 64:
    return None
  if not isinstance(ssid, str) or len(ssid.encode('utf-8')) > 32:
    return None
  return Request(phone, ssid, host, msg.get('up') is True)


# -- nmcli --------------------------------------------------------------------

Runner = Callable[[list[str]], tuple[int, str]]

_DENIED = ('not authorized', 'insufficient privileges', 'permission denied')


def run_nmcli(args: list[str]) -> tuple[int, str]:
  """nmcli as this user (NetworkManager lets openpilot's user manage Wi-Fi, as
  its network panel does), else through sudo when it is refused."""
  out = ''
  for cmd in (['nmcli', *args], ['sudo', '-n', 'nmcli', *args]):
    try:
      p = subprocess.run(cmd, capture_output=True, text=True, timeout=NMCLI_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
      return 1, str(e)
    out = (p.stdout or '') + (p.stderr or '')
    if p.returncode == 0 or not any(d in out.lower() for d in _DENIED):
      return p.returncode, out
  return 1, out


def split_terse(line: str) -> list[str]:
  """One line of `nmcli -t` (a ':' inside a value comes escaped as '\\:')."""
  out, cur, esc = [], [], False
  for ch in line:
    if esc:
      cur.append(ch)
      esc = False
    elif ch == '\\':
      esc = True
    elif ch == ':':
      out.append(''.join(cur))
      cur = []
    else:
      cur.append(ch)
  out.append(''.join(cur))
  return out


class Nm:
  def __init__(self, run: Runner = run_nmcli):
    self.run = run

  def saved_profile(self, ssid: str) -> str | None:
    """The UUID of the saved Wi-Fi connection for this SSID."""
    code, out = self.run(['-t', '-f', 'UUID,TYPE', 'connection', 'show'])
    if code != 0:
      return None
    for line in out.splitlines():
      parts = split_terse(line)
      if len(parts) < 2 or parts[1] != '802-11-wireless':
        continue
      c, s = self.run(['-g', '802-11-wireless.ssid', 'connection', 'show', parts[0]])
      if c == 0 and s.strip() == ssid:
        return parts[0]
    return None

  def active_ssid(self) -> str | None:
    code, out = self.run(['-t', '-f', 'ACTIVE,SSID', 'device', 'wifi', 'list', '--rescan', 'no'])
    if code != 0:
      return None
    for line in out.splitlines():
      parts = split_terse(line)
      if len(parts) >= 2 and parts[0] == 'yes':
        return parts[1]
    return None

  def rescan(self, ssid: str) -> None:
    # a probe for this one name, which finds a hidden hotspot too. NetworkManager
    # refuses one right after another scan; the next step asks again
    self.run(['device', 'wifi', 'rescan', 'ssid', ssid])

  def visible(self, ssid: str) -> bool:
    code, out = self.run(['-t', '-f', 'SSID', 'device', 'wifi', 'list', '--rescan', 'no'])
    return code == 0 and any(split_terse(line)[0] == ssid for line in out.splitlines())

  def up(self, uuid: str) -> bool:
    code, out = self.run(['connection', 'up', 'uuid', uuid])
    if code != 0:
      log(f'jetlink hotspot: nmcli connection up failed: {out.strip()[:200]}')
    return code == 0


# -- the switch ---------------------------------------------------------------

class Switcher:
  """One call: look for that SSID until the comma is on it, or the call's time is up."""

  def __init__(self, nm: Nm, clock: Callable[[], float] = time.monotonic, ssid_file: str = SSID_FILE):
    self.nm = nm
    self.clock = clock
    self.ssid_file = ssid_file
    self.ssid: str | None = None
    self.uuid: str | None = None
    self.deadline = 0.0
    self.next_scan = 0.0
    self.now_mode = False
    self.armed_at = 0.0
    self.failures = 0

  @property
  def armed(self) -> bool:
    return self.ssid is not None

  def default_ssid(self) -> str:
    try:
      with open(self.ssid_file, encoding='utf-8') as f:
        return f.read().strip()
    except OSError:
      return ''

  def request(self, req: Request) -> None:
    ssid = req.ssid or self.default_ssid()
    now = self.clock()
    if not ssid:
      log(f'jetlink hotspot: a call from {req.host} names no hotspot and there is no {self.ssid_file}: ignored')
      return
    if self.armed and ssid == self.ssid:
      if req.up and not self.now_mode:
        log(f'jetlink hotspot: {req.host} says the hotspot is on: switching now')
        self._arm(now, now_mode=True)
      elif not self.now_mode:
        self.deadline = now + ARM_SECONDS  # a repeated call extends the wait, scans no more often
      return
    if self.nm.active_ssid() == ssid:
      log('jetlink hotspot: already on the hotspot')
      return
    uuid = self.nm.saved_profile(ssid)
    if uuid is None:
      log('jetlink hotspot: that hotspot is not saved on the comma: join it once by hand (Settings > Network)')
      return
    if req.up:
      log(f'jetlink hotspot: {req.host} ({req.phone}) says the hotspot is on: switching now ' +
            f'(up to {NOW_SECONDS:.0f} s, {NOW_TRIES} tries)')
    else:
      log(f'jetlink hotspot: {req.host} ({req.phone}) calls: waiting for the hotspot up to {ARM_SECONDS:.0f} s')
    self.ssid, self.uuid = ssid, uuid
    self._arm(now, now_mode=req.up)

  def _arm(self, now: float, now_mode: bool) -> None:
    self.now_mode = now_mode
    self.armed_at = now
    self.failures = 0
    self.deadline = now + (NOW_SECONDS if now_mode else ARM_SECONDS)
    self.next_scan = now

  def interval(self, now: float) -> float:
    if self.now_mode or now - self.armed_at < FAST_SCAN_SECONDS:
      return SCAN_EVERY
    return SCAN_EVERY_SLOW

  def step(self) -> None:
    """Called often; works only while a call is open."""
    if not self.armed:
      return
    now = self.clock()
    if now >= self.deadline:
      log(f'jetlink hotspot: not on the hotspot after {self.deadline - self.armed_at:.0f} s: stopped looking')
      self._disarm()
      return
    if now < self.next_scan:
      return
    self.next_scan = now + self.interval(now)
    assert self.ssid is not None and self.uuid is not None
    if self.nm.active_ssid() == self.ssid:
      log('jetlink hotspot: on the hotspot')
      self._disarm()
      return
    if self.nm.visible(self.ssid):
      if self.nm.up(self.uuid):
        log('jetlink hotspot: switched to the hotspot')
        self._disarm()
        return
      self.failures += 1
      if self.failures >= (NOW_TRIES if self.now_mode else SCAN_UP_TRIES):
        log(f'jetlink hotspot: joining failed {self.failures} times: stopped (is the saved password right?)')
        self._disarm()
      return
    self.nm.rescan(self.ssid)

  def _disarm(self) -> None:
    self.ssid = self.uuid = None
    self.now_mode = False


# -- the process --------------------------------------------------------------

def _params_dir() -> Path:
  from openpilot.sunnypilot.jetlink_adapter import _params_dir as params_dir
  return params_dir()


def wifi_mode() -> bool:
  """The Jetlink setting is Wi-Fi, read as a file as link_on() does."""
  try:
    return (_params_dir() / 'JetlinkLink').read_text().strip() == WIFI_MODE
  except (OSError, ValueError):
    return False


def should_run(started: bool, params, CP) -> bool:
  """manager's rule: on- and offroad, while Jetlink is set to Wi-Fi."""
  return wifi_mode()


def old_copies(proc: Path = Path('/proc'), me: int | None = None) -> list[int]:
  """Pids of a copy of this script started from /data/continue.sh."""
  me = os.getpid() if me is None else me
  pids = []
  for d in proc.iterdir() if proc.is_dir() else ():
    if not d.name.isdigit() or int(d.name) == me:
      continue
    try:
      argv = (d / 'cmdline').read_bytes().split(b'\0')
    except OSError:
      continue
    # the interpreter running that file, not a shell or editor that names it
    if len(argv) >= 2 and b'python' in os.path.basename(argv[0]) and argv[1].decode(errors='replace').endswith(OLD_COPY):
      pids.append(int(d.name))
  return pids


def stop_old_copies() -> None:
  """End an old copy (it may run as root, hence sudo), so a call is answered once."""
  for pid in old_copies():
    log(f'jetlink hotspot: stopping the copy started from /data/continue.sh (pid {pid}); ' +
          'remove its line from /data/continue.sh')
    for cmd in (['kill', str(pid)], ['sudo', '-n', 'kill', str(pid)]):
      try:
        if subprocess.run(cmd, capture_output=True, timeout=5).returncode == 0:
          break
      except (OSError, subprocess.TimeoutExpired):
        pass


def _listen(port: int) -> socket.socket:
  """The call's socket, waiting out a port that is not free yet rather than exiting."""
  while True:
    try:
      sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      sock.bind(('', port))
      sock.settimeout(0.5)
      return sock
    except OSError as e:
      log(f'jetlink hotspot: cannot listen on UDP {port}: {e}')
      time.sleep(10.0)


def serve(port: int = REQUEST_PORT, switcher: Switcher | None = None) -> None:
  sock = _listen(port)
  sw = switcher or Switcher(Nm())
  log(f'jetlink hotspot: listening for calls on UDP {port}')
  next_old_check = 0.0
  while True:
    if time.monotonic() >= next_old_check:
      # also later: continue.sh's copy can start after this one
      next_old_check = time.monotonic() + 60.0
      stop_old_copies()
    try:
      data, (host, _) = sock.recvfrom(MAX_PACKET + 1)
    except TimeoutError:
      data = None
    except OSError as e:
      log(f'jetlink hotspot: socket error: {e}')
      time.sleep(1.0)
      data = None
    try:
      if data is not None:
        req = parse(data, host)
        if req is not None:
          sw.request(req)
      sw.step()
    except Exception as e:  # a surprise from nmcli's output: drop this call, keep listening
      log(f'jetlink hotspot: {type(e).__name__}: {e}')
      sw._disarm()


def send(ssid: str, port: int = REQUEST_PORT, up: bool = True) -> None:
  """A call by hand, from the comma itself or another machine on its network:
  python3 -m openpilot.sunnypilot.jetlink_adapter.hotspot send "<hotspot>"."""
  data = json.dumps({'jetlink': 'hotspot', 'v': 1, 'id': 'manual', 'ssid': ssid, 'up': up}).encode()
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.sendto(data, ('255.255.255.255', port))


def main() -> None:
  global log
  try:
    from openpilot.common.swaglog import cloudlog
    log = cloudlog.warning
  except Exception:
    pass
  serve()


if __name__ == '__main__':
  if len(sys.argv) >= 3 and sys.argv[1] == 'send':
    send(sys.argv[2])
  else:
    main()
