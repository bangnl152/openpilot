"""
jetlink_hotspotd (hotspot.py): the call's packet, and how the switch scans and
gives up, against a fake nmcli; the manager rule; finding a copy left running
from /data/continue.sh. No comma, no network, no openpilot build needed.
"""
import json
import os
import tempfile
from pathlib import Path
from unittest import mock  # noqa: TID251  (mock.patch only)

from openpilot.sunnypilot.jetlink_adapter import hotspot as jh


class FakeNm:
  """A fake nmcli: saved profiles, the networks in range, the one in use."""

  def __init__(self):
    self.active = 'CarWiFi'
    self.seen = {'CarWiFi'}
    self.profiles = {'u-car': 'CarWiFi', 'u-phone': "Phone Hotspot"}
    self.calls = []
    self.up_fails = False   # `connection up` fails (a wrong saved password)

  def __call__(self, args):
    self.calls.append(args)
    if args[:3] == ['-t', '-f', 'UUID,TYPE']:
      return 0, ''.join(f'{u}:802-11-wireless\n' for u in self.profiles) + 'u-lo:loopback\n'
    if args[:2] == ['-g', '802-11-wireless.ssid']:
      return 0, self.profiles[args[-1]] + '\n'
    if args[:3] == ['-t', '-f', 'ACTIVE,SSID']:
      return 0, ''.join(f"{'yes' if s == self.active else 'no'}:{s.replace(':', chr(92) + ':')}\n" for s in self.seen)
    if args[:3] == ['-t', '-f', 'SSID']:
      return 0, ''.join(s + '\n' for s in self.seen)
    if args[:3] == ['device', 'wifi', 'rescan']:
      return 0, ''
    if args[:3] == ['connection', 'up', 'uuid']:
      if self.up_fails:
        return 4, 'Error: Connection activation failed: Secrets were required'
      self.active = self.profiles[args[3]]
      return 0, ''
    raise AssertionError(args)

  def count(self, prefix):
    return sum(1 for c in self.calls if c[:len(prefix)] == prefix)


class Clock:
  def __init__(self):
    self.t = 100.0

  def __call__(self):
    return self.t


def packet(ssid="Phone Hotspot", **extra):
  return json.dumps({'jetlink': 'hotspot', 'v': 1, 'id': 'abcd1234', 'ssid': ssid, **extra}).encode()


class TestParse:
  def test_ok(self):
    r = jh.parse(packet(), '192.168.1.5')
    assert r == jh.Request('abcd1234', "Phone Hotspot", '192.168.1.5')

  def test_rejects_other_packets(self):
    assert jh.parse(b'{"jetlink":"beacon","v":1,"id":"x","port":5599}', 'h') is None
    assert jh.parse(b'garbage\xff', 'h') is None
    assert jh.parse(packet(ssid='x' * 33), 'h') is None
    assert jh.parse(b'x' * 2000, 'h') is None

  def test_split_terse(self):
    assert jh.split_terse(r'yes:a\:b') == ['yes', 'a:b']


class TestSwitcher:
  def setup_method(self):
    self.fake = FakeNm()
    self.clock = Clock()
    self.sw = jh.Switcher(jh.Nm(self.fake), self.clock, ssid_file='/nonexistent')

  def tick(self, seconds):
    end = self.clock.t + seconds
    while self.clock.t < end:
      self.clock.t += 0.5
      self.sw.step()

  def test_idle_does_nothing(self):
    self.tick(60)
    assert self.fake.calls == []

  def test_switches_when_hotspot_appears(self):
    self.sw.request(jh.parse(packet(), 'h'))
    assert self.sw.armed
    self.tick(10)
    assert self.fake.active == 'CarWiFi'
    scans = self.fake.count(['device', 'wifi', 'rescan'])
    assert 3 <= scans <= 4, scans  # every 3 s, no more often
    self.fake.seen.add("Phone Hotspot")
    self.tick(3.5)
    assert self.fake.active == "Phone Hotspot"
    assert not self.sw.armed
    n = len(self.fake.calls)
    self.tick(60)
    assert len(self.fake.calls) == n  # done: quiet

  def test_gives_up_after_arm_window(self):
    self.sw.request(jh.parse(packet(), 'h'))
    self.tick(jh.ARM_SECONDS + 5)
    assert not self.sw.armed
    assert self.fake.active == 'CarWiFi'

  def test_repeat_request_extends_not_rescans(self):
    self.sw.request(jh.parse(packet(), 'h'))
    self.tick(100)
    self.sw.request(jh.parse(packet(), 'h'))
    self.tick(100)
    assert self.sw.armed

  def test_unknown_ssid_ignored(self):
    self.sw.request(jh.parse(packet(ssid='Stranger'), 'h'))
    assert not self.sw.armed

  def test_already_there(self):
    self.fake.active = "Phone Hotspot"
    self.fake.seen.add("Phone Hotspot")
    self.sw.request(jh.parse(packet(), 'h'))
    assert not self.sw.armed

  def test_no_ssid_uses_file(self):
    with tempfile.NamedTemporaryFile('w', delete=False) as f:
      f.write("Phone Hotspot\n")
    self.sw.ssid_file = f.name
    self.sw.request(jh.parse(packet(ssid=''), 'h'))
    assert self.sw.ssid == "Phone Hotspot"


class TestNowAndLimits:
  """A call with "up": the hotspot is on, switch at once; and the limits that keep the Wi-Fi from stuttering for long."""

  def setup_method(self):
    self.fake = FakeNm()
    self.clock = Clock()
    self.sw = jh.Switcher(jh.Nm(self.fake), self.clock, ssid_file='/nonexistent')

  def tick(self, seconds):
    end = self.clock.t + seconds
    while self.clock.t < end:
      self.clock.t += 0.5
      self.sw.step()

  def test_up_flag_is_read(self):
    assert jh.parse(packet(up=True), 'h').up
    assert not jh.parse(packet(up='yes'), 'h').up
    assert not jh.parse(packet(), 'h').up

  def test_up_switches_at_once(self):
    self.fake.seen.add("Phone Hotspot")
    self.sw.request(jh.parse(packet(up=True), 'h'))
    self.tick(0.5)
    assert self.fake.active == "Phone Hotspot"
    assert not self.sw.armed
    assert self.fake.count(['device', 'wifi', 'rescan']) == 0

  def test_up_not_seen_yet_scans_then_switches(self):
    self.sw.request(jh.parse(packet(up=True), 'h'))
    self.tick(4)
    self.fake.seen.add("Phone Hotspot")
    self.tick(3.5)
    assert self.fake.active == "Phone Hotspot"

  def test_up_gives_up_after_its_window(self):
    self.sw.request(jh.parse(packet(up=True), 'h'))
    self.tick(jh.NOW_SECONDS + 1)
    assert not self.sw.armed
    scans = self.fake.count(['device', 'wifi', 'rescan'])
    assert scans <= jh.NOW_SECONDS / jh.SCAN_EVERY + 1
    n = len(self.fake.calls)
    self.tick(120)
    assert len(self.fake.calls) == n

  def test_up_stops_after_failed_tries(self):
    self.fake.seen.add("Phone Hotspot")
    self.fake.up_fails = True
    self.sw.request(jh.parse(packet(up=True), 'h'))
    self.tick(jh.NOW_SECONDS)
    assert self.fake.count(['connection', 'up', 'uuid']) == jh.NOW_TRIES
    assert not self.sw.armed

  def test_waiting_stops_after_failed_tries(self):
    self.fake.seen.add("Phone Hotspot")
    self.fake.up_fails = True
    self.sw.request(jh.parse(packet(), 'h'))
    self.tick(jh.ARM_SECONDS)
    assert self.fake.count(['connection', 'up', 'uuid']) == jh.SCAN_UP_TRIES
    assert not self.sw.armed

  def test_waiting_scans_thin_out(self):
    self.sw.request(jh.parse(packet(), 'h'))
    self.tick(jh.FAST_SCAN_SECONDS)
    fast = self.fake.count(['device', 'wifi', 'rescan'])
    self.tick(60)
    slow = self.fake.count(['device', 'wifi', 'rescan']) - fast
    assert fast >= 9
    assert slow <= 60 / jh.SCAN_EVERY_SLOW + 1

  def test_up_while_waiting_switches_at_once(self):
    self.sw.request(jh.parse(packet(), 'h'))
    self.tick(40)
    self.fake.seen.add("Phone Hotspot")
    self.sw.request(jh.parse(packet(up=True), 'h'))
    self.tick(0.5)
    assert self.fake.active == "Phone Hotspot"


class TestProcess:
  def test_runs_only_with_jetlink_on_wifi(self):
    with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {'PARAMS_ROOT': root, 'OPENPILOT_PREFIX': 'hs'}):
      store = Path(root) / 'hs'
      store.mkdir()
      assert not jh.should_run(False, None, None)
      for value, on in (('0', False), ('1', False), ('2', False), ('3', True)):
        (store / 'JetlinkLink').write_text(value)
        assert jh.should_run(False, None, None) == on, value
        assert jh.should_run(True, None, None) == on, value

  def test_finds_the_copy_started_from_continue_sh(self):
    with tempfile.TemporaryDirectory() as proc:
      def entry(pid, *argv):
        (Path(proc) / str(pid)).mkdir()
        (Path(proc) / str(pid) / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv) + b'\0')
      old = '/data/vf9-comma-tools/jetlink-wifi/hotspot-switch/jetlink_hotspot.py'
      entry(10, '/usr/local/venv/bin/python3', old)
      entry(11, 'sudo', '-n', '/usr/local/venv/bin/python3', old)        # sudo itself: not killed
      entry(12, 'tail', '-f', old)
      entry(13, '/usr/local/venv/bin/python3', '-m', 'openpilot.sunnypilot.jetlink_adapter.hotspot')
      entry(14, 'python3', old)
      (Path(proc) / 'self').mkdir()
      assert sorted(jh.old_copies(Path(proc), me=14)) == [10]
      assert sorted(jh.old_copies(Path(proc), me=1)) == [10, 14]

  def test_names_no_hotspot_of_its_own(self):
    """The hotspot's name comes from the call or the comma's own file, never the code."""
    src = Path(jh.__file__).read_text()
    assert "Xiaomi" not in src
    assert "VF9" not in src
