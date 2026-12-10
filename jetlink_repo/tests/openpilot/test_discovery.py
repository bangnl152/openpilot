"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

Finding the phone by its beacons (dial file `auto`).
"""
from __future__ import annotations

import json
import socket
from unittest import mock

import pytest

from jetlink.openpilot import discovery, settings


def beacon(**kw) -> bytes:
  msg = {'jetlink': 'beacon', 'v': 1, 'id': 'a1b2c3d4', 'port': 5599, 'name': 'Pixel'}
  msg.update(kw)
  return json.dumps(msg).encode()


class Clock:
  def __init__(self):
    self.now = 100.0

  def __call__(self):
    return self.now


def test_a_beacon_names_its_sender_and_port():
  assert discovery.parse(beacon(), '192.168.1.50', 1.0) == discovery.Beacon('a1b2c3d4', '192.168.1.50', 5599, 'Pixel', 1.0)


@pytest.mark.parametrize('data', [b'', b'not json', b'[]', beacon(jetlink='other'), beacon(v=2), beacon(id=''),
                                  beacon(id=7), beacon(port=0), beacon(port=70000), beacon(port='5599'),
                                  beacon(port=True), beacon(name='x' * 2000)])
def test_anything_else_on_the_port_is_no_beacon(data):
  assert discovery.parse(data, '192.168.1.50', 1.0) is None


def test_the_newest_fresh_beacon_wins_and_an_id_picks_its_phone():
  clock = Clock()
  heard = discovery.Listener(clock=clock)
  heard.note(beacon(id='old'), '192.168.1.40')
  clock.now += 1
  heard.note(beacon(id='new'), '192.168.1.41')
  assert heard.newest().host == '192.168.1.41'
  assert heard.newest('old').host == '192.168.1.40'
  assert heard.newest('nobody') is None
  clock.now += discovery.BEACON_TTL - 0.5  # old is TTL + 0.5 old, new TTL - 0.5
  assert heard.newest('old') is None
  assert heard.newest().host == '192.168.1.41'
  clock.now += 1
  assert heard.newest() is None


def test_a_phone_that_moves_is_dialed_where_it_is_now():
  clock = Clock()
  heard = discovery.Listener(clock=clock)
  heard.note(beacon(), '192.168.1.50')
  clock.now += 1
  heard.note(beacon(), '192.168.1.77')
  assert heard.newest('a1b2c3d4').host == '192.168.1.77'


def test_find_waits_for_a_beacon_no_longer_than_asked():
  heard = discovery.Listener(port=0)
  with mock.patch.object(heard, 'start'):
    assert heard.find(wait=0.05) is None
    heard.note(beacon(), '192.168.1.50')
    assert heard.find(wait=0.05).host == '192.168.1.50'


def test_a_listener_that_has_listened_a_while_does_not_wait():
  # an iPhone on its hotspot sends no beacons: every redial must not wait
  heard = discovery.Listener(port=0)
  with mock.patch.object(heard, 'start'):
    heard._started = discovery.time.monotonic() - 10
    t = discovery.time.monotonic()
    assert heard.find(wait=1.0) is None
    assert discovery.time.monotonic() - t < 0.1


def test_a_real_beacon_over_udp_is_heard():
  probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  probe.bind(('127.0.0.1', 0))
  port = probe.getsockname()[1]
  probe.close()
  heard = discovery.Listener(port=port)
  heard.start()
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as send:
    for _ in range(20):
      send.sendto(beacon(port=6000), ('127.0.0.1', port))
      found = heard.find(wait=0.1)
      if found:
        break
  assert found is not None and (found.host, found.port) == ('127.0.0.1', 6000)


@pytest.mark.parametrize('line, ident', [('auto', None), ('auto:a1b2c3d4', 'a1b2c3d4')])
def test_auto_dials_the_phone_its_beacons_name(line, ident):
  settings.DIAL_FILE.write_text(line)
  with mock.patch.object(discovery, 'find', return_value=('192.168.1.50', 5599)) as find, \
       mock.patch.object(settings, '_gateway') as gateway:
    assert settings.wifi_dial() == ('192.168.1.50', 5599)
  assert find.call_args.args[0] == ident
  gateway.assert_not_called()


def test_auto_without_a_beacon_is_the_gateway_on_wlan0():
  # an iPhone's hotspot sends no beacons; the phone is the gateway there
  settings.DIAL_FILE.write_text('auto')
  with mock.patch.object(discovery, 'find', return_value=None), \
       mock.patch.object(settings, '_gateway', return_value='172.20.10.1') as gateway:
    assert settings.wifi_dial() == ('172.20.10.1', 5599)
  assert gateway.call_args.args[0] == settings.AUTO_IFACE


def test_auto_with_neither_is_not_dialed_elsewhere():
  settings.DIAL_FILE.write_text('auto:a1b2c3d4')
  with mock.patch.object(discovery, 'find', return_value=None), \
       mock.patch.object(settings, '_gateway', return_value=None), \
       pytest.raises(ConnectionError, match='a1b2c3d4'):
    settings.wifi_dial()
