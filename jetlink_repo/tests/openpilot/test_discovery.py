"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

Finding the phone by its beacons (dial file `auto`).
"""
from __future__ import annotations

import json
import socket
import time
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
    # find() waits only while the listener is new: give its thread a moment
    # to read each datagram, or a loaded machine runs out of tries
    for _ in range(50):
      send.sendto(beacon(port=6000), ('127.0.0.1', port))
      time.sleep(0.05)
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


def route(iface, dest, gw, mask):
  """One /proc/net/route row, as the kernel writes it (little-endian hex)."""
  def le(a):
    return f"{int.from_bytes(socket.inet_aton(a), 'little'):08X}"
  return f"{iface}\t{le(dest)}\t{le(gw)}\t0003\t0\t0\t600\t{le(mask)}\t0\t0\t0"


def routes_of(tmp_path, *rows):
  p = tmp_path / 'route'
  p.write_text('Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n' + '\n'.join(rows) + '\n')
  return discovery._routes(p)


HOTSPOT = ('wlan0', '172.17.86.0', '0.0.0.0', '255.255.255.0')
HOTSPOT_DEFAULT = ('wlan0', '0.0.0.0', '172.17.86.102', '0.0.0.0')
ROUTER = ('wlan0', '192.168.1.0', '0.0.0.0', '255.255.255.0')
ROUTER_DEFAULT = ('wlan0', '0.0.0.0', '192.168.1.1', '0.0.0.0')


def test_on_link_reads_the_routing_table(tmp_path):
  rt = routes_of(tmp_path, route(*HOTSPOT), route(*HOTSPOT_DEFAULT))
  assert discovery.on_link('172.17.86.102', rt)
  assert not discovery.on_link('192.168.1.50', rt)
  assert discovery.gateways(rt) == {'172.17.86.102'}
  assert discovery.on_link('192.168.1.50', [])   # no table to read: every host is


def test_after_leaving_the_router_its_beacon_is_not_dialed(tmp_path):
  # on the car's router the phone beaconed from 192.168.1.50; the comma then
  # joined the phone's hotspot, and that beacon is still fresh
  clock = Clock()
  heard = discovery.Listener(clock=clock)
  heard.note(beacon(), '192.168.1.50')
  on_hotspot = routes_of(tmp_path, route(*HOTSPOT), route(*HOTSPOT_DEFAULT))
  assert heard.newest(routes=on_hotspot) is None
  clock.now += 0.5
  heard.note(beacon(), '172.17.86.102')
  assert heard.newest(routes=on_hotspot).host == '172.17.86.102'


def test_the_phone_as_the_gateway_comes_first(tmp_path):
  # the comma on both (a router on one interface, the hotspot on another):
  # the phone's own hotspot, one hop, even when the other beacon is newer
  clock = Clock()
  heard = discovery.Listener(clock=clock)
  heard.note(beacon(), '172.17.86.102')
  clock.now += 0.5
  heard.note(beacon(), '192.168.1.50')
  both = routes_of(tmp_path, route(*HOTSPOT), route(*HOTSPOT_DEFAULT), route('wlan1', *ROUTER[1:]))
  assert heard.newest(routes=both).host == '172.17.86.102'
  on_router = routes_of(tmp_path, route(*ROUTER), route(*ROUTER_DEFAULT))
  assert heard.newest(routes=on_router).host == '192.168.1.50'
