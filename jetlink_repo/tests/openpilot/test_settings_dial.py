"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

The Wi-Fi dial file (settings.DIAL_FILE): where the wifi setting dials, and a
usb or ios setting that names a server there reading as wifi.
"""
from __future__ import annotations

from unittest import mock

import pytest

from jetlink.openpilot import link, settings, status
from jetlink.openpilot.interface import MODES, WIFI_DIAL, Keys


def make_settings(tmp_path, mode: str) -> settings.Settings:
  params = tmp_path / 'params'
  params.mkdir()
  (params / 'JetlinkLink').write_text(str(MODES.index(mode)))
  keys = Keys(link='JetlinkLink', offroad='IsOffroad', progress='JetlinkProgress', spec='JetlinkSpec')
  return settings.Settings(settings.FileParams(params), keys)


def test_without_the_file_and_nothing_found_the_iphones_hotspot_is_dialed():
  assert settings.dial_configured() is None
  assert settings.wifi_dial() == WIFI_DIAL


def test_without_the_file_a_beacon_finds_the_phone():
  # Wi-Fi chosen in the panels and nothing over SSH: a phone on a car's router
  from jetlink.openpilot import discovery
  with mock.patch.object(discovery, 'find', return_value=('192.168.1.50', 5599)) as find:
    assert settings.wifi_dial() == ('192.168.1.50', 5599)
  assert find.call_args.args[0] is None


def test_without_the_file_or_a_beacon_the_gateway_on_wlan0_is_the_phone():
  # an Android phone's own hotspot, wherever it put its network
  with mock.patch.object(settings, '_gateway', return_value='10.71.5.1') as gateway:
    assert settings.wifi_dial() == ('10.71.5.1', 5599)
  assert gateway.call_args.args[0] == settings.AUTO_IFACE


def test_a_server_the_caller_names_is_dialed_without_looking():
  from jetlink.openpilot import discovery
  with mock.patch.object(discovery, 'find') as find:
    assert settings.wifi_dial(('127.0.0.1', 7000)) == ('127.0.0.1', 7000)
  find.assert_not_called()


@pytest.mark.parametrize('line, dial', [('192.168.61.2\n', ('192.168.61.2', 5599)), ('10.0.0.2:6000', ('10.0.0.2', 6000)),
                                        ('  ', WIFI_DIAL)])
def test_the_file_names_a_host_and_a_port(line, dial):
  settings.DIAL_FILE.write_text(line)
  assert settings.wifi_dial() == dial


@pytest.fixture
def interfaces(tmp_path):
  """A /sys/class/net with wlan0 alone."""
  net = tmp_path / 'net'
  (net / 'wlan0').mkdir(parents=True)
  with mock.patch.object(settings, 'NET_DIR', net):
    yield net


def test_an_interface_is_its_default_gateway(tmp_path, interfaces):
  routes = tmp_path / 'route'
  routes.write_text('Iface\tDestination\tGateway\tFlags\n'
                    'wlan0\t000A14AC\t00000000\t0001\n'
                    'wlan0\t00000000\t010A14AC\t0003\n')
  settings.DIAL_FILE.write_text('wlan0')
  with mock.patch.object(settings, 'ROUTE_FILE', routes):
    assert settings.wifi_dial() == ('172.20.10.1', 5599)


def test_an_interface_with_no_gateway_is_not_dialed_elsewhere(interfaces):
  (interfaces / 'wlan9').mkdir()
  settings.DIAL_FILE.write_text('wlan9')
  with mock.patch.object(settings, '_gateway', return_value=None), pytest.raises(ConnectionError, match='wlan9'):
    settings.wifi_dial()


@pytest.mark.parametrize('line, dial', [('jetlink-phone.lan', ('192.168.1.50', 5599)),
                                        ('jetlink-phone:6000', ('192.168.1.50', 6000))])
def test_a_name_that_is_no_interface_is_the_phones_host_name(interfaces, line, dial):
  # a car's router, whose DNS knows the phone: its address there, not a gateway
  settings.DIAL_FILE.write_text(line)
  with mock.patch.object(settings, '_resolve', return_value='192.168.1.50') as resolve, \
       mock.patch.object(settings, '_gateway') as gateway:
    assert settings.wifi_dial() == dial
  assert resolve.call_args.args[0] == line.split(':')[0]
  gateway.assert_not_called()


def test_a_name_that_does_not_resolve_is_not_dialed_elsewhere(interfaces):
  settings.DIAL_FILE.write_text('jetlink-phone.lan')
  with mock.patch.object(settings, '_resolve', return_value=None), pytest.raises(ConnectionError, match='does not resolve'):
    settings.wifi_dial()


def test_resolve_gives_an_ipv4_address_or_none():
  assert settings._resolve('localhost') == '127.0.0.1'
  assert settings._resolve('no-such-host.invalid', timeout=1.0) is None


@pytest.mark.parametrize('mode, named, read', [('ios', True, 'wifi'), ('usb', True, 'wifi'), ('ios', False, 'ios'),
                                               ('off', True, 'off'), ('wifi', True, 'wifi')])
def test_a_server_named_makes_a_port_setting_wifi(tmp_path, mode, named, read):
  # a fork's comma set to iOS with the file must not take the port after an update
  if named:
    settings.DIAL_FILE.write_text('wlan0')
  made = make_settings(tmp_path, mode)
  assert made.mode() == read
  assert made.holds_port() == (read in ('usb', 'ios'))


def test_the_panel_names_the_server_the_file_names():
  settings.DIAL_FILE.write_text('192.168.61.2')
  assert status.link_transport('wifi') == 'Wi-Fi (192.168.61.2)'


class Log:
  def __init__(self):
    self.lines = []

  def info(self, msg, *args):
    self.lines.append(msg % args)

  warning = info


def test_a_dial_tunes_the_route_first_and_not_every_time():
  made = link.Link(Log(), dial=WIFI_DIAL)
  settings.DIAL_FILE.write_text('192.168.61.2:5599')
  calls = []
  with mock.patch('jetlink.comma.root.run', side_effect=lambda *a, **k: calls.append(a) or True), \
       mock.patch('jetlink.client.JetlinkClient.open_tcp', side_effect=ConnectionRefusedError) as dial:
    for _ in range(2):
      with pytest.raises(ConnectionRefusedError):
        made.open()
  assert calls == [('wifi', 'tune', '192.168.61.2')]
  assert dial.call_args.args[:2] == ('192.168.61.2', 5599)


def test_pipelined_over_wifi_by_default():
  assert settings.pipelined()


def test_the_off_file_turns_pipelining_off():
  settings.PIPELINE_OFF_FILE.write_text('')
  assert not settings.pipelined()


def test_the_old_on_file_changes_nothing():
  settings.PIPELINE_FILE.write_text('')
  assert settings.pipelined()
  settings.PIPELINE_OFF_FILE.write_text('')
  assert not settings.pipelined()
