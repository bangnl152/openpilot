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


def test_without_the_file_the_phones_hotspot_is_dialed():
  assert settings.dial_configured() is None
  assert settings.wifi_dial() == WIFI_DIAL


@pytest.mark.parametrize('line, dial', [('192.168.61.2\n', ('192.168.61.2', 5599)), ('10.0.0.2:6000', ('10.0.0.2', 6000)),
                                        ('  ', WIFI_DIAL)])
def test_the_file_names_a_host_and_a_port(line, dial):
  settings.DIAL_FILE.write_text(line)
  assert settings.wifi_dial() == dial


def test_an_interface_is_its_default_gateway(tmp_path):
  routes = tmp_path / 'route'
  routes.write_text('Iface\tDestination\tGateway\tFlags\n'
                    'wlan0\t000A14AC\t00000000\t0001\n'
                    'wlan0\t00000000\t010A14AC\t0003\n')
  settings.DIAL_FILE.write_text('wlan0')
  with mock.patch.object(settings, 'ROUTE_FILE', routes):
    assert settings.wifi_dial() == ('172.20.10.1', 5599)


def test_an_interface_with_no_gateway_is_not_dialed_elsewhere():
  settings.DIAL_FILE.write_text('wlan9')
  with mock.patch.object(settings, '_gateway', return_value=None), pytest.raises(ConnectionError, match='wlan9'):
    settings.wifi_dial()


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
