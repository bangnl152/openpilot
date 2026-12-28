"""Tici._restore_big_cluster_freq (qmpilot cf31e43), with the same rules as cpufreq-guard/guard.sh."""
import builtins
import io

import pytest

from openpilot.system.hardware.tici import hardware as hw

POL = '/sys/devices/system/cpu/cpufreq/policy4'
STEPS = "300000 691200 1689600 2016000 2649600"


@pytest.fixture
def sysfs(monkeypatch):
  files = {
    f'{POL}/scaling_max_freq': "1689600",
    f'{POL}/scaling_available_frequencies': STEPS,
    '/sys/class/thermal/thermal_zone0/type': "cpu0-gold-usr", '/sys/class/thermal/thermal_zone0/temp': "55000",
    '/sys/class/thermal/thermal_zone1/type': "xo-therm-adc", '/sys/class/thermal/thermal_zone1/temp': "125000",
  }
  writes = []
  real_open = builtins.open

  def fake_open(path, *a, **kw):
    if isinstance(path, str) and path.startswith('/sys/'):
      if path not in files:
        raise FileNotFoundError(path)
      return io.StringIO(files[path])
    return real_open(path, *a, **kw)

  monkeypatch.setattr(builtins, "open", fake_open)
  monkeypatch.setattr(hw.glob, "glob", lambda pat: ['/sys/class/thermal/thermal_zone0', '/sys/class/thermal/thermal_zone1'])
  monkeypatch.setattr(hw, "sudo_write", lambda val, path: writes.append((path, val)))
  monkeypatch.setattr(hw, "sudo_read", lambda path: "")
  import openpilot.common.vf_switch as sw
  monkeypatch.setattr(sw, "cpu_freq_guard_enabled", lambda: True)
  return files, writes, sw


def _run():
  hw.Tici._restore_big_cluster_freq(object.__new__(hw.Tici))


def test_capped_cluster_goes_back_to_the_top_step(sysfs):
  _, writes, _ = sysfs
  _run()
  assert writes == [(f'{POL}/scaling_max_freq', "2649600")]   # xo-therm-adc's 125 C is not a CPU zone


def test_uncapped_cluster_is_left_alone(sysfs):
  files, writes, _ = sysfs
  files[f'{POL}/scaling_max_freq'] = "2649600"
  _run()
  assert writes == []


def test_real_heat_keeps_the_cap(sysfs):
  files, writes, _ = sysfs
  files['/sys/class/thermal/thermal_zone0/temp'] = "82000"
  _run()
  assert writes == []


def test_switch_off_keeps_the_cap(sysfs, monkeypatch):
  _, writes, sw = sysfs
  monkeypatch.setattr(sw, "cpu_freq_guard_enabled", lambda: False)
  _run()
  assert writes == []
