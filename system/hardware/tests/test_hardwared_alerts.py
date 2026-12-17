"""Regression tests for hardwared / alertmanager / chestnut / mapd_manager hot-loop FileLock stalls."""
import sys
import threading
import types
from unittest import mock

import pytest


def _native_extensions_import() -> bool:
  try:
    import msgq.ipc_pyx  # noqa: F401
    import openpilot.common.params_pyx  # noqa: F401
  except ImportError:
    return False
  return True


_HAS_NATIVE = _native_extensions_import()

if not _HAS_NATIVE:
  class _Sock:
    def __init__(self, *args, **kwargs):
      pass

  class _IpcError(Exception):
    pass

  _ipc = types.ModuleType("msgq.ipc_pyx")
  _ipc.Context = _Sock
  _ipc.Poller = _Sock
  _ipc.SubSocket = _Sock
  _ipc.PubSocket = _Sock
  _ipc.SocketEventHandle = _Sock
  _ipc.MultiplePublishersError = _IpcError
  _ipc.IpcError = _IpcError
  _ipc.toggle_fake_events = lambda *args, **kwargs: None
  _ipc.set_fake_prefix = lambda *args, **kwargs: None
  _ipc.get_fake_prefix = lambda *args, **kwargs: ""
  _ipc.delete_fake_prefix = lambda *args, **kwargs: None
  _ipc.wait_for_one_event = lambda *args, **kwargs: None
  sys.modules["msgq.ipc_pyx"] = _ipc

  class _Flag:
    ALL = 0

  class _Type:
    pass

  class _Unknown(Exception):
    pass

  class _Params:
    def __init__(self, d=""):
      self.d = d

  _pyx = types.ModuleType("openpilot.common.params_pyx")
  _pyx.Params = _Params
  _pyx.ParamKeyFlag = _Flag
  _pyx.ParamKeyType = _Type
  _pyx.UnknownKeyName = _Unknown
  sys.modules["openpilot.common.params_pyx"] = _pyx

from openpilot.selfdrive.selfdrived import alertmanager
from openpilot.system.hardware import hardwared
from openpilot.system.hardware.chestnut import status as chestnut_status_mod
from openpilot.system.hardware.chestnut.status import ChestnutStatus


class TestSetOffroadAlertIfChanged:
  def setup_method(self):
    hardwared.prev_offroad_states.clear()

  def test_ignores_extra_text_changes_when_hidden(self, monkeypatch):
    calls = []
    monkeypatch.setattr(hardwared, "set_offroad_alert", lambda *args: calls.append(args))

    for temp in ("61.0C", "61.1C", "61.2C", "61.3C", "61.2C"):
      hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, extra_text=temp)

    assert len(calls) == 1
    assert calls[0][:2] == ("Offroad_TemperatureTooHigh", False)

  def test_updates_extra_text_when_shown_and_clears_once(self, monkeypatch):
    calls = []
    monkeypatch.setattr(hardwared, "set_offroad_alert", lambda *args: calls.append(args))

    hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, extra_text="60.0C")
    hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", True, extra_text="95.0C")
    hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", True, extra_text="95.0C")
    hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", True, extra_text="96.1C")
    hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, extra_text="80.0C")
    hardwared.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, extra_text="79.5C")

    assert calls == [
      ("Offroad_TemperatureTooHigh", False, "60.0C"),
      ("Offroad_TemperatureTooHigh", True, "95.0C"),
      ("Offroad_TemperatureTooHigh", True, "96.1C"),
      ("Offroad_TemperatureTooHigh", False, "80.0C"),
    ]


class TestAlertManagerRemoveGuard:
  def test_clear_skips_remove_when_param_file_missing(self, tmp_path, monkeypatch):
    removed = []
    put_calls = []

    class FakeParams:
      def get_param_path(self, key=""):
        return str(tmp_path / key)

      def put(self, key, val, block=False):
        put_calls.append((key, val, block))
        (tmp_path / key).write_text("1")

      def remove(self, key):
        removed.append(key)
        (tmp_path / key).unlink(missing_ok=True)

    monkeypatch.setattr(alertmanager, "Params", FakeParams)

    # Missing file: must not call remove() (avoids taking FileLock on /data/params/d/.lock)
    alertmanager.set_offroad_alert("Offroad_TemperatureTooHigh", False)
    assert removed == []

    # After creating the alert, clearing must call remove() once, and repeat clear skips again
    alertmanager.set_offroad_alert("Offroad_TemperatureTooHigh", True, extra_text="99C")
    assert len(put_calls) == 1
    alertmanager.set_offroad_alert("Offroad_TemperatureTooHigh", False)
    assert removed == ["Offroad_TemperatureTooHigh"]
    alertmanager.set_offroad_alert("Offroad_TemperatureTooHigh", False)
    assert removed == ["Offroad_TemperatureTooHigh"]


class TestChestnutStatusOnroad:
  def test_skips_model_disk_checks_while_onroad(self, monkeypatch):
    compiled_mock = mock.Mock(return_value=False)
    avail_mock = mock.Mock(return_value=False)
    monkeypatch.setattr(chestnut_status_mod, "chestnut_compiled", compiled_mock)
    monkeypatch.setattr(chestnut_status_mod, "chestnut_model_available", avail_mock)

    cs = ChestnutStatus()
    alerts = {}
    cs.update(offroad=False, branch="vf-release-c4", usb_state=[], firmware_failed=False,
              model_loading=False, model_active=None, state=None,
              set_alert=lambda k, v, e=None: alerts.__setitem__(k, (v, e)))

    compiled_mock.assert_not_called()
    avail_mock.assert_not_called()
    assert alerts["Offroad_ChestnutUncompiled"] == (False, None)


class TestHardwaredHotLoop:
  def test_no_redundant_param_writes_or_alerts_onroad(self, monkeypatch):
    hardwared.prev_offroad_states.clear()
    put_bool_calls = []
    alert_calls = []
    metadata_calls = []

    class FakeParams:
      def get(self, key, return_default=False):
        if key in ("UptimeOffroad", "UptimeOnroad"):
          return 0.0
        if key == "HasAcceptedTerms":
          return hardwared.terms_version
        if key == "HasAcceptedTermsSP":
          return hardwared.terms_version_sp
        if key == "CompletedTrainingVersion":
          return hardwared.training_version
        return None

      def get_bool(self, key):
        return False

      def put(self, key, val, block=False):
        pass

      def put_bool(self, key, val, block=False):
        put_bool_calls.append((key, val, block))

    # 6 ticks at 2Hz (frame 0, 5, 10, 15, 20, 25):
    # ticks 0..3: voltage=13800, metered=False, fluctuating cpu temp
    # tick 4: voltage drops to 5000, metered flips True
    # tick 5: same as tick 4
    temps = [60.0, 61.5, 62.8, 60.2, 63.1, 61.0]
    voltages = [13800, 13800, 13800, 13800, 5000, 5000]
    end_event = threading.Event()
    tick = {"i": -1}

    class FakePanda:
      ignitionLine = True
      ignitionCan = False
      pandaType = hardwared.log.PandaState.PandaType.dos
      harnessStatus = hardwared.log.PandaState.HarnessStatus.normal

      def to_dict(self):
        return {}

    class FakePeripheral:
      pandaType = hardwared.log.PandaState.PandaType.dos
      voltage = 13800

      def to_dict(self):
        return {}

    class FakeSelfdrive:
      enabled = True

    class FakeSM:
      frame = -5
      updated = {"pandaStates": True, "selfdriveState": False}
      alive = {"chestnutState": False, "gpsLocationExternal": False}
      valid = {"chestnutState": False}
      recv_time = {"pandaStates": 0.0}

      def update(self, timeout):
        tick["i"] += 1
        self.frame += 5
        if tick["i"] >= len(temps):
          end_event.set()
          return
        FakePeripheral.voltage = voltages[tick["i"]]

      def __getitem__(self, key):
        if key == "pandaStates":
          return [FakePanda()]
        if key == "peripheralState":
          return FakePeripheral()
        if key == "selfdriveState":
          return FakeSelfdrive()
        return None

    class FakePM:
      def __init__(self, services):
        self.sent = 0

      def send(self, s, msg):
        self.sent += 1
        if tick["i"] >= len(temps) - 1:
          end_event.set()

    class FakeMsg:
      def __init__(self):
        self.deviceState = types.SimpleNamespace(
          cpuTempC=[60.0], gpuTempC=[55.0], memoryTempC=50.0, pmicTempC=[45.0],
          intakeTempC=30.0, cpuUsagePercent=[10], freeSpacePercent=50.0,
          gpuUsagePercent=10, memoryUsagePercent=20, screenBrightnessPercent=50,
          networkType=hardwared.NetworkType.wifi, networkMetered=False,
          networkStrength=hardwared.NetworkStrength.good, networkStats={},
          fanSpeedPercentDesired=0, maxTempC=60.0, started=True, startedMonoTime=0,
          thermalStatus=hardwared.ThermalStatus.ok, powerDrawW=5.0, somPowerDrawW=4.0,
          offroadPowerUsageUwh=0, carBatteryCapacityUwh=30000000,
        )

      def to_dict(self):
        return {}

    class FakeSampler:
      def __init__(self, readers):
        pass

      def run(self, ev):
        pass

      def get(self):
        i = min(max(tick["i"], 0), len(temps) - 1)
        return ({
          "cpu0": temps[i], "gpu0": 55.0, "ddr": 50.0, "pmic": 45.0,
          "freeSpacePercent": 50.0, "gpuUsagePercent": 10.0,
          "screenBrightnessPercent": 50, "powerDrawW": 5.0, "somPowerDrawW": 4.0,
        }, 0.1)

    class FakePowerMon:
      def calculate(self, v, ign):
        pass

      def get_power_used(self):
        return 0

      def get_car_battery_capacity(self):
        return 30000000

      def should_shutdown(self, *args):
        return False

    class FakeMeta:
      channel_type = "mici"
      channel = "vf-staging-c4"

    hw_queue = mock.Mock()
    hw_states = [
      hardwared.HardwareState(hardwared.NetworkType.wifi, None, hardwared.NetworkStrength.good, {}, False, [], []),
      hardwared.HardwareState(hardwared.NetworkType.wifi, None, hardwared.NetworkStrength.good, {}, False, [], []),
      hardwared.HardwareState(hardwared.NetworkType.wifi, None, hardwared.NetworkStrength.good, {}, False, [], []),
      hardwared.HardwareState(hardwared.NetworkType.wifi, None, hardwared.NetworkStrength.good, {}, False, [], []),
      hardwared.HardwareState(hardwared.NetworkType.cell5G, None, hardwared.NetworkStrength.good, {}, True, [], []),
      hardwared.HardwareState(hardwared.NetworkType.cell5G, None, hardwared.NetworkStrength.good, {}, True, [], []),
    ]
    hw_queue.get_nowait.side_effect = lambda: hw_states[min(max(tick["i"], 0), len(hw_states) - 1)]

    monkeypatch.setattr(hardwared.messaging, "PubMaster", FakePM)
    monkeypatch.setattr(hardwared.messaging, "SubMaster", lambda *a, **kw: FakeSM())
    monkeypatch.setattr(hardwared.messaging, "new_message", lambda *a, **kw: FakeMsg())
    monkeypatch.setattr(hardwared, "Params", FakeParams)
    monkeypatch.setattr(hardwared, "PowerMonitoring", FakePowerMon)
    monkeypatch.setattr(hardwared, "SensorSampler", FakeSampler)
    monkeypatch.setattr(hardwared, "thermal_readers", lambda cfg: {})
    monkeypatch.setattr(hardwared, "thermal_temps", lambda cfg, vals: types.SimpleNamespace(
      cpuTempC=[vals["cpu0"]], gpuTempC=[vals["gpu0"]], memoryTempC=vals["ddr"], pmicTempC=[vals["pmic"]],
    ))
    monkeypatch.setattr(hardwared, "set_usb_state", lambda ds, st: None)
    monkeypatch.setattr(hardwared, "set_offroad_alert", lambda *a: alert_calls.append(a))
    monkeypatch.setattr(hardwared, "get_short_branch", lambda: "vf-staging-c4")
    monkeypatch.setattr(hardwared, "get_build_metadata", lambda: metadata_calls.append(1) or FakeMeta())
    monkeypatch.setattr(hardwared.HARDWARE, "initialize_hardware", lambda: None)
    monkeypatch.setattr(hardwared.HARDWARE, "get_thermal_config", lambda: None)
    monkeypatch.setattr(hardwared.HARDWARE, "get_device_type", lambda: "mici")
    monkeypatch.setattr(hardwared.HARDWARE, "booted", lambda: True)
    monkeypatch.setattr(hardwared.HARDWARE, "set_power_save", lambda x: None)
    monkeypatch.setattr(hardwared.jetlink_adapter, "reason", lambda: None)
    monkeypatch.setattr(hardwared.statlog, "gauge", lambda *a, **kw: None)
    monkeypatch.setattr(hardwared.statlog, "sample", lambda *a, **kw: None)
    monkeypatch.setattr(hardwared.cloudlog, "event", lambda *a, **kw: None)

    hardwared.hardware_thread(end_event, hw_queue)

    # get_build_metadata cached outside loop
    assert len(metadata_calls) == 1

    # Voltage & NetworkMetered only written on initial value + actual transition (2 calls each, not 6)
    voltage_writes = [v for k, v, _ in put_bool_calls if k == "GithubRunnerSufficientVoltage"]
    metered_writes = [v for k, v, _ in put_bool_calls if k == "NetworkMetered"]
    assert voltage_writes == [True, False]
    assert metered_writes == [False, True]

    # Offroad_TemperatureTooHigh cleared only once despite 6 different temperatures
    temp_alerts = [a for a in alert_calls if a[0] == "Offroad_TemperatureTooHigh"]
    assert len(temp_alerts) == 1
    assert temp_alerts[0][1] is False


class TestMapdManagerAlertCaching:
  def test_only_sets_osm_alert_on_change(self, monkeypatch):
    if not _HAS_NATIVE:
      fake_osm = types.ModuleType("openpilot.sunnypilot.mapd.live_map_data.osm_map_data")
      fake_osm.OsmMapData = object
      monkeypatch.setitem(sys.modules, "openpilot.sunnypilot.mapd.live_map_data.osm_map_data", fake_osm)
    from openpilot.sunnypilot.mapd import mapd_manager

    alert_calls = []
    cleanup_calls = []
    osm_local = iter([False, False, True, True, False])
    cleanup_res = iter([["/tmp/old"], ["/tmp/old"]])

    class FakeParams:
      def get_bool(self, key):
        return next(osm_local)

    class FakeMapData:
      def tick(self):
        pass

    ticks = {"n": 0}

    class FakeRK:
      def __init__(self, *a, **kw):
        pass

      def keep_time(self):
        ticks["n"] += 1
        if ticks["n"] >= 5:
          raise StopIteration

    monkeypatch.setattr(mapd_manager, "params", FakeParams())
    monkeypatch.setattr(mapd_manager, "update_installed_version", lambda *a: None)
    monkeypatch.setattr(mapd_manager, "config_realtime_process", lambda *a: None)
    monkeypatch.setattr(mapd_manager, "Ratekeeper", FakeRK)
    monkeypatch.setattr(mapd_manager, "OsmMapData", FakeMapData)
    monkeypatch.setattr(mapd_manager, "update_osm_db", lambda: None)
    monkeypatch.setattr(mapd_manager, "get_files_for_cleanup", lambda: cleanup_calls.append(1) or next(cleanup_res))
    monkeypatch.setattr(mapd_manager, "set_offroad_alert", lambda *a: alert_calls.append(a))
    monkeypatch.setattr(mapd_manager.os, "mkdir", lambda *a: None)

    with pytest.raises(StopIteration):
      mapd_manager.main_thread()

    # 5 ticks: False, False (skip), True (change), True (skip), False (change) -> 3 calls
    assert [c[:2] for c in alert_calls] == [
      ("Offroad_OSMUpdateRequired", False),
      ("Offroad_OSMUpdateRequired", True),
      ("Offroad_OSMUpdateRequired", False),
    ]
    # get_files_for_cleanup only ran when OsmLocal was True (2 times, not 5)
    assert len(cleanup_calls) == 2

