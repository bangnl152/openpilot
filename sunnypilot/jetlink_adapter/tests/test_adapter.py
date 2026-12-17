"""
The adapter for jetlink API 4 on qmpilot: the checks jetlink holds a fork to
(jetlink.openpilot.testing), and what qmpilot's adapter does differently from
jetlink's Stock. None of them needs a comma, a built params library or cereal.
"""
import importlib
import os
import pickle
import re
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock  # noqa: TID251  (mock.patch only)

import pytest

from jetlink.openpilot import testing
from jetlink.openpilot.hooks import Hooks, Off

from openpilot.common.basedir import BASEDIR
from openpilot.sunnypilot import jetlink_adapter

MODELD = Path(BASEDIR) / 'sunnypilot/modeld_v2/modeld.py'
HOOKS = ('should_run', 'status', 'reason', 'prepare', 'handed_over', 'state', 'shutdown_step', 'runtime',
         'swap_events')


class ParamsDir:
  """Every test under a params store of its own: link_on() reads the setting."""

  @pytest.fixture(autouse=True)
  def params_dir(self, tmp_path):
    with mock.patch.dict(os.environ, {'PARAMS_ROOT': str(tmp_path), 'OPENPILOT_PREFIX': 'jl4test'}):
      self.store = tmp_path / 'jl4test'
      self.store.mkdir()
      jetlink_adapter.hooks.cache_clear()
      yield
    jetlink_adapter.hooks.cache_clear()

  def link(self, value: int) -> None:
    (self.store / jetlink_adapter.KEYS.link).write_text(str(value))


class TestJetlinkChecks(ParamsDir):
  def test_the_adapter(self):
    heavy = ('openpilot.common.params', 'openpilot.common.swaglog', 'cereal')
    assert testing.check_adapter(jetlink_adapter, heavy=heavy) == []

  def test_the_modeld_seam(self):
    assert testing.check_seam(MODELD) == []

  def test_the_fallback(self):
    fallback = jetlink_adapter._NoJetlink('jetlink is missing')
    assert testing.check_fallback(fallback, HOOKS, link_on=jetlink_adapter.link_on) == []


class TestModeld:
  """The hook lines in modeld_v2, as porting.md has them."""

  src = MODELD.read_text()

  def test_prepare_before_going_realtime(self):
    # _enable_chestnut_realtime, above main, also calls config_realtime_process
    main = self.src.split('def main(', 1)[1]
    assert main.index('jetlink_adapter.prepare(CHESTNUT)') < main.index('config_realtime_process(7, 54)')

  def test_attach_with_the_model_and_the_small_model(self):
    assert 'model = jetlink_adapter.attach(model, small_model, vipc_client_main.width, vipc_client_main.height)' in self.src

  def test_a_hand_over_restarts_the_drop_warmup(self):
    run = self.src.index('model_output = model.run(')
    assert 'if jetlink_adapter.handed_over(model):\n        # a swap' in self.src[run:run + 300]

  def test_what_the_big_model_reads_is_written_before_run(self):
    run = self.src.index('model_output = model.run(')
    for line in ('model.v_ego = v_ego', "model.steer_deg = sm['carState'].steeringAngleDeg",
                 'model.frame_drop_ratio = frame_drop_ratio'):
      assert self.src.index(line) < run, line

  def test_in_control_is_the_adapters(self):
    # the joining model asks the adapter before every frame (Stock.in_control)
    assert 'jetlink_adapter.in_control' not in self.src


class TestAdapter(ParamsDir):
  def adapter(self):
    return jetlink_adapter.adapter()

  def test_keys_are_declared(self):
    declared = set(re.findall(r'\{"(\w+)",', (Path(BASEDIR) / 'common/params_keys.h').read_text()))
    keys = self.adapter().keys
    for name in ('link', 'offroad', 'progress', 'spec', 'pointers', 'big_model', 'catalog', 'charge_phone'):
      assert getattr(keys, name) in declared, name

  def test_params_dir_follows_the_prefix(self):
    assert self.adapter().params_dir() == self.store

  def test_warp_path_is_the_builds(self):
    path = self.adapter().warp_path(1344, 760, 512, 256)
    assert path == jetlink_adapter.WARP_DIR / 'jetlink_warp_1344x760_512x256_tinygrad.pkl'
    assert path == jetlink_adapter.warp_path(1344, 760, 512, 256)

  def test_owner_config_names_this_module(self):
    config = jetlink_adapter.owner_config()
    assert config.adapter == jetlink_adapter.__name__
    assert config.keys.progress == 'AcceleratorProgress'
    assert config.params_dir == self.store

  def test_model_constants_are_modeld_v2s(self):
    constants = ModuleType('openpilot.sunnypilot.modeld_v2.constants')
    constants.ModelConstants = object()
    with mock.patch.dict(sys.modules, {constants.__name__: constants}):
      assert self.adapter().model_constants() is constants.ModelConstants


def messages(enabled=False, mads=False):
  return {'carState': SimpleNamespace(), 'carControl': SimpleNamespace(enabled=enabled),
          'carControlSP': SimpleNamespace(mads=SimpleNamespace(enabled=mads))}


class TestInControl(ParamsDir):
  def in_control(self, sm):
    fake = ModuleType('cereal.messaging')
    fake.SubMaster = lambda services: sm
    cereal = importlib.import_module('cereal')
    with mock.patch.dict(sys.modules, {'cereal.messaging': fake}), mock.patch.object(cereal, 'messaging', fake, create=True):
      return jetlink_adapter.adapter().in_control()

  def test_openpilot_engaged(self):
    assert self.in_control(testing.FakeSubMaster(**messages(enabled=True)))

  def test_mads_engaged(self):
    assert self.in_control(testing.FakeSubMaster(**messages(mads=True)))

  def test_nothing_engaged(self):
    assert not self.in_control(testing.FakeSubMaster(**messages()))

  def test_a_dead_card_counts_as_in_control(self):
    sm = testing.FakeSubMaster(**messages())
    sm.alive['carState'] = False
    assert self.in_control(sm)

  def test_never_waits(self):
    sm = testing.FakeSubMaster(**messages())
    self.in_control(sm)
    assert sm.timeouts == [0]


class TestHooks(ParamsDir):
  def test_hooks_are_jetlinks(self):
    assert isinstance(jetlink_adapter.hooks(), Hooks)

  def test_no_checkout_is_the_link_off(self):
    self.link(2)
    with mock.patch.dict(sys.modules, {'jetlink': None}):
      hooks = jetlink_adapter.hooks()
    assert isinstance(hooks, jetlink_adapter._NoJetlink)
    assert hooks.reason() is None
    assert not jetlink_adapter.prepare(False)

  def test_another_api_tells_whoever_turned_the_link_on(self):
    with mock.patch.object(jetlink_adapter, 'API', 2):
      hooks = jetlink_adapter.hooks()
    assert isinstance(hooks, Off)
    assert jetlink_adapter.reason() is None
    self.link(2)
    assert 'API' in jetlink_adapter.reason()

  def test_link_off_never_prepares(self):
    self.link(0)
    assert not jetlink_adapter.prepare(False)
    model, small = object(), object()
    assert jetlink_adapter.attach(model, small, 1344, 760) is model

  def test_a_chestnut_never_prepares(self):
    self.link(2)
    assert not jetlink_adapter.prepare(True)

  def test_link_on_reads_the_file(self):
    assert not jetlink_adapter.link_on()
    self.link(3)
    assert jetlink_adapter.link_on()


class TestSConscript:
  def test_builds_what_the_adapter_loads(self):
    src = (Path(BASEDIR) / 'sunnypilot/jetlink_adapter/SConscript').read_text()
    assert 'jetlink_adapter.warp_path(cam_w, cam_h, model_w, model_h)' in src
    assert 'compile_warp.py' in src


@pytest.mark.skipif(not os.environ.get('JETLINK_WARP_TEST'), reason="compiles a warp: set JETLINK_WARP_TEST=1 (tinygrad on the path)")
class TestCompiledWarp:
  """The warp compile_warp.py builds is one jetlink loads, and makes what
  qmpilot's own frame_prepare makes for the same frames."""

  def test_jetlink_runs_it_as_qmpilot_warps(self):
    import numpy as np
    from jetlink.openpilot.warp import Warp, Warps
    from tinygrad.tensor import Tensor

    from openpilot.selfdrive.modeld.compile_modeld import NV12Frame, make_frame_prepare
    from openpilot.sunnypilot.jetlink_adapter import compile_warp
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
    cw, ch, mw, mh = 1344, 760, 512, 256
    with tempfile.TemporaryDirectory() as tmp:
      pkl = Path(tmp) / 'warp.pkl'
      compile_warp.compile_warp(cw, ch, mw, mh, str(pkl))
      op = SimpleNamespace(camera=lambda: (cw, ch, mw, mh), warp_path=lambda *a: pkl)
      warps = Warps(op)
      assert warps.built()
      with open(pkl, 'rb') as f:
        assert pickle.load(f)['input_specs']['M_inv'][0] == (2, 3, 3)
      buffer = get_nv12_info(cw, ch)[3]
      warp = Warp(warps.load(cw, ch, mw, mh), buffer)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, buffer, dtype=np.uint8) for _ in range(2)]
    tfms = [np.array([[1.2, 0.01, 100], [0.02, 1.1, 50], [0, 0, 1]], np.float32),
            np.array([[0.9, 0, 200], [0, 0.95, 150], [0, 0, 1]], np.float32)]
    warp.start(frames[0].ctypes.data, frames[1].ctypes.data, *tfms)
    warp.wait()
    out = np.frombuffer(warp.output, dtype=np.uint8).reshape(2, 6, mh // 2, mw // 2)
    prepare = make_frame_prepare(NV12Frame(cw, ch, *get_nv12_info(cw, ch)), mw, mh)
    size = compile_warp.frame_bytes(cw, ch)
    for i in range(2):
      np.testing.assert_array_equal(out[i], prepare(Tensor(frames[i][:size]), Tensor(tfms[i])).numpy())

