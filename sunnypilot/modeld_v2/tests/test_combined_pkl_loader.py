"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import pytest

import openpilot.sunnypilot.models.helpers as helpers
import openpilot.sunnypilot.modeld_v2.modeld as modeld_module
from openpilot.sunnypilot.modeld_v2.modeld import _find_driving_pkl
from openpilot.sunnypilot.modeld_v2.tests.conftest import DummyModel, DummyBundle, ARCHETYPES, CAM_W, CAM_H, \
  SPLIT_VISION_INPUT_SHAPES, SPLIT_POLICY_INPUT_SHAPES

ModelState = modeld_module.ModelState


# Pkl discovery

class TestFindDrivingPkl:
  def test_returns_none_when_no_bundle(self):
    assert _find_driving_pkl(None) is None

  def test_returns_none_when_no_models(self):
    bundle = DummyBundle(models=[])
    assert _find_driving_pkl(bundle) is None

  def test_returns_none_when_pkl_not_on_disk(self):
    bundle = DummyBundle(models=[
      DummyModel('vision', 'driving_fof_tinygrad.pkl'),
      DummyModel('policy', 'driving_fof_tinygrad.pkl'),
    ])
    assert _find_driving_pkl(bundle) is None

  def test_finds_pkl_by_artifact_name(self, tmp_path, monkeypatch):
    (tmp_path / 'driving_fof_tinygrad.pkl').write_bytes(b'fake')
    from openpilot.system.hardware import hw
    monkeypatch.setattr(hw.Paths, 'model_root', staticmethod(lambda: str(tmp_path)))

    bundle = DummyBundle(models=[
      DummyModel('vision', 'driving_fof_tinygrad.pkl'),
      DummyModel('policy', 'driving_fof_tinygrad.pkl'),
    ])
    result = _find_driving_pkl(bundle)
    assert result is not None
    assert 'driving_fof_tinygrad.pkl' in result


# Init — assertion guard

class TestModelStateCombinedInit:
  def test_asserts_when_no_pkl(self, monkeypatch):
    bundle = DummyBundle(models=[], is_20hz=True)
    monkeypatch.setattr(helpers, 'get_active_bundle', lambda params=None, chestnut=False: bundle, raising=False)
    monkeypatch.setattr(modeld_module, 'get_active_bundle', lambda params=None, chestnut=False: bundle, raising=False)
    with pytest.raises(AssertionError, match="No driving pkl found"):
      ModelState(cam_w=CAM_W, cam_h=CAM_H)


class TestStockEquivalence:

  def test_split_queue_keys_match_stock(self, model_state_factory):
    from openpilot.selfdrive.modeld.compile_modeld import make_input_queues
    from openpilot.sunnypilot.modeld_v2.compile_modeld import derive_frame_skip

    state = model_state_factory(ARCHETYPES['vision_policy_split'])

    frame_skip = derive_frame_skip(SPLIT_VISION_INPUT_SHAPES, SPLIT_POLICY_INPUT_SHAPES)
    stock_queues, stock_npy = make_input_queues(SPLIT_VISION_INPUT_SHAPES, SPLIT_POLICY_INPUT_SHAPES, frame_skip,
                                                device='NPY')

    # TODO-SP: remove action_t skip once SP adds prerequisite for deep models (action_t input queue)
    skip_keys = {'action_t'}
    assert set(state.input_queues.keys()) == set(stock_queues.keys()) - skip_keys, \
      f"Queue keys differ: v2={set(state.input_queues.keys())}, stock={set(stock_queues.keys())}"
    assert set(state.numpy_inputs.keys()) == set(stock_npy.keys()) - skip_keys, \
      f"Npy keys differ: v2={set(state.numpy_inputs.keys())}, stock={set(stock_npy.keys())}"

  def test_split_queue_keys_work_with_desire_key(self, model_state_factory):
    from openpilot.sunnypilot.modeld_v2.compile_modeld import derive_frame_skip, make_split_input_queues

    policy_shapes_desire = {'features_buffer': (1, 25, 512), 'desire': (1, 25, 8), 'traffic_convention': (1, 2)}
    frame_skip = derive_frame_skip(SPLIT_VISION_INPUT_SHAPES, policy_shapes_desire)
    queues, npy = make_split_input_queues(SPLIT_VISION_INPUT_SHAPES, policy_shapes_desire, frame_skip, device='NPY')

    assert 'desire_q' in queues
    assert 'desire' in npy
    assert 'img_q' in queues
    assert 'feat_q' in queues

  def test_split_vision_input_names_match_stock(self, model_state_factory):
    state = model_state_factory(ARCHETYPES['vision_policy_split'])
    assert state.vision_input_names == ['img', 'big_img']

  def test_split_output_slices_preserved(self, model_state_factory):
    arch = ARCHETYPES['vision_policy_split']
    state = model_state_factory(arch)
    assert state.vision_output_slices == arch.metadata_structure['vision']['output_slices']
    assert state.policy_output_slices == arch.metadata_structure['policy']['output_slices']


ARCHETYPE_NAMES = list(ARCHETYPES.keys())


class TestModelTypeDetection:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_combined_model_type(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert state._combined_model_type == arch.expected_model_type, \
      f"{arch.name}: got {state._combined_model_type}, expected {arch.expected_model_type}"


class TestConstantsSelection:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_constants_class(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert type(state.constants) is arch.expected_constants_class, \
      f"{arch.name}: got {type(state.constants).__name__}, expected {arch.expected_constants_class.__name__}"


class TestParserSelection:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_parser_module(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    parser_module = type(state.parser).__module__
    assert parser_module.endswith(arch.expected_parser_module), \
      f"{arch.name}: parser from {parser_module}, expected module ending with {arch.expected_parser_module}"


class TestDesireKeyDetection:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_desire_key(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert state.desire_key == arch.expected_desire_key, \
      f"{arch.name}: got {state.desire_key}, expected {arch.expected_desire_key}"


class TestVisionInputNames:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_vision_names_contain_img(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert len(state.vision_input_names) >= 1
    for name in state.vision_input_names:
      assert 'img' in name, f"{arch.name}: vision input name '{name}' missing 'img'"


class TestOutputSlices:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_vision_slices_populated(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert len(state.vision_output_slices) > 0, f"{arch.name}: vision_output_slices empty"

  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_policy_slices_match_type(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    if arch.expected_model_type == 'supercombo':
      assert state.policy_output_slices == {}, f"{arch.name}: supercombo should have empty policy slices"
    else:
      assert len(state.policy_output_slices) > 0, f"{arch.name}: split/multi should have policy slices"


class TestInputQueueCreation:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_queues_not_empty(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert len(state.input_queues) > 0, f"{arch.name}: input_queues empty"

  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_npy_contains_transforms(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert 'tfm' in state.numpy_inputs, f"{arch.name}: 'tfm' missing from npy"
    assert 'big_tfm' in state.numpy_inputs, f"{arch.name}: 'big_tfm' missing from npy"
    assert state.numpy_inputs['tfm'].shape == (3, 3)
    assert state.numpy_inputs['big_tfm'].shape == (3, 3)

  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_npy_contains_desire(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert arch.expected_desire_key in state.numpy_inputs, \
      f"{arch.name}: '{arch.expected_desire_key}' missing from npy"


class TestFrameBufferParams:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_frame_buf_params_per_vision_input(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    for name in state.vision_input_names:
      assert name in state.frame_buf_params, f"{arch.name}: frame_buf_params missing '{name}'"
      nv12_info = state.frame_buf_params[name]
      assert len(nv12_info) >= 4, f"{arch.name}: nv12_info for '{name}' too short"


class TestBundleOverrides:
  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_smoothing_params_from_overrides(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert state.LAT_SMOOTH_SECONDS == 0.1
    assert state.LONG_SMOOTH_SECONDS == 0.3

  @pytest.mark.parametrize("archetype_name", ARCHETYPE_NAMES)
  def test_generation_from_bundle(self, archetype_name, model_state_factory):
    arch = ARCHETYPES[archetype_name]
    state = model_state_factory(arch)
    assert state.generation == 10


class TestMlsimProperty:
  def test_mlsim_false_for_gen10(self, model_state_factory):
    state = model_state_factory(ARCHETYPES['supercombo_non20hz'])
    assert state.mlsim is False

  def test_mlsim_true_for_gen11(self, tmp_path, monkeypatch, patch_modeld):
    from openpilot.system.hardware import hw
    from openpilot.sunnypilot.modeld_v2.tests.conftest import write_pkl, ARCHETYPES as A

    arch = A['supercombo_non20hz']
    write_pkl(tmp_path, arch)
    bundle = DummyBundle(models=arch.model_stubs, is_20hz=arch.is_20hz, generation=11)
    patch_modeld(bundle)
    monkeypatch.setattr(hw.Paths, 'model_root', staticmethod(lambda: str(tmp_path)))

    state = ModelState(cam_w=CAM_W, cam_h=CAM_H)
    assert state.mlsim is True


class TestCrossArchetypeMismatch:
  def test_wrong_is_20hz_changes_constants(self, tmp_path, monkeypatch, patch_modeld):
    from openpilot.system.hardware import hw
    from openpilot.sunnypilot.modeld_v2.tests.conftest import write_pkl
    from openpilot.sunnypilot.modeld_v2.constants import ModelConstants

    arch = ARCHETYPES['vision_policy_split']
    write_pkl(tmp_path, arch)
    bundle = DummyBundle(models=arch.model_stubs, is_20hz=False)
    patch_modeld(bundle)
    monkeypatch.setattr(hw.Paths, 'model_root', staticmethod(lambda: str(tmp_path)))

    state = ModelState(cam_w=CAM_W, cam_h=CAM_H)
    assert type(state.constants) is ModelConstants, \
      "Wrong is_20hz should produce wrong constants class"


class TestFusedRunModelPkl:
  @pytest.mark.parametrize("cam_w,cam_h,expected_packed_bytes", [
    (1344, 760, 3309688),
    (1928, 1208, 7536760),
  ])
  def test_fused_run_model_init_and_run(self, cam_w, cam_h, expected_packed_bytes, tmp_path, monkeypatch):
    import pickle
    import types
    import numpy as np
    from openpilot.system.hardware import hw
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

    input_shapes = {
      'img': (1, 12, 128, 256),
      'big_img': (1, 12, 128, 256),
      'desire_pulse': (1, 33, 8),
      'traffic_convention': (1, 2),
      'action_t': (1, 2),
      'features_buffer': (1, 32, 32, 512),
    }
    output_slices = {
      'plan': slice(0, 495),
      'action': slice(495, 499),
      'hidden_state': slice(499, 499 + 16384),
    }
    model_meta = {'input_shapes': input_shapes, 'output_slices': output_slices}
    pkl_data = {
      'metadata': {'model': model_meta, **model_meta},
      'input_devices': {'model': 'AMD'},
      'run_model': {
        (1344, 760): _noop_jit_tuple,
        (1928, 1208): _noop_jit_tuple,
      },
    }
    pkl_path = tmp_path / 'driving_fused_tinygrad.pkl'
    with open(pkl_path, 'wb') as f:
      pickle.dump(pkl_data, f)

    bundle = DummyBundle(models=[DummyModel('supercombo', 'driving_fused_tinygrad.pkl')], is_20hz=True, generation=12)
    monkeypatch.setattr(modeld_module, 'TICI', False)
    monkeypatch.setattr(modeld_module, 'get_active_bundle', lambda params=None, chestnut=False: bundle)
    monkeypatch.setattr(hw.Paths, 'model_root', staticmethod(lambda: str(tmp_path)))

    state = ModelState(cam_w=cam_w, cam_h=cam_h, chestnut=True)
    assert state._fused is True
    assert state._packed is False
    assert state._combined_model_type == 'supercombo'
    assert set(state.input_queues.keys()) == {'img_q', 'big_img_q', 'feat_q', 'desire_q', 'packed_npy_inputs'}
    assert state.input_queues['packed_npy_inputs'].shape == (expected_packed_bytes,)

    # Verify views inside packed_npy_inputs share the underlying uint8 buffer at exact offsets
    state.numpy_inputs['tfm'][:] = np.arange(9, dtype=np.float32).reshape(3, 3)
    state.numpy_inputs['big_tfm'][:] = np.arange(9, 18, dtype=np.float32).reshape(3, 3)
    state.numpy_inputs['desire'][:] = np.arange(8, dtype=np.float32)
    state.numpy_inputs['traffic_convention'][:] = np.array([[1.0, 0.0]], dtype=np.float32)
    state.numpy_inputs['action_t'][:] = np.array([[0.25, 0.45]], dtype=np.float32)
    packed_bytes = state.input_queues['packed_npy_inputs'].numpy()
    assert np.allclose(packed_bytes[0:36].view(np.float32), np.arange(9, dtype=np.float32))
    assert np.allclose(packed_bytes[36:72].view(np.float32), np.arange(9, 18, dtype=np.float32))
    assert np.allclose(packed_bytes[72:104].view(np.float32), np.arange(8, dtype=np.float32))
    assert np.allclose(packed_bytes[104:112].view(np.float32), [1.0, 0.0])
    assert np.allclose(packed_bytes[112:120].view(np.float32), [0.25, 0.45])

    # Verify run() copies NV12 frames and unpacks tuple return
    yuv_size = get_nv12_info(cam_w, cam_h)[3]
    road_buf = types.SimpleNamespace(data=bytearray(np.full(yuv_size, 77, dtype=np.uint8)))
    wide_buf = types.SimpleNamespace(data=bytearray(np.full(yuv_size, 99, dtype=np.uint8)))
    calls = []

    class FakeTensor:
      def numpy(self):
        return np.zeros((1, 499 + 16384), dtype=np.float32)

    def fake_run_model(**kwargs):
      calls.append(set(kwargs.keys()))
      return (FakeTensor(),)

    state._run_model = fake_run_model
    state.parser = types.SimpleNamespace(parse_outputs=lambda d: d)
    out = state.run(
      {'img': road_buf, 'big_img': wide_buf},
      {'img': np.eye(3, dtype=np.float32), 'big_img': np.eye(3, dtype=np.float32)},
      {state.desire_key: np.zeros(8, dtype=np.float32),
       'traffic_convention': np.array([1.0, 0.0], dtype=np.float32),
       'action_t': np.array([0.2, 0.4], dtype=np.float32)},
      prepare_only=False,
    )
    assert calls == [{'img_q', 'big_img_q', 'feat_q', 'desire_q', 'packed_npy_inputs'}]
    assert out is not None and 'action' in out
    packed_bytes = state.input_queues['packed_npy_inputs'].numpy()
    frame_bytes = state._fused_frame_bytes
    assert np.all(packed_bytes[65656:65656 + frame_bytes] == 77)
    assert np.all(packed_bytes[65656 + frame_bytes:65656 + 2 * frame_bytes] == 99)

    # Verify prepare_only=True synchronizes the device before returning None
    from tinygrad.device import Device
    sync_calls = []
    monkeypatch.setattr(Device[state.DEV], 'synchronize', lambda: sync_calls.append(1))
    prep_out = state.run(
      {'img': road_buf, 'big_img': wide_buf},
      {'img': np.eye(3, dtype=np.float32), 'big_img': np.eye(3, dtype=np.float32)},
      {state.desire_key: np.zeros(8, dtype=np.float32),
       'traffic_convention': np.array([1.0, 0.0], dtype=np.float32),
       'action_t': np.array([0.2, 0.4], dtype=np.float32)},
      prepare_only=True,
    )
    assert prep_out is None
    assert sync_calls == [1]


def _noop_jit_tuple(**kwargs):
  return (None,)


class TestNativeSptgpln1:
  def test_comma4_warp_artifacts_present_and_valid(self):
    from pathlib import Path
    from openpilot.sunnypilot.modeld_v2.plain_artifact import is_plain_artifact, read_parts

    models_dir = Path(modeld_module.__file__).resolve().parent / 'models'
    expected_inputs = {
      'big_driving_warp_1344x760_tinygrad.pkl': ['M_inv', 'input_frame'],
      'big_driving_lightwarp_1344x760_tinygrad.pkl': ['M_inv', 'input_frame'],
      'driving_warp_1344x760_tinygrad.pkl': ['M_inv', 'big_frame', 'frame'],
      'driving_lightwarp_1344x760_tinygrad.pkl': ['M_inv', 'frame'],
    }
    for filename, want_inputs in expected_inputs.items():
      path = models_dir / filename
      assert is_plain_artifact(str(path)), f"missing or invalid SPTGPLN1 warp: {path}"
      parts, _ = read_parts(str(path))
      assert parts['run'][0]['input_names'] == want_inputs

  @pytest.mark.parametrize("chestnut,with_light", [
    (True, False),
    (True, True),
    (False, True),
  ])
  def test_native_init_and_run_packed_and_split_warps(self, chestnut, with_light, tmp_path, monkeypatch):
    import base64
    import pickle
    import types
    import numpy as np
    from tinygrad.tensor import Tensor
    from openpilot.system.hardware import hw
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
    import openpilot.sunnypilot.modeld_v2.plain_artifact as plain_artifact

    cam_w, cam_h = 1344, 760
    output_slices = {'plan': slice(0, 495), 'action': slice(495, 499)}
    input_specs = {
      'new_img': ((2, 6, 128, 256), 'uint8', 'AMD' if chestnut else 'QCOM'),
      'desire': ((1, 8), 'float32', 'AMD' if chestnut else 'QCOM'),
      'traffic_convention': ((1, 2), 'float32', 'AMD' if chestnut else 'QCOM'),
      'action_t': ((1, 2), 'float32', 'AMD' if chestnut else 'QCOM'),
      'state_img_q': ((1, 4), 'float32', 'AMD' if chestnut else 'QCOM'),
    }
    if with_light:
      input_specs['light_img'] = ((1, 6, 128, 256), 'uint8', 'AMD' if chestnut else 'QCOM')

    warp_calls = []
    light_calls = []
    model_calls = []

    class FakeWarp:
      def __init__(self, input_names, out_shape, log_list):
        self.input_names = input_names
        self._out_shape = out_shape
        self._log = log_list

      def __call__(self, **kwargs):
        assert sorted(kwargs.keys()) == sorted(self.input_names)
        self._log.append({k: v.numpy().copy() for k, v in kwargs.items()})
        return Tensor(np.zeros(self._out_shape, dtype=np.uint8), device='CPU').realize()

    def fake_model(output_buffers, **kwargs):
      model_calls.append(set(kwargs.keys()))
      output_buffers['outputs'].assign(Tensor(np.zeros((1, 499), dtype=np.float32), device='CPU')).realize()

    fake_model_jits = {
      'input_specs': input_specs,
      'output_specs': {
        'outputs': ((1, 499), 'float32', 'CPU'),
        'next_state_img_q': ((1, 4), 'float32', 'CPU'),
      },
      'metadata': {
        'output_shapes': {'outputs': (1, 499), 'next_state_img_q': (1, 4)},
        'metadata': {'output_slices': base64.b64encode(pickle.dumps(output_slices)).decode('ascii')},
      },
      'run': fake_model,
    }

    def fake_load_plain_model(path, device_map=None, verify=False):
      if 'driving_lightwarp_' in path:
        names = ['M_inv', 'input_frame'] if 'big_' in path else ['M_inv', 'frame']
        return {'run': FakeWarp(names, (1, 6, 128, 256), light_calls)}
      if 'driving_warp_' in path:
        names = ['M_inv', 'input_frame'] if 'big_' in path else ['M_inv', 'big_frame', 'frame']
        return {'run': FakeWarp(names, (2, 6, 128, 256), warp_calls)}
      return fake_model_jits

    pkl_path = tmp_path / 'driving_native_tinygrad.pkl'
    pkl_path.write_bytes(b'SPTGPLN1dummy')
    bundle = DummyBundle(models=[DummyModel('supercombo', 'driving_native_tinygrad.pkl')], is_20hz=True, generation=12)

    monkeypatch.setattr(modeld_module, 'TICI', False)
    monkeypatch.setattr(modeld_module, 'get_active_bundle', lambda params=None, chestnut=False: bundle)
    monkeypatch.setattr(hw.Paths, 'model_root', staticmethod(lambda: str(tmp_path)))
    monkeypatch.setattr(plain_artifact, 'is_plain_artifact', lambda p: True)
    monkeypatch.setattr(plain_artifact, 'load_plain_model', fake_load_plain_model)

    state = ModelState(cam_w=cam_w, cam_h=cam_h, chestnut=chestnut)
    assert state._native is True
    assert ('light_tfm' in state.numpy_inputs) is with_light
    assert ('light_img' in state.numpy_inputs) is False

    warp_calls.clear()
    light_calls.clear()
    model_calls.clear()

    yuv_size = get_nv12_info(cam_w, cam_h)[3]
    road_buf = types.SimpleNamespace(data=bytearray(np.full(yuv_size, 33, dtype=np.uint8)))
    wide_buf = types.SimpleNamespace(data=bytearray(np.full(yuv_size, 66, dtype=np.uint8)))
    light_mat = np.arange(9, dtype=np.float32).reshape(3, 3)

    state.parser = types.SimpleNamespace(parse_outputs=lambda d: d)
    out = state.run(
      {'img': road_buf, 'big_img': wide_buf},
      {'img': np.eye(3, dtype=np.float32), 'big_img': np.eye(3, dtype=np.float32), 'light': light_mat},
      {state.desire_key: np.zeros(8, dtype=np.float32),
       'traffic_convention': np.array([1.0, 0.0], dtype=np.float32),
       'action_t': np.array([0.2, 0.4], dtype=np.float32)},
      prepare_only=False,
    )
    assert out is not None and 'action' in out
    assert len(warp_calls) == 1
    if chestnut:
      assert np.all(warp_calls[0]['input_frame'][0] == 33)
      assert np.all(warp_calls[0]['input_frame'][1] == 66)
    else:
      assert np.all(warp_calls[0]['frame'] == 33)
      assert np.all(warp_calls[0]['big_frame'] == 66)
    if with_light:
      assert len(light_calls) == 1
      assert np.allclose(light_calls[0]['M_inv'][0], light_mat)
      assert 'light_img' in model_calls[0]
    else:
      assert light_calls == []
