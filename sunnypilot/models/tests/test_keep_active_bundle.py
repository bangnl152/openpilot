"""validate_active_bundle keeps the chosen model when the catalog does not list it (qmpilot cf31e43).

An empty, still-loading or failed catalog (a boot with the clock still wrong) used to clear
ModelManager_ActiveBundleChestnut, the big model Jetlink drives (18/12: the slot was empty).
Now the slot is cleared only when the files on the comma do not match.
"""
import hashlib

import pytest

from openpilot.sunnypilot.models import helpers

BIG_JETLINK = {  # a Jetlink big model: no file on the comma
  "index": 10003, "internalName": "impala-v11", "displayName": "Impala v1.1", "ref": "impala-v11",
  "environment": "release", "runner": "tinygrad", "is20hz": True, "generation": 13,
  "minimumSelectorVersion": helpers.REQUIRED_JSON_VERSION, "models": [], "overrides": [],
}


class FakeParams:
  def __init__(self, **kv):
    self.kv = dict(kv)

  def get(self, key, *a, **kw):
    return self.kv.get(key)

  def put(self, key, value, *a, **kw):
    self.kv[key] = value

  def remove(self, key):
    self.kv.pop(key, None)


def _small(file_name, sha256):
  return {
    "index": 4, "internalName": "small", "displayName": "Small", "ref": "small-ref", "environment": "release",
    "runner": "tinygrad", "is20hz": True, "generation": 13, "minimumSelectorVersion": helpers.REQUIRED_JSON_VERSION,
    "overrides": [],
    "models": [{"type": "supercombo", "artifact": {"fileName": file_name, "downloadUri": {"uri": "https://x/a", "sha256": sha256}},
                "metadata": {"fileName": "", "downloadUri": {"uri": "", "sha256": ""}}}],
  }


@pytest.fixture(autouse=True)
def model_root(tmp_path, monkeypatch):
  monkeypatch.setattr(helpers.Paths, "model_root", staticmethod(lambda: str(tmp_path)))
  helpers._LAST_VALIDATED_RAW.clear()
  return tmp_path


@pytest.mark.parametrize("catalog", [[], None])
def test_jetlink_big_model_survives_an_empty_catalog(catalog):
  p = FakeParams(**{helpers.ACTIVE_BUNDLE_CHESTNUT: BIG_JETLINK})
  helpers.validate_active_bundle(p, catalog, key=helpers.ACTIVE_BUNDLE_CHESTNUT)
  assert p.get(helpers.ACTIVE_BUNDLE_CHESTNUT) == BIG_JETLINK


def test_small_model_with_good_files_survives_an_empty_catalog(model_root):
  data = b"model"
  (model_root / "small.pkl").write_bytes(data)
  bundle = _small("small.pkl", hashlib.sha256(data).hexdigest())
  p = FakeParams(**{helpers.ACTIVE_BUNDLE_QCOM: bundle})
  helpers.validate_active_bundle(p, [], key=helpers.ACTIVE_BUNDLE_QCOM)
  assert p.get(helpers.ACTIVE_BUNDLE_QCOM) == bundle


def test_small_model_with_missing_files_is_still_cleared():
  bundle = _small("gone.pkl", "0" * 64)
  p = FakeParams(**{helpers.ACTIVE_BUNDLE_QCOM: bundle})
  helpers.validate_active_bundle(p, [], key=helpers.ACTIVE_BUNDLE_QCOM)
  assert p.get(helpers.ACTIVE_BUNDLE_QCOM) is None


def test_wrong_selector_version_is_still_cleared():
  stale = dict(BIG_JETLINK, minimumSelectorVersion=helpers.REQUIRED_JSON_VERSION - 1)
  p = FakeParams(**{helpers.ACTIVE_BUNDLE_CHESTNUT: stale})
  helpers.validate_active_bundle(p, [], key=helpers.ACTIVE_BUNDLE_CHESTNUT)
  assert p.get(helpers.ACTIVE_BUNDLE_CHESTNUT) is None
