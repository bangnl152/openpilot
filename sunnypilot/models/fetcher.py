"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import time

import requests
from requests.exceptions import (SSLError, RequestException, HTTPError)
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.models.helpers import REQUIRED_JSON_VERSION, ensure_pmv2_lat_override, is_bundle_version_compatible

from cereal import custom


class ModelParser:
  """Handles parsing of model data into cereal objects"""

  @staticmethod
  def _parse_download_uri(download_uri_data) -> custom.ModelManagerSP.DownloadUri:
    download_uri = custom.ModelManagerSP.DownloadUri()
    download_uri.uri = download_uri_data.get("url")
    download_uri.sha256 = download_uri_data.get("sha256")
    return download_uri

  @staticmethod
  def _parse_artifact(artifact_data) -> custom.ModelManagerSP.Artifact:
    artifact = custom.ModelManagerSP.Artifact()
    artifact.fileName = artifact_data.get("file_name")
    artifact.downloadUri = ModelParser._parse_download_uri(artifact_data.get("download_uri", {}))
    return artifact

  @staticmethod
  def _parse_model(model_data) -> custom.ModelManagerSP.Model:
    model = custom.ModelManagerSP.Model()

    raw_type = model_data.get("type")
    # Catalogs mark combined driving models as "chunked". The cereal enum
    # still calls that slot supercombo, which is the driving model modeld loads.
    model.type = "supercombo" if raw_type == "chunked" else raw_type
    model.artifact = ModelParser._parse_artifact(model_data.get("artifact", {}))
    if metadata := model_data.get("metadata"):
      model.metadata = ModelParser._parse_artifact(metadata)
    return model

  @staticmethod
  def _parse_overrides(overrides_data: dict[str, str]) -> list[custom.ModelManagerSP.Override]:
    overrides = []
    for key, value in overrides_data.items():
      override = custom.ModelManagerSP.Override()
      override.key = key
      override.value = value
      overrides.append(override)
    return overrides

  @staticmethod
  def _parse_bundle(bundle) -> custom.ModelManagerSP.ModelBundle:
    model_bundle = custom.ModelManagerSP.ModelBundle()
    model_bundle.index = int(bundle["index"])
    model_bundle.internalName = bundle["short_name"]
    model_bundle.displayName = bundle["display_name"]
    model_bundle.models = [ModelParser._parse_model(model) for model in bundle.get("models",[])]
    model_bundle.status = 0
    model_bundle.generation = int(bundle["generation"])
    model_bundle.environment = bundle["environment"]
    model_bundle.runner = bundle.get("runner", custom.ModelManagerSP.Runner.snpe)
    model_bundle.is20hz = bundle.get("is_20hz", False)
    model_bundle.minimumSelectorVersion = int(bundle["minimum_selector_version"])
    overrides_data = ensure_pmv2_lat_override(dict(bundle.get("overrides", {})), bundle.get("short_name", ""))
    model_bundle.overrides = ModelParser._parse_overrides(overrides_data)
    model_bundle.ref = bundle.get("ref")

    return model_bundle

  @staticmethod
  def parse_models(json_data: dict) -> list[custom.ModelManagerSP.ModelBundle]:
    found_bundles = [ModelParser._parse_bundle(bundle) for bundle in json_data.get("bundles", [])]
    return [bundle for bundle in found_bundles if is_bundle_version_compatible(bundle.to_dict())]


class ModelCache:
  """Handles caching of model data to avoid frequent remote fetches"""

  def __init__(self, params: Params, cache_timeout: int = int(3600 * 1e9),
               cache_key: str = "ModelManager_ModelsCache", sync_key: str = "ModelManager_LastSyncTime"):
    self.params = params
    self.cache_timeout = cache_timeout
    self._LAST_SYNC_KEY = sync_key
    self._CACHE_KEY = cache_key

  def _is_expired(self) -> bool:
    """Checks if the cache has expired"""
    current_time = int(time.monotonic() * 1e9)
    last_sync = self.params.get(self._LAST_SYNC_KEY) or 0
    return bool(last_sync == 0) or (current_time - last_sync) >= self.cache_timeout

  def get(self) -> tuple[dict, bool]:
    """
    Retrieves cached model data and expiration status atomically.
    Returns: Tuple of (cached_data, is_expired)
    If no cached data exists or on error, returns an empty dict
    """
    try:
      cached_data = self.params.get(self._CACHE_KEY)
      if not cached_data:
        cloudlog.warning("No cached model data available")
        return {}, True
      return cached_data, self._is_expired()
    except Exception as e:
      cloudlog.exception(f"Error retrieving cached model data: {str(e)}")
      return {}, True

  def set(self, data: dict) -> None:
    """Updates the cache with new model data"""
    self.params.put(self._CACHE_KEY, data, block=True)
    self.params.put(self._LAST_SYNC_KEY, int(time.monotonic() * 1e9), block=True)


class ModelFetcher:
  """Handles fetching and caching of model data from remote source"""
  MODEL_URL = "https://raw.githubusercontent.com/sunnypilot/sunnypilot-models/refs/heads/gh-pages/docs/driving_models_v22.json"
  CHESTNUT_CATALOG_TEMPLATE = "https://raw.githubusercontent.com/sunnypilot/sunnypilot-models/refs/heads/gh-pages/docs/driving_models_chestnut_v{version}.json"
  CHESTNUT_CATALOG_VERSION = 25
  MODEL_URL_CHESTNUT = CHESTNUT_CATALOG_TEMPLATE.format(version=CHESTNUT_CATALOG_VERSION)
  CHESTNUT_MERGED_KEY = "chestnutPlainMerged"
  CHESTNUT_INDEX_OFFSET = 10000

  def __init__(self, params: Params):
    self.params = params
    self.model_cache = ModelCache(params)
    self.chestnut_cache = ModelCache(params, cache_key="ModelManager_ModelsCacheChestnut", sync_key="ModelManager_LastSyncTimeChestnut")
    self.model_parser = ModelParser()

  def _fetch_and_cache_models(self, url: str | None = None, cache: ModelCache | None = None) -> list[custom.ModelManagerSP.ModelBundle] | None:
    """Fetches fresh model data from remote and updates cache.
    Returns None on transport errors. Raises on 404 and other fatal HTTP errors.
    """
    url = url or self.MODEL_URL
    cache = cache or self.model_cache
    if cache is self.chestnut_cache and (catalog := self._jetlink_catalog()) is not None:
      cache.set(catalog)
      cloudlog.debug("Big-model cache updated from jetlink's model index")
      return self.model_parser.parse_models(catalog)
    try:
      response = requests.get(url, timeout=10)

      # Explicitly handle 404 differently
      if response.status_code == 404:
        cloudlog.error(f"Models URL returned 404 Not Found: {url}")
        raise HTTPError(f"404 Not Found: {url}", response=response)

      # Raise for any other 4xx/5xx
      response.raise_for_status()

      json_data = response.json()
      if cache is self.chestnut_cache:
        json_data = self._merge_newer_chestnut_catalogs(json_data)
        json_data = {**json_data, self.CHESTNUT_MERGED_KEY: True}
      cache.set(json_data)
      cloudlog.debug("Successfully updated models cache")
      return self.model_parser.parse_models(json_data)

    except ConnectionError as e:
      cloudlog.warning(f"DNS/connection error while fetching models: {e}")
    except SSLError as e:
      cloudlog.warning(f"SSL error while fetching models: {e}")
    except RequestException as e:
      cloudlog.warning(f"Request transport error while fetching models: {e}")
    except Exception as e:
      cloudlog.exception(f"Unexpected error fetching models: {e}")

    return None

  def _jetlink_catalog(self) -> dict | None:
    """Jetlink's model index when the link is on and no chestnut is fitted.

    Link off, a chestnut, or a failed fetch keeps sunnypilot's list, including
    the SPTGPLN1 catalogs this branch merges in.
    """
    from openpilot.sunnypilot import jetlink_adapter
    if not jetlink_adapter.link_on() or not jetlink_adapter.lists_big_models():
      return None
    return jetlink_adapter.big_catalog(REQUIRED_JSON_VERSION)

  def _plain_artifact_published(self, bundle: dict) -> bool:
    """Only merge newer-catalog builds published in the runtime-independent SPTGPLN1 format."""
    models = bundle.get("models") or []
    url = ((models[0].get("artifact") or {}).get("download_uri") or {}).get("url") if models else None
    if not url:
      return False
    try:
      response = requests.get(url, headers={"Range": "bytes=0-7"}, timeout=8, allow_redirects=True)
      return response.status_code in (200, 206) and response.content[:8] == b"SPTGPLN1"
    except RequestException:
      return False

  def _merge_newer_chestnut_catalogs(self, base: dict) -> dict:
    """Keep the v25 builds this runtime runs, and append newer SPTGPLN1 models from later catalogs.

    Newer entries are preferred from the newest catalog first and verified to be SPTGPLN1 so
    incompatible tinygrad pickles (like v27) and removed files (like v26) are skipped.
    """
    bundles = list(base.get("bundles") or [])
    base_refs = {bundle.get("ref") for bundle in bundles}
    newer_catalogs: list[dict] = []
    for version in range(self.CHESTNUT_CATALOG_VERSION + 1, self.CHESTNUT_CATALOG_VERSION + 11):
      url = self.CHESTNUT_CATALOG_TEMPLATE.format(version=version)
      try:
        response = requests.get(url, timeout=10)
        if response.status_code == 404:
          break
        response.raise_for_status()
        newer_catalogs.append(response.json())
      except Exception as e:
        cloudlog.warning(f"chestnut catalog v{version} probe stopped: {e}")
        break

    picked: dict[str, dict] = {}
    for newer in reversed(newer_catalogs):
      for bundle in newer.get("bundles") or []:
        ref = bundle.get("ref")
        if not ref or ref in base_refs or ref in picked or bundle.get("is_big") is False:
          continue
        if not self._plain_artifact_published(bundle):
          cloudlog.warning(f"skipping {bundle.get('display_name')}: not a published SPTGPLN1 artifact")
          continue
        picked[ref] = {**bundle, "minimum_selector_version": str(REQUIRED_JSON_VERSION)}

    added = []
    next_index = max((int(b.get("index", 0)) for b in bundles), default=-1) + 1
    for bundle in sorted(picked.values(), key=lambda b: int(b.get("index", 0))):
      bundles.append({**bundle, "index": next_index})
      next_index += 1
      added.append(bundle.get("display_name"))
    if added:
      cloudlog.warning(f"chestnut catalog merged ({len(added)}): {', '.join(added)}")
    return {**base, "bundles": bundles}

  def _bundles(self, cache: ModelCache, url: str, index_offset: int = 0, fresh_key: str | None = None) -> list[custom.ModelManagerSP.ModelBundle]:
    cached_data, is_expired = cache.get()
    if fresh_key and cached_data and not cached_data.get(fresh_key):
      is_expired = True

    bundles = None
    if cached_data and not is_expired:
      cloudlog.debug("Using valid cached models data")
      bundles = self.model_parser.parse_models(cached_data)

    if not bundles:
      fetched_bundles = self._fetch_and_cache_models(url, cache)
      if fetched_bundles is not None:
        bundles = fetched_bundles
      elif not cached_data:
        cloudlog.warning("Failed to fetch fresh data and no cache available")
        bundles = []
      else:
        cloudlog.warning("Failed to fetch fresh data. Using expired cache as fallback")
        bundles = self.model_parser.parse_models(cached_data)

    if index_offset:
      for bundle in bundles:
        bundle.index = int(bundle.index) + index_offset
    return bundles

  def get_available_bundles(self) -> list[custom.ModelManagerSP.ModelBundle]:
    """Small (on-device) driving models."""
    return self._bundles(self.model_cache, self.MODEL_URL)

  def get_chestnut_bundles(self) -> list[custom.ModelManagerSP.ModelBundle]:
    """Big driving models compiled for the chestnut eGPU."""
    return self._bundles(self.chestnut_cache, self.MODEL_URL_CHESTNUT, self.CHESTNUT_INDEX_OFFSET, fresh_key=self.CHESTNUT_MERGED_KEY)

if __name__ == "__main__":
  params = Params()
  model_fetcher = ModelFetcher(params)
  bundles = model_fetcher.get_available_bundles()
  for bundle in bundles:
    for model in bundle.models:
      model_overrides = {override.key: override.value for override in bundle.overrides}
      # Print model details
      print(f"Bundle: {bundle.internalName}, Type: {model.type}, Status: {bundle.status}, Overrides: {model_overrides}")
      # Print artifact details
      print(f"Artifact: {model.artifact.fileName}, Download URI: {model.artifact.downloadUri.uri}")
      # Print metadata details
      print(f"Metadata: {model.metadata.fileName}, Download URI: {model.metadata.downloadUri.uri}")
