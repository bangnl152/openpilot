"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import asyncio
import os
import time

import aiohttp
from openpilot.common.file_chunker import CHUNK_SIZE
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.system.hardware.hw import Paths

from cereal import messaging, custom
from openpilot.selfdrive.modeld.helpers import chestnut_present
from openpilot.sunnypilot.models.fetcher import ModelFetcher
from openpilot.sunnypilot.models.helpers import ACTIVE_BUNDLE_CHESTNUT, ACTIVE_BUNDLE_QCOM, _bundle_is_valid_locally, get_active_bundle, validate_active_bundle, verify_file
from openpilot.sunnypilot.models.model_name import DEFAULT_BIG_MODEL_REF, DEFAULT_MODEL_REF

# aiohttp's default total timeout is 5 minutes. A 45 MB chunk on this link
# takes about that long, so a stall aborted the bundle, deleted every chunk
# and the manager started the older default model from zero.
_DOWNLOAD_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=180)

# Cinque Terre V2 stays selected. Do not auto-switch to ETCW (ED).
_FALLBACK_FUSED_BIG_MODEL_REF = "37bfa1413edcdc2e8844984b83727c33f81d8f46"


class ModelManagerSP:
  """Manages model downloads and status reporting"""

  def __init__(self):
    self.params = Params()
    self.model_fetcher = ModelFetcher(self.params)
    self.pm = messaging.PubMaster(["modelManagerSP"])
    self.available_models: list[custom.ModelManagerSP.ModelBundle] = []
    self.selected_bundle: custom.ModelManagerSP.ModelBundle = None
    self.active_bundle: custom.ModelManagerSP.ModelBundle = get_active_bundle(self.params)
    self._chunk_size = 128 * 1000  # 128 KB chunks
    self._download_start_times: dict[str, float] = {}  # Track start time per model

  def _sync_artifact_progress(self, source_artifact) -> None:
    """Mirror download progress to all artifacts sharing the same filename in the selected bundle."""
    if not self.selected_bundle:
      return
    for model in self.selected_bundle.models:
      for artifact in (model.artifact, model.metadata):
        if artifact is not source_artifact and artifact.fileName == source_artifact.fileName:
          artifact.downloadProgress.status = source_artifact.downloadProgress.status
          artifact.downloadProgress.progress = source_artifact.downloadProgress.progress
          artifact.downloadProgress.eta = source_artifact.downloadProgress.eta

  def _calculate_eta(self, filename: str, progress: float) -> int:
    """Calculate ETA based on elapsed time and current progress"""
    if filename not in self._download_start_times or progress <= 0:
      return 60  # Default ETA for new downloads

    elapsed_time = time.monotonic() - self._download_start_times[filename]
    if elapsed_time <= 0:
      return 60

    # If we're at X% after Y seconds, we can estimate total time as (Y / X) * 100
    total_estimated_time = (elapsed_time / progress) * 100
    eta = total_estimated_time - elapsed_time

    return max(1, int(eta))  # Return at least 1 second if download is ongoing

  async def _download_file(self, url: str, path: str, model) -> None:
    """Downloads a single file with Range resume and progress tracking"""
    self._download_start_times[model.fileName] = time.monotonic()
    part_path = f"{path}.part"
    bytes_downloaded = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
    total_size = 0

    for attempt in range(8):
      headers = {"Range": f"bytes={bytes_downloaded}-"} if bytes_downloaded > 0 else {}
      try:
        async with aiohttp.ClientSession(timeout=_DOWNLOAD_TIMEOUT) as session:
          async with session.get(url, headers=headers) as response:
            if response.status == 416:
              break
            response.raise_for_status()
            if response.status == 206:
              cr = response.headers.get("content-range", "")
              if "/" in cr:
                total_size = int(cr.rsplit("/", 1)[1])
              mode = "ab"
            else:
              bytes_downloaded = 0
              total_size = int(response.headers.get("content-length", 0))
              mode = "wb"

            with open(part_path, mode) as f:
              async for chunk in response.content.iter_chunked(self._chunk_size):  # type: bytes
                f.write(chunk)
                bytes_downloaded += len(chunk)

                if self.params.get("ModelManager_DownloadIndex") is None:
                  raise Exception("Download cancelled")

                if total_size > 0:
                  progress = min(99.9, (bytes_downloaded / total_size) * 100)
                  model.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.downloading
                  model.downloadProgress.progress = progress
                  model.downloadProgress.eta = self._calculate_eta(model.fileName, progress)
                  self._sync_artifact_progress(model)
                  self._report_status()
        if total_size == 0 or bytes_downloaded >= total_size:
          break
      except Exception as e:
        if "Download cancelled" in str(e) or attempt == 7:
          raise
        cloudlog.warning(f"Retrying {model.fileName} from byte {bytes_downloaded} ({attempt + 1}/8): {e}")
        await asyncio.sleep(2)

    os.replace(part_path, path)
    # Remove any stale chunked files for the same filename so open_file_chunked reads the single file
    parent = os.path.dirname(path)
    base = os.path.basename(path)
    for name in os.listdir(parent):
      if name.startswith(f"{base}.chunk"):
        try:
          os.remove(os.path.join(parent, name))
        except OSError:
          pass

    # Clean up start time after download completes
    self._download_start_times.pop(model.fileName, None)

  async def _download_chunked(self, base_url: str, base_path: str, artifact) -> None:
    from openpilot.common.file_chunker import get_manifest_path, get_chunk_name
    manifest_url = get_manifest_path(base_url)
    manifest_path = get_manifest_path(base_path)

    async with aiohttp.ClientSession(timeout=_DOWNLOAD_TIMEOUT) as session:
      async with session.get(manifest_url) as resp:
        if resp.status == 404:
          raise FileNotFoundError
        resp.raise_for_status()
        num_chunks = int((await resp.read()).strip())

    self._download_start_times[artifact.fileName] = time.monotonic()

    for i in range(num_chunks):
      chunk_url = get_chunk_name(base_url, i, num_chunks)
      chunk_path = get_chunk_name(base_path, i, num_chunks)
      # Full chunks are exactly CHUNK_SIZE. Keep one that already finished so a
      # timeout does not fetch it again. The last chunk is smaller.
      if i < num_chunks - 1 and os.path.isfile(chunk_path) and os.path.getsize(chunk_path) == CHUNK_SIZE:
        progress = min(99, (i + 1) / num_chunks * 100)
        artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.downloading
        artifact.downloadProgress.progress = progress
        artifact.downloadProgress.eta = self._calculate_eta(artifact.fileName, progress)
        self._sync_artifact_progress(artifact)
        self._report_status()
        continue
      chunk_downloaded = 0
      async with aiohttp.ClientSession(timeout=_DOWNLOAD_TIMEOUT) as session:
        async with session.get(chunk_url) as response:
          response.raise_for_status()
          chunk_size = int(response.headers.get("content-length", 0))
          with open(chunk_path, 'wb') as f:
            async for data in response.content.iter_chunked(self._chunk_size):
              f.write(data)
              chunk_downloaded += len(data)
              if self.params.get("ModelManager_DownloadIndex") is None:
                raise Exception("Download cancelled")
              intra = chunk_downloaded / max(chunk_size, 1)
              progress = min(99, (i + intra) / num_chunks * 100)
              artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.downloading
              artifact.downloadProgress.progress = progress
              artifact.downloadProgress.eta = self._calculate_eta(artifact.fileName, progress)
              self._sync_artifact_progress(artifact)
              self._report_status()

    with open(manifest_path, 'w') as f:
      f.write(str(num_chunks))
    if os.path.isfile(base_path):
      os.remove(base_path)
    del self._download_start_times[artifact.fileName]

  async def _process_artifact(self, artifact, destination_path: str) -> None:
    if not artifact.downloadUri.uri:
      return None

    url = artifact.downloadUri.uri
    expected_hash = artifact.downloadUri.sha256
    filename = artifact.fileName
    full_path = os.path.join(destination_path, filename)

    try:
      if await verify_file(full_path, expected_hash):
        artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.cached
        artifact.downloadProgress.progress = 100
        artifact.downloadProgress.eta = 0
        self._sync_artifact_progress(artifact)
        self._report_status()
        return

      try:
        await self._download_chunked(url, full_path, artifact)
      except (FileNotFoundError, aiohttp.ClientResponseError):
        await self._download_file(url, full_path, artifact)

      if not await verify_file(full_path, expected_hash):
        raise ValueError(f"Hash validation failed for {filename}")

      artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.downloaded
      artifact.downloadProgress.progress = 100
      artifact.downloadProgress.eta = 0
      self._sync_artifact_progress(artifact)
      self._report_status()

    except Exception as e:
      cloudlog.error(f"Error downloading {filename}: {str(e)}")
      # Keep finished chunks and the manifest. The last chunk is smaller than
      # CHUNK_SIZE, and deleting it forced a fresh download on the next boot.
      part_path = f"{full_path}.part"
      if os.path.isfile(part_path):
        os.remove(part_path)
      artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.failed
      artifact.downloadProgress.eta = 0
      self._sync_artifact_progress(artifact)
      self.selected_bundle.status = custom.ModelManagerSP.DownloadStatus.failed
      self._report_status()
      self._download_start_times.pop(artifact.fileName, None)
      raise

  async def _process_model(self, model, destination_path: str) -> None:
    """Processes a single model download including verification"""
    model_artifact = model.artifact
    metadata_artifact = model.metadata

    await self._process_artifact(metadata_artifact, destination_path)
    await self._process_artifact(model_artifact, destination_path)

  def _report_status(self) -> None:
    """Reports current status through messaging system"""
    msg = messaging.new_message('modelManagerSP', valid=True)
    model_manager_state = msg.modelManagerSP
    if self.selected_bundle:
      model_manager_state.selectedBundle = self.selected_bundle

    if self.active_bundle:
      model_manager_state.activeBundle = self.active_bundle

    model_manager_state.availableBundles = self.available_models
    self.pm.send('modelManagerSP', msg)

  async def _download_bundle(self, model_bundle: custom.ModelManagerSP.ModelBundle, destination_path: str) -> None:
    """Downloads all models in a bundle"""
    self.selected_bundle = model_bundle
    self.selected_bundle.status = custom.ModelManagerSP.DownloadStatus.downloading
    os.makedirs(destination_path, exist_ok=True)

    try:
      seen_artifacts: set[str] = set()
      for model in self.selected_bundle.models:
        for artifact in (model.metadata, model.artifact):
          if not artifact.fileName:
            continue
          if artifact.fileName in seen_artifacts:
            artifact.downloadProgress.status = custom.ModelManagerSP.DownloadStatus.cached
            artifact.downloadProgress.progress = 100
            artifact.downloadProgress.eta = 0
          else:
            seen_artifacts.add(artifact.fileName)
            await self._process_artifact(artifact, destination_path)

      self.selected_bundle.status = custom.ModelManagerSP.DownloadStatus.downloaded
      slot = ACTIVE_BUNDLE_CHESTNUT if self.selected_bundle.index >= ModelFetcher.CHESTNUT_INDEX_OFFSET else ACTIVE_BUNDLE_QCOM
      self.params.put(slot, self.selected_bundle.to_dict(), block=True)
      if slot == ACTIVE_BUNDLE_QCOM:
        self.active_bundle = self.selected_bundle
      self.selected_bundle = None

    except Exception:
      self.selected_bundle.status = custom.ModelManagerSP.DownloadStatus.failed
      raise

    finally:
      self._report_status()

  def download(self, model_bundle: custom.ModelManagerSP.ModelBundle, destination_path: str) -> None:
    """Main entry point for downloading a model bundle"""
    asyncio.run(self._download_bundle(model_bundle, destination_path))

  def main_thread(self) -> None:
    """Main thread for model management"""
    rk = Ratekeeper(1, print_delay_threshold=None)

    while True:
      try:
        small_models = self.model_fetcher.get_available_bundles()
        big_models = self.model_fetcher.get_chestnut_bundles()
        self.available_models = small_models + big_models
        validate_active_bundle(self.params, small_models, key=ACTIVE_BUNDLE_QCOM)
        validate_active_bundle(self.params, big_models, key=ACTIVE_BUNDLE_CHESTNUT)
        self.active_bundle = get_active_bundle(self.params)

        if self.params.get("ModelManager_DownloadIndex") is None:
          if self.active_bundle is None:
            match = next((bundle for bundle in small_models if bundle.ref == DEFAULT_MODEL_REF), None)
            if match is not None:
              self.params.put("ModelManager_DownloadIndex", int(match.index))
          elif chestnut_present() and get_active_bundle(self.params, chestnut=True) is None:
            match = next((bundle for bundle in big_models if bundle.ref == _FALLBACK_FUSED_BIG_MODEL_REF), None)
            if match is not None and _bundle_is_valid_locally(match):
              self.params.put(ACTIVE_BUNDLE_CHESTNUT, match.to_dict(), block=True)
              cloudlog.warning(f"restored on-disk chestnut model {match.displayName}")
            elif match is not None:
              cloudlog.warning(f"auto-selecting chestnut model {match.displayName} ({match.ref[:12]})")
              self.params.put("ModelManager_DownloadIndex", int(match.index))

        if (index_to_download := self.params.get("ModelManager_DownloadIndex")) is not None:
          if model_to_download := next((model for model in self.available_models if model.index == index_to_download), None):
            try:
              self.download(model_to_download, Paths.model_root())
            except Exception as e:
              cloudlog.exception(e)
            finally:
              self.params.remove("ModelManager_DownloadIndex")
              self.selected_bundle = None

        if self.params.get("ModelManager_ClearCache"):
          self.clear_model_cache()
          self.params.remove("ModelManager_ClearCache")

        self._report_status()
        rk.keep_time()

      except Exception as e:
        cloudlog.exception(f"Error in main thread: {str(e)}")
        rk.keep_time()

  def clear_model_cache(self) -> None:
    """
    Clears the model cache directory of all files except those in the active model bundle.
    """

    # Keep files for both the on-device model and the chestnut big model.
    active_files = []
    for bundle in (self.active_bundle, get_active_bundle(self.params, chestnut=True)):
      if bundle is None:
        continue
      for model in bundle.models:
        if hasattr(model, 'artifact') and model.artifact.fileName:
          active_files.append(model.artifact.fileName)
        if hasattr(model, 'metadata') and model.metadata.fileName:
          active_files.append(model.metadata.fileName)

    # Remove all files except active ones (including their chunk files)
    model_dir = Paths.model_root()
    try:
      for filename in os.listdir(model_dir):
        base = filename.split('.chunk')[0] if '.chunk' in filename else filename
        if base not in active_files and filename not in active_files:
          file_path = os.path.join(model_dir, filename)
          if os.path.isfile(file_path):
            os.remove(file_path)
      cloudlog.info("Model cache cleared, keeping active model files")
    except Exception as e:
      cloudlog.exception(f"Error clearing model cache: {str(e)}")

def main():
  ModelManagerSP().main_thread()


if __name__ == "__main__":
  main()
