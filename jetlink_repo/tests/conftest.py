"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.
"""
import shutil
import tempfile

import pytest

from tests.aio_fakes import FakeAio


@pytest.fixture(scope='session', autouse=True)
def sweep_mkdtemp():
  """Removes what the tests made with tempfile.mkdtemp once the run ends.
  Many make a directory and leave it, a model cache with a 700 MB sparse
  file among them: 25 runs in a night filled a 14 GB disk. The paths stay
  where they were made (the socket tests need them short)."""
  made = []
  real = tempfile.mkdtemp

  def tracked(*args, **kwargs):
    path = real(*args, **kwargs)
    made.append(path)
    return path

  tempfile.mkdtemp = tracked
  yield
  tempfile.mkdtemp = real
  for path in made:
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def fake_aio(request, monkeypatch):
  """Gadget writes go through FakeAio: only Linux has the real one, and only a
  comma has the endpoint it was made for. tests/test_aio.py, marked real_aio,
  runs the real one on Linux."""
  if request.node.get_closest_marker('real_aio'):
    return
  from jetlink.transport import ffs
  monkeypatch.setattr(ffs, '_open_aio', FakeAio)


@pytest.fixture(autouse=True)
def no_dial_file(monkeypatch, tmp_path_factory):
  """The Wi-Fi dial file (settings.DIAL_FILE) is one in a fresh directory,
  absent until a test writes it: never a machine's own /data."""
  from jetlink.openpilot import settings
  d = tmp_path_factory.mktemp('dial')
  monkeypatch.setattr(settings, 'DIAL_FILE', d / 'jetlink_tcp_server')
  monkeypatch.setattr(settings, 'PIPELINE_FILE', d / 'jetlink_pipeline')
  monkeypatch.setattr(settings, 'PIPELINE_OFF_FILE', d / 'jetlink_pipeline_off')
  # no beacons and no hotspot gateway unless a test says so: never the
  # machine's own network, nor a wait for beacons that cannot come
  from jetlink.openpilot import discovery
  monkeypatch.setattr(discovery, 'find', lambda ident=None, wait=0.0: None)
  monkeypatch.setattr(settings, 'AUTO_IFACE', 'jetlink-test-no-such-iface')
  # no routing table: every beacon's host counts as on a network the comma is on
  monkeypatch.setattr(discovery, 'ROUTE_FILE', d / 'no-route')
