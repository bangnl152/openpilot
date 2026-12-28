from types import SimpleNamespace

from openpilot.selfdrive.ui import vf_big_model_colors as bc


class FakeSM(dict):
  def __init__(self, alive, big):
    super().__init__(modelV2=SimpleNamespace(big=big))
    self.alive = {'modelV2': alive}


def test_default_on(tmp_path):
  assert bc.big_model_colors_enabled(dirs=(tmp_path / "a", tmp_path / "b"))


def test_switch_round_trip(tmp_path):
  dirs = (tmp_path / "a", tmp_path / "b")
  bc.set_big_model_colors(False, dirs=dirs)
  assert not bc.big_model_colors_enabled(dirs=dirs)
  assert (tmp_path / "a" / bc.PARAM).read_text() == "0"
  bc.set_big_model_colors(True, dirs=dirs)
  assert bc.big_model_colors_enabled(dirs=dirs)


def test_first_readable_wins(tmp_path):
  a, b = tmp_path / "a", tmp_path / "b"
  b.mkdir()
  (b / bc.PARAM).write_text("0")
  assert not bc.big_model_colors_enabled(dirs=(a, b))
  a.mkdir()
  (a / bc.PARAM).write_text("junk")
  assert not bc.big_model_colors_enabled(dirs=(a, b))


def test_big_model_drives():
  assert bc.big_model_drives(FakeSM(True, True))
  assert not bc.big_model_drives(FakeSM(True, False))
  assert not bc.big_model_drives(FakeSM(False, True))


def test_magenta_follows_switch_and_model(monkeypatch):
  state = {"on": True, "reads": 0}

  def enabled(dirs=bc.STORE_DIRS):
    state["reads"] += 1
    return state["on"]

  monkeypatch.setattr(bc, "big_model_colors_enabled", enabled)
  monkeypatch.setitem(bc._cache, "at", None)
  assert bc.magenta(FakeSM(True, True))
  assert not bc.magenta(FakeSM(True, False))
  reads = state["reads"]
  # small model: the switch is not read at all
  for _ in range(50):
    bc.magenta(FakeSM(True, False))
  assert state["reads"] == reads
  # switch off: magenta stops once the cache expires
  state["on"] = False
  assert bc.colors_on(now=bc._cache["at"] + 0.5)
  assert not bc.colors_on(now=bc._cache["at"] + bc.CHECK_S + 0.1)
