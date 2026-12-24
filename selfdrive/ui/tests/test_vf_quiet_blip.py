from openpilot.selfdrive.ui import vf_quiet_blip as qb
from openpilot.selfdrive.ui.vf_quiet_blip import HOLD_S, QuietBlip

SOFT, NONE, IMM, ENG = 7, 0, 8, 1


def run(seq, enabled=True, dt=0.01):
  """seq: [(sound, state, seconds)] -> sounds played, one per dt."""
  q = QuietBlip(SOFT, NONE, enabled=enabled)
  out, t = [], 0.0
  for sound, state, secs in seq:
    for _ in range(round(secs / dt)):
      out.append(q.filter(sound, state, t))
      t += dt
  return out


def test_blip_that_clears_is_silent():
  # 000000ff 19:27:13: softDisabling 0.04 s, alert held 2 s
  out = run([(NONE, "enabled", 1), (SOFT, "softDisabling", 0.04), (SOFT, "enabled", 1.96), (NONE, "enabled", 1)])
  assert SOFT not in out


def test_longest_seen_blip_is_silent():
  # 000000fd 17:19:48: 0.64 s in softDisabling
  out = run([(SOFT, "softDisabling", 0.64), (SOFT, "enabled", 1.4)])
  assert SOFT not in out


def test_real_soft_disable_sounds_after_hold():
  out = run([(SOFT, "softDisabling", 3.0), (SOFT, "disabled", 0.5)])
  first = out.index(SOFT)
  assert abs(first * 0.01 - HOLD_S) < 0.02
  assert all(s == SOFT for s in out[first:])


def test_switch_off_is_stock():
  seq = [(SOFT, "softDisabling", 0.04), (SOFT, "enabled", 1.96)]
  assert run(seq, enabled=False) == [s for s, _, secs in seq for _ in range(round(secs / 0.01))]


def test_other_sounds_untouched():
  for sound in (IMM, ENG):
    assert set(run([(sound, "softDisabling", 0.5), (sound, "enabled", 0.5)])) == {sound}


def test_soft_sound_outside_soft_disabling_untouched():
  # e.g. MADS lateral only: never softDisabling
  assert set(run([(SOFT, "disabled", 2.0)])) == {SOFT}


def test_next_blip_judged_on_its_own():
  out = run([(SOFT, "softDisabling", 0.05), (SOFT, "enabled", 1.95), (NONE, "enabled", 0.1),
             (SOFT, "softDisabling", 3.0)])
  assert SOFT in out[-150:] and SOFT not in out[:200]


def test_switch_file(tmp_path, monkeypatch):
  monkeypatch.setattr(qb, "set_switch", lambda n, on: (tmp_path / n).write_text("1" if on else "0"))
  monkeypatch.setattr(qb, "switch_enabled", lambda n, d: (tmp_path / n).read_text() == "1" if (tmp_path / n).exists() else d)
  assert qb.quiet_blip_enabled()
  qb.set_quiet_blip(False)
  assert not qb.quiet_blip_enabled()
