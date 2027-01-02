"""vf: the LAN datagrams / early warp switch (settings.lan_ahead): on unless set to 0."""
from jetlink.openpilot import settings


def test_on_without_a_file():
  assert settings.lan_ahead() is True


def test_off_only_for_zero(tmp_path):
  f = tmp_path / 'JetlinkLanAhead'
  for text, on in (('1', True), ('true\n', True), ('0', False), ('false', False), ('', True), ('yes', True)):
    f.write_text(text)
    assert settings.lan_ahead((f,)) is on, text


def test_first_readable_file_wins(tmp_path):
  a, b = tmp_path / 'a', tmp_path / 'b'
  b.write_text('0')
  assert settings.lan_ahead((a, b)) is False
  a.write_text('1')
  assert settings.lan_ahead((a, b)) is True


def test_the_fixture_keeps_it_off_the_machine():
  assert '/data/' not in str(settings.LAN_AHEAD_FILES[0])
