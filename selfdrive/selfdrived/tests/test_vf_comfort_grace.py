from cereal import car
from openpilot.selfdrive.selfdrived.vf_comfort_grace import ComfortTxGrace, GRACE_S

SM = car.CarParams.SafetyModel


class Clock:
  def __init__(self):
    self.t = 100.0

  def __call__(self):
    return self.t


def run(models, enabled=True, dt=0.1):
  """models: one safety model per 10 Hz pandaStates sample -> list of 'mismatch' as selfdrived decides it."""
  clk = Clock()
  g = ComfortTxGrace(enabled_fn=lambda: enabled, clock=clk)
  out = []
  for m in models:
    graced = g.tolerated(1, m)
    out.append(m not in (SM.silent, SM.noOutput) and not graced)
    clk.t += dt
  return out


def test_one_climate_send_is_not_a_mismatch():
  # pandad: silent, ~0.5 s allOutput, silent (route 00000126 17:17:58)
  assert not any(run([SM.silent] * 5 + [SM.allOutput] * 6 + [SM.silent] * 5))


def test_two_sends_back_to_back_restart_the_window():
  assert not any(run([SM.allOutput] * 6 + [SM.silent] + [SM.allOutput] * 6))


def test_stuck_on_alloutput_is_a_mismatch_after_grace():
  out = run([SM.allOutput] * 30)
  first = out.index(True)
  assert 0.9 <= first * 0.1 <= GRACE_S + 0.15
  assert all(out[first:])


def test_switch_off_keeps_the_original_check():
  assert all(run([SM.allOutput] * 6, enabled=False))


def test_other_modes_are_still_a_mismatch():
  assert all(run([SM.elm327] * 3 + [SM.vinfast] * 3))


def test_switch_read_error_is_off():
  clk = Clock()

  def boom():
    raise OSError
  g = ComfortTxGrace(enabled_fn=boom, clock=clk)
  assert not g.tolerated(1, SM.allOutput)


class PS:
  def __init__(self, model, lat=False):
    self.safetyModel = model
    self.controlsAllowedLateral = lat


def mads_counter(samples, n_sends_gap=5.0):
  """MADS' lateral_mismatch_counter as mads.data_sample counts it at 100 Hz, with excused(): samples is a list of
  red panda safety models at 10 Hz; the caller skips silent pandas, as mads.py does."""
  clk = Clock()
  g = ComfortTxGrace(enabled_fn=lambda: True, clock=clk)
  counter = 0
  for m in samples:
    for _ in range(10):
      pandas = [PS(SM.vinfast, True), PS(m)]
      if any(not p.controlsAllowedLateral for i, p in enumerate(pandas)
             if p.safetyModel not in (SM.silent, SM.noOutput) and not g.excused(i, p, 1)):
        counter += 1
      clk.t += 0.01
  return counter


def test_sends_in_a_row_do_not_build_the_mads_counter():
  # /comfort test, route 00000133 11:15:18-11:15:34 01/01/2027: a send every 5 s; the 4th reached 200 before
  one = [SM.silent] * 44 + [SM.allOutput] * 6
  assert mads_counter(one * 12) == 0


def test_the_main_panda_is_never_excused():
  g = ComfortTxGrace(enabled_fn=lambda: True, clock=Clock())
  assert not g.excused(0, PS(SM.allOutput), 1)
  assert g.excused(1, PS(SM.allOutput), 1)


def test_stuck_red_panda_still_counts_for_mads():
  assert mads_counter([SM.allOutput] * 30) >= 190
