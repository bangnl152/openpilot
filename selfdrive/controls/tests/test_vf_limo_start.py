"""Limo start: creep, then a gentle climb; ease the standstill hold off; no go-stop-go."""
from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.selfdrive.controls.lib import vf_limo_start as L
from openpilot.selfdrive.controls.lib.vf_limo_start import VfLimoRelease, VfLimoStart

STOP_ACCEL = -1.47
STOP_GAP = 5.5
NO_LEAD = SimpleNamespace(status=False, dRel=0.0, vLeadK=0.0)


def lead(d, v):
  return SimpleNamespace(status=True, dRel=d, vLeadK=v)


@pytest.fixture
def on(tmp_path, monkeypatch):
  monkeypatch.setattr(L, "STORE_DIRS", (tmp_path,))
  L.set_limo_start(True)
  return tmp_path


@pytest.fixture
def off(tmp_path, monkeypatch):
  monkeypatch.setattr(L, "STORE_DIRS", (tmp_path,))
  return tmp_path


def launch(s, plan, *, secs, v0=0.0, lead_fn=None, grade=0.0, should_stop=False, fcw=False, accel_v=True):
  """Stand 1 s, then roll: v follows the published accel. Returns [(t, v, out)]."""
  for _ in range(round(1.0 / DT_MDL)):
    s.update(0.0, v_ego=0.0, standstill=True, lead=NO_LEAD, should_stop=True, fcw=False,
             stop_gap=STOP_GAP, d_des=6.0, grade=grade)
  v, rows = max(v0, 0.05), []
  for i in range(round(secs / DT_MDL)):
    t = i * DT_MDL
    a = plan(t) if callable(plan) else plan
    ld = lead_fn(t, v) if lead_fn else NO_LEAD
    out = s.update(a, v_ego=v, standstill=False, lead=ld, should_stop=should_stop, fcw=fcw,
                   stop_gap=STOP_GAP, d_des=1.45 * v + 6.0, grade=grade)
    rows.append((t, v, out))
    if accel_v:
      v = max(v + out * DT_MDL, 0.05)
  return rows


def test_switch_default_off(off):
  assert not L.limo_start_enabled()
  s = VfLimoStart(DT_MDL)
  rows = launch(s, 0.9, secs=2.0)
  assert all(out == 0.9 for _, _, out in rows)


def test_switch_file(on):
  assert L.limo_start_enabled()
  L.set_limo_start(False)
  assert not L.limo_start_enabled()


def test_creeps_then_climbs_at_bounded_jerk(on):
  rows = launch(VfLimoStart(DT_MDL), 0.9, secs=5.0)
  creep = [out for t, v, out in rows if t < L.CREEP_S - DT_MDL and v < L.CREEP_END_V]
  assert creep and max(creep) <= L.CREEP_A + 1e-9
  outs = [out for _, _, out in rows]
  steps = [b - a for a, b in zip(outs, outs[1:], strict=False)]
  assert max(steps) <= L.RISE_JERK * DT_MDL + 1e-9
  assert max(outs) == pytest.approx(0.8, abs=0.02)   # the cap under 10 km/h, below the plan's 0.9


def test_never_more_than_the_plan(on):
  rows = launch(VfLimoStart(DT_MDL), lambda t: 0.1 if t < 1.0 else 0.4, secs=4.0)
  for t, _, out in rows:
    assert out <= (0.1 if t < 1.0 else 0.4) + 1e-9


def test_plan_step_up_is_ramped(on):
  # the logged 07:34:56 18/12 launch: the plan steps 0 -> 0.60
  rows = launch(VfLimoStart(DT_MDL), lambda t: 0.0 if t < 0.5 else 0.6, secs=3.0)
  outs = [out for _, _, out in rows]
  assert max(b - a for a, b in zip(outs, outs[1:], strict=False)) <= L.RISE_JERK * DT_MDL + 1e-9


def test_far_lead_skips_the_creep(on):
  rows = launch(VfLimoStart(DT_MDL), 1.5, secs=3.0, lead_fn=lambda t, v: lead(25.0, 4.0))
  assert rows[-1][2] > L.CREEP_A
  assert max(out for _, _, out in rows) <= L.CAP_FAR + 1e-9


def test_uphill_starts_higher_and_has_no_creep(on):
  rows = launch(VfLimoStart(DT_MDL), 0.9, secs=2.0, grade=0.05)
  assert rows[0][2] == pytest.approx(L.START_ACCEL + L.RISE_JERK * DT_MDL)
  assert rows[round(1.0 / DT_MDL)][2] > L.CREEP_A + 0.3


def test_no_brake_again_behind_a_lead_pulling_away(on):
  # 07:34:56 18/12: after the roll the plan went to -0.65 behind a lead crawling away
  rows = launch(VfLimoStart(DT_MDL), lambda t: 0.3 if t < 1.0 else -0.65, secs=3.0,
                lead_fn=lambda t, v: lead(8.0 + 0.5 * t, 0.8), accel_v=False)
  outs = [out for t, _, out in rows if t >= 1.0]
  assert min(outs) >= L.PUMP_FLOOR - 1e-9
  steps = [b - a for a, b in zip(outs, outs[1:], strict=False)]
  assert min(steps) >= -L.PUMP_JERK * DT_MDL - 1e-9


def test_brake_behind_a_stopped_lead_comes_on_gradually(on):
  # 07:34:56 18/12: the lead crawled a metre and stopped, the plan went to -0.65 in one step
  rows = launch(VfLimoStart(DT_MDL), lambda t: 0.3 if t < 1.0 else -0.65, secs=2.5, v0=0.9,
                lead_fn=lambda t, v: lead(8.0, 0.0), accel_v=False)
  outs = [out for t, _, out in rows if t >= 1.0]
  assert min(b - a for a, b in zip(outs, outs[1:], strict=False)) >= -L.PUMP_JERK * DT_MDL - 1e-9
  assert outs[-1] == pytest.approx(-0.65)   # the full brake still arrives, ~0.6 s later


@pytest.mark.parametrize("case", ["inside_gap", "urgent", "fcw", "should_stop", "closing"])
def test_safety_passes_the_brake(on, case):
  plan = -1.2 if case == "urgent" else -0.65
  ld = {"lead_stopped": lambda t, v: lead(8.0, 0.0), "inside_gap": lambda t, v: lead(STOP_GAP - 0.5, 0.8),
        "closing": lambda t, v: lead(6.0, 0.4)}.get(case, lambda t, v: lead(9.0, 0.8))
  rows = launch(VfLimoStart(DT_MDL), lambda t: 0.3 if t < 1.0 else plan, secs=2.0, v0=2.5, lead_fn=ld,
                fcw=case == "fcw", should_stop=case == "should_stop", accel_v=False)
  if case == "closing":   # 2.5 m/s at a 0.4 m/s lead 6 m out: TTC 2.9 s
    assert rows[-1][2] == pytest.approx(plan)
  else:
    assert all(out == pytest.approx(plan) for t, _, out in rows if t >= 1.0)


def test_window_ends(on):
  s = VfLimoStart(DT_MDL)
  rows = launch(s, 0.9, secs=L.END_S + 1.0, accel_v=False)
  assert rows[-1][2] == 0.9 and not s.active


def test_release_eases_the_hold(on):
  r = VfLimoRelease(DT_CTRL)
  out, outs = STOP_ACCEL, []
  for _ in range(round(1.0 / DT_CTRL)):
    r.poll()
    out = r.hold(out, should_stop=False, standstill=True, grade=0.0, stop_accel=STOP_ACCEL)
    outs.append(out)
  assert max(outs) <= L.RELEASE_A + 1e-9
  reach = next(i for i, o in enumerate(outs) if o >= L.RELEASE_A - 1e-9) * DT_CTRL
  assert 0.5 <= reach <= 0.7
  # the plan stops again: back to the hold, faster than stock 0.56 m/s³
  frames = 0
  while out > STOP_ACCEL and frames < 100:
    out = r.hold(out, should_stop=True, standstill=True, grade=0.0, stop_accel=STOP_ACCEL)
    frames += 1
  assert frames * DT_CTRL <= 0.5
  assert r.hold(out, should_stop=True, standstill=True, grade=0.0, stop_accel=STOP_ACCEL) is None


def test_release_keeps_a_creep_rolling(on):
  r = VfLimoRelease(DT_CTRL)
  out = STOP_ACCEL
  for _ in range(100):
    out = r.hold(out, should_stop=False, standstill=True, grade=0.0, stop_accel=STOP_ACCEL)
  # the car creeps off while longcontrol is still stopping: no brake back
  for _ in range(50):
    out = r.hold(out, should_stop=False, standstill=False, grade=0.0, stop_accel=STOP_ACCEL)
  assert out == pytest.approx(L.RELEASE_A)
  # the plan stops while rolling: the limo stop takes it
  assert r.hold(out, should_stop=True, standstill=False, grade=0.0, stop_accel=STOP_ACCEL) is None


def test_no_release_while_rolling_into_a_stop(on):
  r = VfLimoRelease(DT_CTRL)
  assert r.hold(-0.4, should_stop=False, standstill=False, grade=0.0, stop_accel=STOP_ACCEL) is None


@pytest.mark.parametrize("grade", [0.05, -0.05, None])
def test_no_release_on_a_hill_or_unknown_grade(on, grade):
  r = VfLimoRelease(DT_CTRL)
  assert r.hold(STOP_ACCEL, should_stop=False, standstill=True, grade=grade, stop_accel=STOP_ACCEL) is None
  assert r.start_accel(1.0, grade) == 1.0


def test_start_accel(off):
  r = VfLimoRelease(DT_CTRL)
  assert r.start_accel(1.0, 0.0) == 1.0           # off
  L.set_limo_start(True)
  r = VfLimoRelease(DT_CTRL)
  assert r.start_accel(1.0, 0.0) == L.START_ACCEL


def test_longcontrol(on):
  from cereal import car
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState
  CP = car.CarParams.new_message(brand="vinfast", startingState=True, startAccel=1.0, stopAccel=STOP_ACCEL,
                                 stoppingDecelRate=0.56, vEgoStarting=0.1, vEgoStopping=0.5)
  CP.longitudinalTuning.kpBP, CP.longitudinalTuning.kpV = [0.0], [0.0]
  CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV = [0.0], [0.0]
  CP_SP = SimpleNamespace(enableGasInterceptor=False)
  lc = LongControl(CP, CP_SP)
  lc.vf_pitch = 0.0
  CS = car.CarState.new_message(vEgo=0.0, aEgo=0.0, standstill=True, brakePressed=False)
  CS.cruiseState.standstill = True
  lim = (-3.5, 2.0)
  for _ in range(300):                     # stopped and holding
    lc.update(True, CS, 0.0, True, lim)
  assert lc.last_output_accel == pytest.approx(STOP_ACCEL)
  outs = [lc.update(True, CS, 0.3, False, lim) for _ in range(100)]   # the plan goes, the car still stands
  assert lc.long_control_state == LongCtrlState.stopping
  assert outs[-1] == pytest.approx(L.RELEASE_A)
  CS.cruiseState.standstill = False        # the car's ACC lets go: starting state asks START_ACCEL
  assert lc.update(True, CS, 0.3, False, lim) == pytest.approx(L.START_ACCEL)
  lc.vf_pitch = 0.06                       # on a hill: the stock hold stays
  lc2 = LongControl(CP, CP_SP)
  lc2.vf_pitch = 0.06
  CS.cruiseState.standstill = True
  for _ in range(300):
    lc2.update(True, CS, 0.0, True, lim)
  assert lc2.update(True, CS, 0.3, False, lim) == pytest.approx(STOP_ACCEL)


def _stand(s, a, *, should_stop=False, grade=0.0, fcw=False):
  return s.update(a, v_ego=0.0, standstill=True, lead=lead(5.5, 0.8), should_stop=should_stop, fcw=fcw,
                  stop_gap=STOP_GAP, d_des=6.0, grade=grade)


def test_standing_and_going_keeps_the_plan_to_the_creep(on):
  # 16:34:19 29/12: the plan stepped to +0.60 while the car still stood, and the packaged controller sent it
  s = VfLimoStart(DT_MDL)
  assert _stand(s, 0.60) == L.STAND_A
  assert _stand(s, 0.10) == 0.10                      # under the creep: as is
  assert _stand(s, -0.5) == -0.5                      # a brake: as is


@pytest.mark.parametrize("kw", [dict(should_stop=True), dict(grade=0.05), dict(grade=None), dict(fcw=True)])
def test_standing_cap_off(on, kw):
  assert _stand(VfLimoStart(DT_MDL), 0.60, **kw) == 0.60


def test_standing_cap_switch_off(off):
  assert _stand(VfLimoStart(DT_MDL), 0.60) == 0.60
