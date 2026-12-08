from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import vf_stop_follow as F
from openpilot.selfdrive.controls.lib.vf_stop_follow import VfStopFollow

ACT_TAU = 0.4
NONE = SimpleNamespace(status=False, dRel=0.0, yRel=0.0, vLeadK=0.0, vRel=0.0, radar=False, radarTrackId=-1,
                       modelProb=0.0)


def _lead(d, v=0.0, y=0.0, track=1, radar=True, prob=1.0, v_ego=0.0):
  return SimpleNamespace(status=True, dRel=d, yRel=y, vLeadK=v, vRel=v - v_ego, radar=radar, radarTrackId=track,
                         modelProb=prob)


def _step(f, lead, *, v_ego=0.0, standstill=None, stop=True, accel=0.05, lead_two=None, long_active=True):
  return f.update(long_active=long_active, standstill=v_ego < 0.01 if standstill is None else standstill,
                  v_ego=v_ego, lead=lead, lead_two=lead_two, model_should_stop=stop, model_accel=accel, personality=1)


def _sit(f, d=3.0, secs=1.0, **kw):
  for _ in range(round(secs / DT_MDL)):
    _step(f, _lead(d, **kw))


def _roll_off(f, d0=3.0, v=0.8, secs=2.0, **kw):
  """The lead rolls off at v from d0; returns the range at which the follow started, or None."""
  d = d0
  for _ in range(round(secs / DT_MDL)):
    d += v * DT_MDL
    if _step(f, _lead(d, v, **kw)):
      return d
  return None


def test_starts_once_the_lead_has_opened_and_keeps_opening():
  f = VfStopFollow(DT_MDL)
  _sit(f)
  d = _roll_off(f)
  assert d is not None and d - 3.0 >= F.OPEN_M
  # Still inside the creep gap: no push yet, but the stop is dropped.
  assert f.weight == 1.0 and f.accel >= 0.0


@pytest.mark.parametrize("v,go", [(F.START_VLEAD - 0.01, False), (F.START_VLEAD, True), (F.START_VLEAD + 0.01, True)])
def test_start_vlead_boundary(v, go):
  f = VfStopFollow(DT_MDL)
  _sit(f)
  d, started = 3.0, False
  for _ in range(round(3.0 / DT_MDL)):
    d += 0.8 * DT_MDL
    started = _step(f, _lead(d, v)) or started
  assert started is go


@pytest.mark.parametrize("opened,go", [(F.OPEN_M - 0.02, False), (F.OPEN_M + 0.02, True)])
def test_open_boundary(opened, go):
  f = VfStopFollow(DT_MDL)
  _sit(f)
  d, started = 3.0, False
  n = round(F.WINDOW_S / DT_MDL) + 2
  for k in range(n):
    d = 3.0 + opened * (k + 1) / n
    started = _step(f, _lead(d, 0.8)) or started
  for _ in range(round(F.HOLD_S / DT_MDL) + 1):
    started = _step(f, _lead(d + 0.06, 0.8)) or started
    d += 0.06
  assert started is go or (not go and d - 3.0 >= F.OPEN_M)


def test_range_drift_on_a_stopped_car_does_not_start():
  f = VfStopFollow(DT_MDL)
  _sit(f, d=7.0)
  d, started = 7.0, False
  for _ in range(round(3.0 / DT_MDL)):
    d += 0.4 * DT_MDL
    started = _step(f, _lead(d, 0.0)) or started
  assert not started


SEG5_I10 = [(2.10, 0.0, 3), (2.47, 0.0, 1), (2.47, 2.02, 1), (2.33, -0.01, 2), (2.55, -0.01, 1), (2.55, 1.06, 1),
            (2.58, 0.84, 1), (2.58, 0.50, 1), (3.53, -0.82, 1), (3.53, -0.75, 1), (3.75, -0.67, 1), (3.75, -0.59, 1),
            (3.55, 1.85, 1), (3.55, 1.11, 15)]


def test_a_range_step_then_a_held_reading_does_not_start():
  """683068420a0d15ba 00000060 312.1-313.6 s at 20 Hz: the FCAM track on a parked i10."""
  f = VfStopFollow(DT_MDL)
  started = False
  for d, v, n in SEG5_I10:
    for _ in range(n):
      started = _step(f, _lead(d, v, y=-0.90, track=136)) or started
  assert not started
  for d in (4.78, 5.15, 5.68, 6.35, 6.75, 7.40, 8.30, 9.27, 10.18):
    for _ in range(3):
      started = _step(f, _lead(d, 3.0, y=0.83, track=138)) or started
  assert not started


@pytest.mark.parametrize("dy,go", [(F.SWAP_LAT - 0.05, True), (F.SWAP_LAT + 0.05, False)])
def test_a_farther_car_beside_the_closest_one_does_not_start(dy, go):
  f = VfStopFollow(DT_MDL)
  # seen under MEMORY_MIN_S: the closest object of the stop, but not kept as a still obstacle
  _sit(f, d=2.5, y=-0.9, track=136, secs=F.MEMORY_MIN_S - 0.1)
  started = _roll_off(f, d0=5.0, v=1.0, y=-0.9 + dy, track=138) is not None
  assert started is go


class Car:
  """Ego on the follow's accel through a first-order actuator, behind a scripted lead."""

  def __init__(self, f, lead_pos, lead_v, stop=True):
    self.f, self.s, self.v, self.a = f, 0.0, 0.0, 0.0
    self.lead_pos, self.lead_v, self.stop = lead_pos, lead_v, stop
    self.log = []

  def step(self, t, model_accel=0.05, extra=None):
    d = self.lead_pos(t) - self.s
    lead = _lead(d, self.lead_v(t), v_ego=self.v)
    on = _step(self.f, lead, v_ego=self.v, stop=self.stop, accel=model_accel, lead_two=extra)
    cmd = self.f.accel if (on or self.f.weight > 0.0) else (-1.4 if self.v < 0.01 else -1.0)
    self.a += (cmd - self.a) * DT_MDL / ACT_TAU
    self.v = max(0.0, self.v + self.a * DT_MDL)
    self.s += self.v * DT_MDL
    self.log.append((t, on, d, self.v, cmd))
    return on


def _moto_crawls_then_stops(t):
  """2928-2938 s: 2.8 m ahead, crawls at 0.8 m/s for 4 s, stops 3.2 m on."""
  return 2.8 + 0.8 * min(max(t - 1.0, 0.0), 4.0)


def _moto_v(t):
  return 0.8 if 1.0 < t < 5.0 else 0.0


def test_follows_a_moto_that_crawls_and_stops_without_overrunning_it():
  f = VfStopFollow(DT_MDL)
  car = Car(f, _moto_crawls_then_stops, _moto_v)
  for k in range(round(12.0 / DT_MDL)):
    car.step(k * DT_MDL)
  moved = [x for x in car.log if x[3] > 0.1]
  assert moved, "never went"
  assert moved[0][0] < 1.0 + 2.5
  assert max(x[3] for x in car.log) <= F.V_MAX + 0.05
  assert min(x[2] for x in car.log if x[0] >= moved[0][0]) >= F.GAP_M[1] - F.HARD_MARGIN_M
  assert max(x[4] for x in car.log) <= F.ACCEL_MAX + 1e-9


def test_a_dropped_still_object_bounds_the_crawl():
  """2928-2938 s: the FCAM dropped a moto standing at 3.9 m, yRel -0.87, while the car ahead crept on."""
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 2.8 + 1.0 * max(t - 1.0, 0.0), lambda t: 1.0 if t > 1.0 else 0.0)
  moto = _lead(3.9, 0.0, y=-0.87, track=1454)
  for k in range(round(12.0 / DT_MDL)):
    t = k * DT_MDL
    seen = SimpleNamespace(**{**moto.__dict__, "dRel": 3.9 - car.s}) if t < 0.8 else None
    car.step(t, extra=seen)
  assert car.s <= 3.9 - (F.GAP_M[1] - F.HARD_MARGIN_M) + 0.3


def test_a_moved_off_object_is_not_kept():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 2.8 + 1.0 * max(t - 1.0, 0.0), lambda t: 1.0 if t > 1.0 else 0.0)
  for k in range(round(12.0 / DT_MDL)):
    t = k * DT_MDL
    other = _lead(3.9 + 1.0 * max(t - 0.2, 0.0) - car.s, 1.0, y=-0.87, track=1454) if t < 0.8 else None
    car.step(t, extra=other)
  assert car.s > 3.0


def test_model_brake_while_rolling_hands_back_at_once():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 3.0 + 1.5 * max(t - 1.0, 0.0), lambda t: 1.5 if t > 1.0 else 0.0)
  k = 0
  while not (f.active and car.v > 0.3) and k < 200:
    car.step(k * DT_MDL)
    k += 1
  assert f.active
  assert not car.step(k * DT_MDL, model_accel=F.MODEL_BRAKE - 0.01)
  assert f.weight == 0.0


def test_model_brake_boundary_keeps_following():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 3.0 + 1.5 * max(t - 1.0, 0.0), lambda t: 1.5 if t > 1.0 else 0.0)
  k = 0
  while not (f.active and car.v > 0.3) and k < 200:
    car.step(k * DT_MDL)
    k += 1
  assert car.step(k * DT_MDL, model_accel=F.MODEL_BRAKE)


def test_hands_back_with_a_crossfade_once_the_model_agrees_and_the_gap_is_long():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 3.0 + 3.0 * max(t - 1.0, 0.0), lambda t: 3.0 if t > 1.0 else 0.0)
  for k in range(round(3.0 / DT_MDL)):
    car.step(k * DT_MDL)
  assert f.active
  car.stop = False
  t = 3.0
  while f.active and t < 12.0:
    car.step(t, model_accel=0.3)
    t += DT_MDL
  assert not f.active
  assert car.log[-1][2] >= F.MPC_GAP_M
  car.step(t, model_accel=0.3)
  assert 0.0 < f.weight < 1.0


def test_never_pushes_while_the_lead_is_missing():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 3.0 + 1.0 * max(t - 1.0, 0.0), lambda t: 1.0 if t > 1.0 else 0.0)
  k = 0
  while not f.active and k < 200:
    car.step(k * DT_MDL)
    k += 1
  for _ in range(round(F.LOST_S / DT_MDL) - 1):
    assert _step(f, NONE, v_ego=car.v)
    assert f.accel <= 0.0
  assert not _step(f, NONE, v_ego=car.v)


def test_brakes_for_a_vision_only_object_cut_in_close():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 3.0 + 1.0 * max(t - 1.0, 0.0), lambda t: 1.0 if t > 1.0 else 0.0)
  k = 0
  while not (f.active and car.v > 0.3) and k < 300:
    car.step(k * DT_MDL)
    k += 1
  assert _step(f, _lead(2.0, 0.0, radar=False, track=-1), v_ego=car.v)
  assert f.accel == F.BRAKE_HARD


def test_a_farther_object_after_the_followed_one_hands_back():
  f = VfStopFollow(DT_MDL)
  _sit(f)
  d = _roll_off(f)
  assert d is not None
  assert not _step(f, _lead(d + 5.0, 0.0, track=9))


def test_off_without_long():
  f = VfStopFollow(DT_MDL)
  _sit(f)
  assert _roll_off(f) is not None
  assert not _step(f, _lead(4.0, 0.8), long_active=False)
  assert f.weight == 0.0


def test_platforms():
  assert F.VF6_FOLLOW == {"VINFAST_VF6", "VINFAST_VF7_PLUS", "VINFAST_VF8_PLUS"}
  assert F.MRR_FOLLOW == {"VINFAST_VF8", "VINFAST_VF8_ECO", "VINFAST_VF9"}
  assert F.FOLLOW_FINGERPRINTS == F.VF6_FOLLOW | F.MRR_FOLLOW


def test_a_lead_that_stops_from_a_crawl_is_not_closed_inside_the_gap():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 2.8 + 1.5 * min(max(t - 1.0, 0.0), 4.0), lambda t: 1.5 if 1.0 < t < 5.0 else 0.0)
  for k in range(round(14.0 / DT_MDL)):
    car.step(k * DT_MDL)
  assert min(x[2] for x in car.log if x[3] > 0.1) >= F.GAP_M[1]


def test_a_range_step_with_a_positive_speed_waits_past_the_step():
  f = VfStopFollow(DT_MDL)
  _sit(f, d=2.1)
  d = 3.05
  fresh = round(F.FRESH_S / DT_MDL)
  hold = round(F.HOLD_S / DT_MDL)
  starts = []
  for k in range(30):
    if _step(f, _lead(d, 1.2)):
      starts.append(k)
    d += 0.06
  assert starts and starts[0] >= fresh + hold - 1


def test_the_model_agreeing_does_not_hand_back_inside_the_mpc_gap():
  f = VfStopFollow(DT_MDL)
  car = Car(f, lambda t: 3.0 + 0.8 * min(max(t - 1.0, 0.0), 2.5), lambda t: 0.8 if 1.0 < t < 3.5 else 0.0)
  for k in range(round(4.0 / DT_MDL)):
    car.step(k * DT_MDL)
  assert f.active
  car.stop = False
  for k in range(round(2 * F.MODEL_AGREE_S / DT_MDL)):
    assert car.step(4.0 + k * DT_MDL, model_accel=0.3)
  assert car.log[-1][2] < F.MPC_GAP_M


def test_a_passing_moto_is_not_the_closest_object():
  """00000060 2921.9 s: a moto passing at 3.4 m doing 3.9 m/s, then the car at 4.9 m, yRel +0.60, moves off."""
  f = VfStopFollow(DT_MDL)
  for _ in range(3):
    _step(f, _lead(3.4, 3.9, y=-0.92, track=1452))
  _sit(f, d=4.9, y=0.60, track=1453)
  assert _roll_off(f, d0=4.9, v=0.8, y=0.60, track=1453) is not None


def test_a_moto_seen_riding_off_is_not_the_closest_object():
  f = VfStopFollow(DT_MDL)
  _step(f, _lead(3.38, 0.0, y=-0.92, track=1452))
  d = 3.38
  for _ in range(8):
    d += 0.15
    _step(f, _lead(d, 3.9, y=-0.92, track=1452))
  _sit(f, d=4.95, y=0.60, track=1453)
  assert _roll_off(f, d0=4.95, v=0.8, y=0.60, track=1453) is not None



def _step_fp(f, lead, *, v_ego=0.0, stop=True, accel=0.05, personality=1, mpc_gap=None):
  return f.update(long_active=True, standstill=v_ego < 0.01, v_ego=v_ego, lead=lead, model_should_stop=stop,
                  model_accel=accel, personality=personality, mpc_gap=mpc_gap)


@pytest.mark.parametrize("fp,gaps", [("VINFAST_VF6", F.GAP_M), ("VINFAST_VF8", F.MRR_GAP_M),
                                     ("VINFAST_VF8_ECO", F.MRR_GAP_M), ("VINFAST_VF9", F.MRR_GAP_M),
                                     ("VINFAST_VF7_PLUS", F.GAP_M), ("VINFAST_VF8_PLUS", F.GAP_M)])
@pytest.mark.parametrize("personality", [0, 1, 2])
def test_the_crawl_stops_short_of_the_platform_gap(fp, gaps, personality):
  f = VfStopFollow(DT_MDL, fp)
  gap = gaps[personality]
  # at rest, a still lead just inside / outside gap + STOP_GAP_M
  assert f._crawl(0.0, _lead(gap + F.STOP_GAP_M - 0.05), personality) == 0.0
  assert f._crawl(0.0, _lead(gap + F.STOP_GAP_M + 0.3), personality) > 0.0


@pytest.mark.parametrize("d,brakes", [(F.MRR_VISION_MIN_M - 0.05, False), (F.MRR_VISION_MIN_M + 0.05, True)])
def test_mrr_vision_under_the_ghost_floor_is_the_hood(d, brakes):
  f = VfStopFollow(DT_MDL, "VINFAST_VF9")
  assert (f._crawl(1.0, _lead(d, 0.0, radar=False, track=-1), 1) < 0.0) is brakes


def test_vf6_vision_close_in_still_brakes():
  f = VfStopFollow(DT_MDL, "VINFAST_VF6")
  assert f._crawl(1.0, _lead(2.0, 0.0, radar=False, track=-1), 1) == F.BRAKE_HARD


@pytest.mark.parametrize("mpc_gap", [6.0, 7.0, 8.0])
def test_hands_back_only_past_the_gap_the_mpc_keeps(mpc_gap):
  f = VfStopFollow(DT_MDL, "VINFAST_VF9")
  for _ in range(20):
    _step_fp(f, _lead(6.0), mpc_gap=mpc_gap)
  d = 6.0
  while not f.active:
    d += 0.05
    _step_fp(f, _lead(d, 1.0), mpc_gap=mpc_gap)
  for _ in range(round(2 * F.MODEL_AGREE_S / DT_MDL)):
    _step_fp(f, _lead(mpc_gap - 0.1, 1.0, v_ego=0.0), stop=False, accel=0.3, mpc_gap=mpc_gap)
  assert f.active
  for _ in range(round(2 * F.MODEL_AGREE_S / DT_MDL)):
    _step_fp(f, _lead(mpc_gap + 0.1, 1.0), stop=False, accel=0.3, mpc_gap=mpc_gap)
  assert not f.active


def test_mrr_follows_a_car_that_rolls_off_and_stops_at_its_gap():
  f = VfStopFollow(DT_MDL, "VINFAST_VF9")
  car = Car(f, lambda t: 6.5 + 1.2 * min(max(t - 1.0, 0.0), 5.0), lambda t: 1.2 if 1.0 < t < 6.0 else 0.0)
  for k in range(round(16.0 / DT_MDL)):
    car.step(k * DT_MDL)
  moved = [x for x in car.log if x[3] > 0.1]
  assert moved and moved[0][0] < 1.0 + 3.0
  assert min(x[2] for x in car.log if x[0] >= moved[0][0]) >= F.MRR_GAP_M[1]
  assert max(x[3] for x in car.log) <= F.V_MAX + 0.05


def test_mrr_waits_for_room_before_it_drops_the_stop():
  """3cc56ba1a9bc3be2 0000005b/7 429 s: a moto moving off 4.8-6 m out, inside the VF9's 6.5 m gap."""
  f = VfStopFollow(DT_MDL, "VINFAST_VF9")
  for _ in range(20):
    _step_fp(f, _lead(4.0))
  d, on_at = 4.0, None
  for _ in range(round(6.0 / DT_MDL)):
    d += 0.6 * DT_MDL
    if _step_fp(f, _lead(d, 0.6)) and on_at is None:
      on_at = d
  assert on_at is not None
  gap = F.MRR_GAP_M[1] + F.STOP_GAP_M
  assert on_at >= gap - 0.6 ** 2 / (2 * F.DECEL) - 0.05


@pytest.mark.parametrize("fp,d_start", [
  ("VINFAST_VF6", 3.85),
  ("VINFAST_VF7_PLUS", 3.85),
  ("VINFAST_VF8_PLUS", 3.85),
  ("VINFAST_VF8", 6.35),
  ("VINFAST_VF8_ECO", 6.35),
  ("VINFAST_VF9", 6.35),
])
def test_hard_brake_is_not_released_into_weaker_model_brake(fp, d_start):
  """36ee93bfc09fde71 000000f2 seg 27 @ 1638.0 s: when VfStopFollow is braking at BRAKE_HARD (-1.5)
  inside gap - HARD_MARGIN_M, a lighter model brake (-0.52 < MODEL_BRAKE) must not cancel it."""
  f = VfStopFollow(DT_MDL, fp)
  for _ in range(10):
    _step_fp(f, _lead(d_start, 0.0))
  d = d_start
  for _ in range(20):
    d += 0.05
    if _step_fp(f, _lead(d, 0.8)):
      break
  assert f.active
  # Car rolls into d < gap - HARD_MARGIN_M behind a now-stopped lead: crawl asks BRAKE_HARD (-1.5).
  v_ego = 1.05
  d_close = (F.MRR_GAP_M[1] if fp in F.MRR_FOLLOW else F.GAP_M[1]) - 0.2
  assert _step_fp(f, _lead(d_close, 0.0, v_ego=v_ego), v_ego=v_ego, stop=False, accel=-0.45)
  assert f.accel == pytest.approx(F.BRAKE_HARD)
  # Model now crosses MODEL_BRAKE (-0.52) — still much weaker than -1.5: must NOT drop to -0.52!
  assert _step_fp(f, _lead(d_close, 0.0, v_ego=v_ego), v_ego=v_ego, stop=False, accel=-0.52)
  assert f.accel == pytest.approx(F.BRAKE_HARD)
  # Model braking at least as hard (-1.6 <= -1.5) still hands back immediately.
  assert not _step_fp(f, _lead(d_close, 0.0, v_ego=v_ego), v_ego=v_ego, stop=False, accel=-1.60)
  assert f.weight == 0.0


@pytest.mark.parametrize("fp,d_start", [
  ("VINFAST_VF6", 3.85),
  ("VINFAST_VF8", 6.35),
  ("VINFAST_VF8_ECO", 6.35),
  ("VINFAST_VF9", 6.35),
])
def test_releases_at_standstill_when_lead_nudges_and_stops_again(fp, d_start):
  """36ee93bfc09fde71 000000f2 seg 27 @ 1636.6-1637.0 s: if the lead nudges ~0.5 m and stops
  before ego ever moves, VfStopFollow must release shouldStop back to True."""
  f = VfStopFollow(DT_MDL, fp)
  for _ in range(10):
    _step_fp(f, _lead(d_start, 0.0))
  d = d_start
  for _ in range(25):
    d += 0.04
    if _step_fp(f, _lead(d, 0.7)):
      break
  assert f.active
  # Lead stops right at/inside gap + STOP_GAP_M while ego is still at standstill.
  d_stop = (F.MRR_GAP_M[1] if fp in F.MRR_FOLLOW else F.GAP_M[1]) + 0.3
  for _ in range(round(F.HOLD_S / DT_MDL) + 2):
    _step_fp(f, _lead(d_stop, 0.0), v_ego=0.0)
  assert not f.active
  assert f.weight == 0.0

