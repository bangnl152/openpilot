"""Per-track VF8/VF9 MRR false-slowdown guard tests (vf-dev-c4).

Verifies both classes of MRR phantom hard-braking seen on 28-29 Nov 2026:
1) Frozen/contradicting Doppler on a passing moto (00000050 seg 2 track 358:
   vRel stuck at -6.3 m/s while dRel opened 4.7 -> 14.5 m).
2) Same-track impossible slowdown across a short vision gap (00000050 seg 1
   track 283: 51 -> 4.2 km/h in 0.26 s).

And proves the guard NEVER masks a real lead:
- Switching track id to a real slower cut-in or revealed stopped car publishes immediately.
- A genuinely closing object keeps its measured closing rate (and FCW if closing hard).
- Dead track ids are pruned by LeadGuards.clip().
"""
from collections import deque
import sys
import types

import pytest


def _native_extensions_import() -> bool:
  try:
    import msgq.ipc_pyx  # noqa: F401
    import openpilot.common.params_pyx  # noqa: F401
  except ImportError:
    return False
  return True


if not _native_extensions_import():
  class _Sock:
    def __init__(self, *args, **kwargs):
      pass

  class _IpcError(Exception):
    pass

  _ipc = types.ModuleType("msgq.ipc_pyx")
  _ipc.Context = _Sock
  _ipc.Poller = _Sock
  _ipc.SubSocket = _Sock
  _ipc.PubSocket = _Sock
  _ipc.SocketEventHandle = _Sock
  _ipc.MultiplePublishersError = _IpcError
  _ipc.IpcError = _IpcError
  _ipc.toggle_fake_events = lambda *args, **kwargs: None
  _ipc.set_fake_prefix = lambda *args, **kwargs: None
  _ipc.get_fake_prefix = lambda *args, **kwargs: ""
  _ipc.delete_fake_prefix = lambda *args, **kwargs: None
  _ipc.wait_for_one_event = lambda *args, **kwargs: None
  sys.modules["msgq.ipc_pyx"] = _ipc

  class _Flag:
    ALL = 0

  class _Type:
    pass

  class _Unknown(Exception):
    pass

  class _Params:
    pass

  _pyx = types.ModuleType("openpilot.common.params_pyx")
  _pyx.Params = _Params
  _pyx.ParamKeyFlag = _Flag
  _pyx.ParamKeyType = _Type
  _pyx.UnknownKeyName = _Unknown
  sys.modules["openpilot.common.params_pyx"] = _pyx

from openpilot.selfdrive.controls import radard


class _Track:
  def __init__(self, meas_range=(), meas_kin=()):
    self._meas_range = deque(meas_range, maxlen=radard._TRACK_HIST_MAX)
    self._meas_kin = deque(meas_kin, maxlen=radard._TRACK_HIST_MAX)
    self.measured = True


def _lead(v_lead: float, v_ego: float, tid: int, d_rel: float = 10.0,
          a_lead: float = -3.0, fcw: bool = True) -> dict:
  return {
    "status": True,
    "radar": True,
    "radarTrackId": tid,
    "dRel": d_rel,
    "yRel": 0.0,
    "vRel": v_lead - v_ego,
    "vLead": v_lead,
    "vLeadK": v_lead,
    "aLeadK": a_lead,
    "fcw": fcw,
    "modelProb": 0.97,
  }


@pytest.fixture(autouse=True)
def _vf8_eco_mrr(monkeypatch):
  monkeypatch.setattr(radard, "_infocan_platform", False)
  monkeypatch.setattr(radard, "_mrr_fp", "VINFAST_VF8_ECO")


def test_vf8_eco_is_included_in_mrr_guards():
  from opendbc.car.vinfast.values import CAR, MRR_HALF_WIDTH, MRR_WIDTH_M, mrr_half_width
  from opendbc.car.vinfast.fingerprints import FINGERPRINTS, FW_VERSIONS
  from opendbc.car.vinfast import carcontroller
  from openpilot.selfdrive.controls.lib import vf_stop_follow
  from openpilot.selfdrive.controls.lib import radar_path_nudge

  assert "VINFAST_VF8_ECO" in radard.DOPPLER_GUARD_FINGERPRINTS
  assert "VINFAST_VF8_ECO" in radard.VRU_SAME_OBJECT_RATIO
  assert CAR.VINFAST_VF8_ECO in FINGERPRINTS
  assert CAR.VINFAST_VF8_ECO in FW_VERSIONS
  assert MRR_WIDTH_M["VINFAST_VF8_ECO"] == MRR_WIDTH_M["VINFAST_VF8"]
  assert mrr_half_width("VINFAST_VF8_ECO") == MRR_HALF_WIDTH["VINFAST_VF8"]
  assert "VINFAST_VF8_ECO" in vf_stop_follow.MRR_FOLLOW
  assert "VINFAST_VF8_ECO" in vf_stop_follow.FOLLOW_FINGERPRINTS
  assert "VINFAST_VF8_ECO" in radar_path_nudge.W_HALF
  assert "VINFAST_VF8_ECO" in carcontroller.CREEP_FINGERPRINTS
  assert carcontroller.CREEP_GAP_OFFSET_M["VINFAST_VF8_ECO"] == 1.0
  assert "VINFAST_VF8_ECO" in carcontroller.RESUME_FINGERPRINTS
  assert "VINFAST_VF8_ECO" in carcontroller.STOP_FOLLOW_FINGERPRINTS


def test_track_358_frozen_doppler_caught_from_frame_1_and_opening():
  v_ego = 22.8 / 3.6
  guards = radard.LeadGuards()
  kin_first = [
    (160.79, 7.3, -6.10),
    (160.95, 5.8, -6.10),
    (161.17, 4.7, -6.30),
    (161.23, 6.7, -6.40),
  ]
  tr = _Track(meas_range=[(t, d) for t, d, _ in kin_first], meas_kin=kin_first)
  out = guards._reject_false_mrr_slowdown(_lead(2.4 / 3.6, v_ego, tid=358, d_rel=6.7), tr, 0, v_ego, 161.24)
  assert out["vLeadK"] * 3.6 > 15.0
  assert out["aLeadK"] == 0.0
  assert out["fcw"] is False

  kin_open = [
    (162.04, 8.4, -6.30),
    (162.26, 9.0, -6.30),
    (162.49, 10.0, -6.30),
  ]
  tr_open = _Track(meas_range=[(t, d) for t, d, _ in kin_open], meas_kin=kin_open)
  lead = _lead(v_ego - 2.5, v_ego, tid=358, d_rel=10.0, a_lead=-0.8)
  out2 = guards._reject_false_mrr_slowdown(lead, tr_open, 0, v_ego, 162.50)
  assert out2["vLeadK"] > v_ego
  assert out2["aLeadK"] == 0.0
  assert out2["fcw"] is False


def test_real_slower_cutin_or_stopped_car_is_never_masked():
  v_ego = 14.0
  guards = radard.LeadGuards()

  tr_fast = _Track()
  guards._reject_false_mrr_slowdown(_lead(14.5, v_ego, tid=327, d_rel=12.0, a_lead=0.0, fcw=False), tr_fast, 0, v_ego, 100.00)

  kin_slow = [
    (99.65, 10.0, -6.8),
    (99.85, 8.6, -6.8),
    (100.05, 7.3, -6.8),
  ]
  tr_slow = _Track(meas_range=[(t, d) for t, d, _ in kin_slow], meas_kin=kin_slow)
  out_cutin = guards._reject_false_mrr_slowdown(_lead(7.2, v_ego, tid=332, d_rel=7.3), tr_slow, 0, v_ego, 100.05)
  assert out_cutin["vLeadK"] == pytest.approx(7.2)
  assert out_cutin["aLeadK"] == pytest.approx(-3.0)
  assert out_cutin["fcw"] is True

  kin_stop = [
    (99.70, 24.0, -14.0),
    (99.90, 21.2, -14.0),
    (100.10, 18.4, -14.0),
  ]
  tr_stop = _Track(meas_range=[(t, d) for t, d, _ in kin_stop], meas_kin=kin_stop)
  out_stop = guards._reject_false_mrr_slowdown(_lead(0.0, v_ego, tid=501, d_rel=18.4), tr_stop, 0, v_ego, 100.10)
  assert out_stop["vLeadK"] == pytest.approx(0.0)
  assert out_stop["fcw"] is True


def test_same_track_vision_gap_on_segment_1_holds_only_that_track():
  v_ego = 12.6
  guards = radard.LeadGuards()

  tr283 = _Track()
  guards._reject_false_mrr_slowdown(_lead(51.1 / 3.6, v_ego, tid=283, d_rel=9.8, a_lead=0.0, fcw=False), tr283, 0, v_ego, 103.27)

  tr283_bad = _Track(
    meas_range=[(103.10, 9.8), (103.25, 10.1), (103.30, 8.2), (103.53, 7.7)],
    meas_kin=[(103.10, 9.8, 1.5), (103.25, 10.1, 1.5), (103.30, 8.2, -11.0), (103.53, 7.7, -11.0)],
  )
  out = guards._reject_false_mrr_slowdown(_lead(4.2 / 3.6, v_ego, tid=283, d_rel=7.7), tr283_bad, 0, v_ego, 103.53)
  assert out["vLeadK"] == pytest.approx(51.1 / 3.6)
  assert out["aLeadK"] == 0.0
  assert out["fcw"] is False

  out_other = guards._reject_false_mrr_slowdown(_lead(2.0, v_ego, tid=287, d_rel=15.0), _Track(), 0, v_ego, 103.58)
  assert out_other["vLeadK"] == pytest.approx(2.0)
  assert out_other["fcw"] is True


def test_quantized_real_closing_releases_hold_but_teleport_does_not():
  v_ego = 10.0
  tr_quant = _Track(meas_range=[
    (10.00, 12.0), (10.05, 12.0), (10.10, 11.8), (10.15, 11.6),
    (10.20, 11.4), (10.25, 11.2), (10.30, 11.0), (10.35, 10.8),
    (10.40, 10.6), (10.45, 10.4),
  ])
  assert radard.range_confirms_slow_close(tr_quant, v_lead=6.5, v_ego=v_ego) is True

  tr_jump = _Track(meas_range=[
    (10.00, 10.1), (10.05, 8.2), (10.15, 8.1), (10.30, 7.9), (10.45, 7.7),
  ])
  assert radard.range_confirms_slow_close(tr_jump, v_lead=1.2, v_ego=12.6) is False


def test_real_brake_is_published_immediately():
  v_ego = 14.0
  guards = radard.LeadGuards()
  tr = _Track()
  guards._reject_false_mrr_slowdown(_lead(13.0, v_ego, tid=10, d_rel=20.0, a_lead=0.0, fcw=False), tr, 0, v_ego, 10.00)
  out = guards._reject_false_mrr_slowdown(_lead(11.5, v_ego, tid=10, d_rel=19.8, a_lead=-6.0, fcw=False), tr, 0, v_ego, 10.25)
  assert out["vLeadK"] == pytest.approx(11.5)
  assert out["aLeadK"] == pytest.approx(-6.0)


def test_genuinely_closing_object_keeps_closing_rate_and_fcw():
  v_ego = 15.0
  guards = radard.LeadGuards()
  kin = [
    (20.00, 12.0, -9.0),
    (20.15, 11.5, -9.0),
    (20.35, 10.8, -9.0),
  ]
  tr = _Track(meas_range=[(t, d) for t, d, _ in kin], meas_kin=kin)
  out = guards._reject_false_mrr_slowdown(_lead(6.0, v_ego, tid=99, d_rel=10.8, a_lead=-2.5, fcw=True), tr, 0, v_ego, 20.35)
  assert out["vRel"] == pytest.approx((10.8 - 12.0) / 0.35, abs=0.05)
  assert out["aLeadK"] == pytest.approx(-2.5)
  assert out["fcw"] is True


def test_clip_prunes_dead_track_ids():
  guards = radard.LeadGuards()
  guards.sane_vlead[1] = (10.0, 12.0)
  guards.sane_vlead[2] = (10.0, 12.0)
  guards.false_slow[1] = (10.0, 12.0)
  guards.false_slow[2] = (10.0, 12.0)
  guards.clip(live_ids={2}, now=10.1)
  assert set(guards.sane_vlead) == {2}
  assert set(guards.false_slow) == {2}
  guards.clip(live_ids={2}, now=12.0)
  assert guards.false_slow == {}


def test_guard_measured_closing_respects_false_slow_and_keeps_real_stopped_car():
  # Real stopped car: Doppler matches range closing -> guard_measured_closing enforces ceiling
  v_ego = 8.0
  kin_real = [
    (10.00, 12.0, -8.0),
    (10.15, 10.8, -8.0),
    (10.30, 9.6, -8.0),
    (10.45, 8.4, -8.0),
  ]
  tr_real = _Track(meas_range=[(t, d) for t, d, _ in kin_real], meas_kin=kin_real)
  tr_real.dRel = 8.4
  tr_real.yRel = 0.0
  tr_real.aLeadK = -2.5
  tr_real.identifier = 50
  softened = _lead(5.5, v_ego, tid=50, d_rel=8.4, a_lead=-0.8, fcw=False)
  out_real = radard.guard_measured_closing(softened, tr_real, None, v_ego, v_ego)
  assert out_real["vRel"] < -7.0
  assert out_real["aLeadK"] == pytest.approx(-2.5)

  # Frozen Doppler ghost (range contradicts Doppler): guard_measured_closing must NOT re-inject aLeadK
  kin_ghost = [
    (160.79, 7.3, -6.10),
    (160.95, 5.8, -6.10),
    (161.17, 4.7, -6.30),
    (161.23, 6.7, -6.40),
  ]
  tr_ghost = _Track(meas_range=[(t, d) for t, d, _ in kin_ghost], meas_kin=kin_ghost)
  tr_ghost.dRel = 5.0
  tr_ghost.yRel = 0.0
  tr_ghost.aLeadK = -3.5
  tr_ghost.identifier = 358
  fixed = _lead(5.0, 22.8 / 3.6, tid=358, d_rel=5.0, a_lead=0.0, fcw=False)
  out_ghost = radard.guard_measured_closing(fixed, tr_ghost, None, 22.8 / 3.6, 22.8 / 3.6)
  assert out_ghost["aLeadK"] == pytest.approx(0.0)
  assert out_ghost["vLeadK"] == pytest.approx(5.0)
