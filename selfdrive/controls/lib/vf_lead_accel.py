"""VinFast: do not let a radar lead-accel spike that the camera does not see drive the MPC.

Route 000000bc 18/12 06:53:00 (VN time): the car ahead braked from 49 to 29 km/h at
about -2.5 m/s². The camera saw it slow down steadily from 06:53:00.4. The radar lead
speed lagged about 1 s behind, then caught up 15 km/h in 0.6 s, so its Kalman
aLeadK read -4.7 to -5.0. The MPC extrapolated that to a lead about to stop and
braked -3.5 while the model asked -1.1 to -1.6.

The radar's dRel and vLead stay as they are: only aLeadK, the MPC's guess of what the
lead does next, is held to MARGIN under the milder of two other views of the lead's accel,
and only when both say it brakes less:
- the camera's own lead accel (same car, sure of it);
- the slope of the radar's own vLead over the last SLOPE_S. After the 06:53 catch-up
  vLead was flat again within 0.3 s while aLeadK stayed at -4..-5 for another 0.8 s.
A real hard brake keeps vLead falling, so the slope holds the radar's number even when
the camera lags (closed-loop sim: a -6 m/s² stop with the camera at 40 % kept its 6.8 m
gap; on the camera alone it came down to 3.5 m). Never for a close lead, a gap closing
under MIN_TTC, or with FCW.
"""
from collections import deque

import numpy as np

MODEL_PROB = 0.9          # the camera must be sure of its lead
MATCH_M = 4.0             # ... and see it within this of the radar lead
MATCH_FRAC = 0.15         # ... or this share of the distance
MARGIN = 1.0              # [m/s²] radar may read this much harder than the camera
MIN_DREL = 15.0           # [m] closer than this, take the radar as it is
MIN_TTC = 3.0             # [s] closing faster than this, take the radar as it is
SLOPE_S = 0.4             # [s] window for the slope of the radar's vLead
SLOPE_MIN_N = 5           # samples needed before the slope counts
NEW_LEAD_JUMP_M = 3.0     # [m] dRel jump that means another car: start the window again


def soften_lead_accel(lead, model_lead, v_ego: float, fcw: bool, radar_slope: float | None = None) -> float:
  """The aLeadK the MPC should use for this radar lead. radar_slope: d(vLead)/dt over the last SLOPE_S."""
  a_k = float(lead.aLeadK)
  try:
    if fcw or not lead.status or not getattr(lead, 'radar', False) or model_lead is None:
      return a_k
    if float(model_lead.prob) < MODEL_PROB or len(model_lead.x) == 0 or len(model_lead.a) == 0:
      return a_k
    d = float(lead.dRel)
    if d < MIN_DREL or abs(float(model_lead.x[0]) - d) > max(MATCH_M, MATCH_FRAC * d):
      return a_k
    closing = float(v_ego) - float(lead.vLead)
    if closing > 0.0 and d / closing < MIN_TTC:
      return a_k
    if radar_slope is None or not np.isfinite(radar_slope):
      return a_k
    return max(a_k, min(float(model_lead.a[0]), float(radar_slope), 0.0) - MARGIN)
  except (AttributeError, IndexError, TypeError, ValueError):
    return a_k


class VfLeadAccel:
  """Keeps the radar lead's vLead history for the slope, and gives the aLeadK to use."""

  def __init__(self, dt: float):
    self.dt = dt
    self.t = 0.0
    self.hist: deque = deque()
    self.prev_d = None

  def slope(self) -> float | None:
    if len(self.hist) < SLOPE_MIN_N:
      return None
    ts, vs = zip(*self.hist)
    ts = np.asarray(ts) - ts[0]
    if ts[-1] < 0.5 * SLOPE_S:
      return None
    return float(np.polyfit(ts, np.asarray(vs), 1)[0])

  def update(self, lead, model_lead, v_ego: float, fcw: bool) -> float:
    self.t += self.dt
    if not lead.status or not getattr(lead, 'radar', False):
      self.hist.clear()
      self.prev_d = None
      return float(lead.aLeadK)
    d = float(lead.dRel)
    if self.prev_d is not None and abs(d - self.prev_d) > NEW_LEAD_JUMP_M:
      self.hist.clear()
    self.prev_d = d
    self.hist.append((self.t, float(lead.vLead)))
    while self.hist and self.t - self.hist[0][0] > SLOPE_S + 1e-6:
      self.hist.popleft()
    return soften_lead_accel(lead, model_lead, v_ego, fcw, self.slope())


class _Lead:
  def __init__(self, lead, a_lead_k):
    object.__setattr__(self, '_lead', lead)
    object.__setattr__(self, 'aLeadK', a_lead_k)

  def __getattr__(self, name):
    return getattr(self._lead, name)


class RadarStateView:
  """radarState with leadOne's aLeadK replaced; everything else as published."""

  def __init__(self, radar_state, a_lead_k):
    self._rs = radar_state
    self.leadOne = _Lead(radar_state.leadOne, a_lead_k)

  def __getattr__(self, name):
    return getattr(self._rs, name)
