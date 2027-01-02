"""_HOST_SHIM — SCAM Active long gate (host-side, like the carcontroller wrap).

Gate VinFast OP-longitudinal CAN TX on stock SCAM Active (ADAS_ACC_Mode == 4).

On VF8/VF9 with openpilotLongitudinalControl=True, transmitting 0x32D
ADAS_ACC_Mode=4 with positive accel while stock SCAM is still in Standby
(mode 3, cruiseState.enabled=False) winds up IDB/VCU and causes a violent
acceleration surge the instant SCAM transitions 3 -> 4 (5fe1fd7ab83e76be
0000003d seg 11, 0000002a seg 17).
"""


class _LongOffCC:
  """Proxy over CarControl suppressing longitudinal output while keeping lateral intact."""

  def __init__(self, cc):
    object.__setattr__(self, "_cc", cc)

  def __getattr__(self, name):
    if name in ("longActive", "enabled"):
      return False
    return getattr(self._cc, name)


def scam_long_ready(cs) -> bool:
  """True iff stock SCAM ACC is in Active mode (CS.out.cruiseState.enabled)."""
  cs_out = getattr(cs, "out", cs)
  cruise_state = getattr(cs_out, "cruiseState", None)
  return bool(getattr(cruise_state, "enabled", False))


def gate_car_control(cc, cs, op_long: bool):
  """Gate CarControl longitudinal flags to False when OP long is active without SCAM mode 4."""
  if not op_long:
    return cc, False
  if not (getattr(cc, "longActive", False) or getattr(cc, "enabled", False)):
    return cc, False
  if scam_long_ready(cs):
    return cc, False
  return _LongOffCC(cc), True


def wrap_car_controller(base_cls, module_name: str | None = None):
  """Wrap CarController so OP longitudinal CAN TX cannot fire while SCAM is not Active."""

  class CarController:
    def __init__(self, *args, **kwargs):
      inner = base_cls(*args, **kwargs)
      object.__setattr__(self, "_inner", inner)
      cp = getattr(inner, "CP", None)
      if cp is None and len(args) >= 2:
        cp = args[1]
      object.__setattr__(self, "_op_long", bool(getattr(cp, "openpilotLongitudinalControl", False)))

    def update(self, CC, CC_SP, CS, now_nanos):
      cc, gated = gate_car_control(CC, CS, self._op_long)
      new_actuators, can_sends = self._inner.update(cc, CC_SP, CS, now_nanos)
      if gated and hasattr(new_actuators, "accel"):
        try:
          new_actuators.accel = 0.0
        except Exception:
          pass
      return new_actuators, can_sends

    def __getattr__(self, name):
      return getattr(self._inner, name)

    def __setattr__(self, name, value):
      if name in ("_inner", "_op_long"):
        object.__setattr__(self, name, value)
      else:
        setattr(self._inner, name, value)

  if module_name:
    CarController.__module__ = module_name
  return CarController
