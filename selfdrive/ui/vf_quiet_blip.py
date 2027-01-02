"""Mute the TAKE CONTROL sound of a soft disable that clears by itself.

A soft-disable event (locationdTemporaryError, commIssue, ...) puts selfdrived in
softDisabling and shows SoftDisableAlert with warningSoft, held for 2 s. On the
VF9 the Jetson link sometimes stalls one frame (a lost TCP segment on the LAN
cable): modeld drops one camera frame, locationd flags it, and selfdrived is
back to enabled 0.04-0.64 s later (000000f7 17:09:37 23/12, 000000fd and
000000ff 24/12). The car never lets go, but the sound plays for the full 2 s.

A warningSoft that starts while selfdrived is softDisabling waits HOLD_S
before it sounds:
  - back to enabled within HOLD_S: silent for the rest of that alert;
  - still softDisabling after HOLD_S: sounds as usual, SOFT_DISABLE_TIME (3 s)
    - HOLD_S of warning before openpilot lets go, then the disengage sound.
Any other sound, a warningSoft that does not start in softDisabling (MADS
lateral only, ...), and warningImmediate are untouched. The alert text on the
screen is untouched.

Always on: the switch "Mute short TAKE CONTROL" is gone, and an old
/data/qmpilot/VfQuietBlip file is no longer read.
"""
HOLD_S = 1.0             # the longest seen was 0.64 s (000000fd 17:19:48 24/12)


class QuietBlip:
  """filter(sound, state, now) -> the sound to play. `sound` and `soft_sound`
  are AudibleAlert values, `state` the selfdriveState.state name, `now` seconds."""

  def __init__(self, soft_sound: int, none_sound: int):
    self.soft_sound = soft_sound
    self.none_sound = none_sound
    self._since = None     # when the current warningSoft began while softDisabling
    self._muted = False    # this warningSoft cleared by itself: keep it silent
    self._active = False   # inside a warningSoft

  def filter(self, sound: int, state: str, now: float) -> int:
    if sound != self.soft_sound:
      self._active, self._since, self._muted = False, None, False
      return sound
    if not self._active:
      self._active = True
      self._muted = False
      self._since = now if state == "softDisabling" else None
    if self._since is None:
      return sound
    if self._muted:
      return self.none_sound
    if state != "softDisabling":
      if now - self._since < HOLD_S:
        self._muted = True
        return self.none_sound
      return sound
    if now - self._since < HOLD_S:
      return self.none_sound
    self._since = -1e9  # held long enough: a real soft disable, sound to the end
    return sound
