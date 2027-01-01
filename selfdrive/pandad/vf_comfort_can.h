#pragma once
// VinFast VF9 climate requests on the red panda's CAN0 (bus 4, InfoCAN), sent by pandad itself so nothing has
// to stop openpilot to reach the red panda.
//
// - Off unless /data/qmpilot/VfComfortCan is "1".
// - A request is one line in /dev/shm/vf_comfort_can: "<addr hex> <payload hex>", e.g. "405 303207ffff3f".
//   pandad reads it at 10 Hz, deletes it, and writes the outcome to /dev/shm/vf_comfort_can.result.
// - Only the screen's climate requests decoded on 19/12/2026 pass (validate()): 0x405 front fan level,
//   0x220 row 3 fan level, each with its fixed bytes. Anything else is refused.
// - The red panda is silent/noOutput as before. For one request it goes to allOutput, sends the frame 5 times
//   0.1 s apart (as the screen does), then goes back: ~0.5 s of allOutput, at most once a second.
// No cereal/panda headers here, so the logic builds and is tested on its own (tests/test_vf_comfort_can.cc).

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace vf_comfort {

constexpr uint8_t kSilent = 0;      // cereal CarParams.SafetyModel.silent
constexpr uint8_t kAllOutput = 17;  // allOutput
constexpr uint8_t kNoOutput = 19;   // noOutput

struct Frame {
  uint32_t addr = 0;
  std::vector<uint8_t> dat;
};

// Is this one of the whitelisted climate requests? why: the reason when not.
bool validate(const Frame &f, std::string *why = nullptr);
// "<addr hex> <payload hex>" -> Frame (validated). why: the reason when it fails.
bool parse_request(const std::string &text, Frame *out, std::string *why = nullptr);
std::string describe(const Frame &f);  // "0x405 30 32 07 ff ff 3f (quạt hàng 1-2 mức 2)"

// What the sender needs from pandad, for the red panda only.
struct Io {
  std::function<void(uint8_t)> set_safety_mode;  // set the red panda's safety mode
  std::function<uint8_t()> resting_mode;         // the mode pandad wants it in now (silent onroad, noOutput offroad)
  std::function<void(const Frame &)> send;       // one frame on the red panda's CAN0
};

class Sender {
public:
  static constexpr int kRepeats = 5;
  static constexpr double kPeriod = 0.1;  // s between repeats
  static constexpr double kMinGap = 1.0;  // s between requests

  // Queue a validated frame. False (with why) when busy, too soon, or not whitelisted.
  bool request(const Frame &f, double now, std::string *why = nullptr);
  // Call on every pandad main-loop pass (100 Hz). Never blocks.
  void tick(double now, Io &io);
  // While true pandad must not force the red panda's safety mode (it is allOutput on purpose).
  bool active() const { return state_ != State::Idle || pending_; }

private:
  enum class State { Idle, Sending };
  State state_ = State::Idle;
  bool pending_ = false;
  Frame frame_;
  int sent_ = 0;
  double next_ = 0.0;
  double last_request_ = -1e9;
};

// What scripts need to read back, without a SubMaster on "can": the climate status and the steering-wheel buttons
// seen on the red panda's CAN0. pandad feeds every frame it receives there and rewrites
// /dev/shm/vf_comfort_state (render()) when something changed, at most 10 Hz (speed / gear change all the time:
// they alone rewrite it every kSoftPeriod):
//   t <s since boot>                      when the file was written
//   0x300 <hex> <t>  0x310 <hex> <t>      latest climate status frames (front / row 3) and when they came
//   0x3f7 <hex> <t>                       latest steering-wheel button frame
//   0x1a1 <hex> <t>  0xd9 <hex> <t>       speed ((b2 << 8 | b3) / 64 km/h) and gear (b4: 0 P, 1 R, 3 D), decoded
//                                         30/12 from rlogs against carState; scripts use them instead of a carState
//                                         socket (carState already has the 15 readers msgq allows)
//   0x302 <hex> <t>  0x2ca <hex> <t>      temperatures, b * 0.5 - 40 °C (0xFF = not valid yet), decoded 31/12 from
//                                         rlogs: 0x302 (1 Hz, climate) b3 cabin, b4 outside; 0x2CA (10 Hz) b2 outside
//   0x419 <hex> <t>  0x41a <hex> <t>      seat cooling status, 0..3 per seat (31/12): 0x419 b1 front (bits 0-2 driver,
//                                         3-5 passenger), 0x41A b0 rear (left, right); only once a seat was touched?
//   press <seq> <t> <byte>.<bit>          rising edges of bytes 2..7 of 0x3F7, the last kPressRing, oldest first
// seq only grows, so a reader takes the presses with a seq above the last one it saw. Which bit is which button is
// up to the reader (OK = 7.5); new buttons need no rebuild of pandad.
class StateWatch {
public:
  static constexpr size_t kPressRing = 16;

  static constexpr double kSoftPeriod = 0.5;  // s between rewrites for speed / gear / temperatures alone

  static bool wanted(uint32_t addr) {
    return addr == 0x300 || addr == 0x310 || addr == 0x3F7 || addr == 0x1A1 || addr == 0xD9 ||
           addr == 0x302 || addr == 0x2CA || addr == 0x419 || addr == 0x41A;
  }
  void feed(uint32_t addr, const uint8_t *dat, size_t len, double now);
  bool dirty() const { return dirty_; }
  // time to rewrite the file: something changed, or only speed / gear and kSoftPeriod has passed
  bool due(double now) const { return dirty_ || (soft_ && now - last_write_ >= kSoftPeriod); }
  std::string render(double now);  // the file's text; clears dirty
  // openpilot's state at 10 Hz (pandad's SubMaster): Full (selfdriveState.enabled) and MADS steering
  // (selfdriveStateSP.mads.active), so vf9-comma-tools needs no socket of its own (msgq readers, 30/12)
  void set_engaged(bool full, bool mads, double now);

private:
  struct Seen { std::vector<uint8_t> dat; double t = -1.0; };
  struct Press { uint64_t seq; double t; int byte; int bit; };
  Seen s300_, s310_, s3f7_, s1a1_, sd9_, s302_, s2ca_, s419_, s41a_;
  std::deque<Press> presses_;
  int full_ = -1, mads_ = -1;
  double eng_t_ = -1.0;
  uint64_t seq_ = 0;
  bool dirty_ = false;
  bool soft_ = false;
  double last_write_ = -1e9;
};

}  // namespace vf_comfort
