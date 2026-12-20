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

}  // namespace vf_comfort
