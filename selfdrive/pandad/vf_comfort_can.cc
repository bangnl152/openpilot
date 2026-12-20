#include "selfdrive/pandad/vf_comfort_can.h"

#include <cctype>
#include <cstdio>

namespace vf_comfort {

namespace {

struct Rule {
  uint32_t addr;
  uint8_t len;
  uint8_t fixed[8];      // expected byte, checked where mask is set
  uint8_t fixed_mask;    // bit i set: byte i must equal fixed[i]
  int level_byte;        // the byte carrying the request
  uint8_t level_min, level_max;
  const char *name;
};

// Decoded 19/12/2026 with can_watch.py and tried on the car (vf9-comma-tools can-decode/README.md).
// 0x405: screen request, front fans (rows 1-2): byte 1 = 0x30 + level (1..6), 0x37 = no request.
// 0x220: screen request, row 3 fan: byte 1 = 0x10 + level (0 = off .. 3), 0x17 = no request.
const Rule kRules[] = {
  {0x405, 6, {0x30, 0x00, 0x07, 0xFF, 0xFF, 0x3F}, 0b111101, 1, 0x31, 0x36, "quạt hàng 1-2"},
  {0x220, 6, {0x00, 0x00, 0xE7, 0xFF, 0xFF, 0x3F}, 0b111101, 1, 0x10, 0x13, "quạt hàng 3"},
};

const Rule *rule_for(uint32_t addr) {
  for (const auto &r : kRules) {
    if (r.addr == addr) return &r;
  }
  return nullptr;
}

int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  c = (char)std::tolower((unsigned char)c);
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

}  // namespace

bool validate(const Frame &f, std::string *why) {
  const Rule *r = rule_for(f.addr);
  char buf[96];
  if (r == nullptr) {
    std::snprintf(buf, sizeof(buf), "0x%X không nằm trong danh sách cho phép", f.addr);
    if (why) *why = buf;
    return false;
  }
  if (f.dat.size() != r->len) {
    std::snprintf(buf, sizeof(buf), "0x%X phải dài %d byte, nhận %zu", f.addr, r->len, f.dat.size());
    if (why) *why = buf;
    return false;
  }
  for (int i = 0; i < r->len; i++) {
    if ((r->fixed_mask >> i) & 1) {
      if (f.dat[i] != r->fixed[i]) {
        std::snprintf(buf, sizeof(buf), "0x%X byte %d phải là %02X, nhận %02X", f.addr, i, r->fixed[i], f.dat[i]);
        if (why) *why = buf;
        return false;
      }
    }
  }
  const uint8_t lvl = f.dat[r->level_byte];
  if (lvl < r->level_min || lvl > r->level_max) {
    std::snprintf(buf, sizeof(buf), "0x%X byte %d = %02X ngoài khoảng %02X..%02X", f.addr, r->level_byte, lvl,
                  r->level_min, r->level_max);
    if (why) *why = buf;
    return false;
  }
  return true;
}

bool parse_request(const std::string &text, Frame *out, std::string *why) {
  Frame f;
  size_t i = 0;
  auto skip_space = [&]() { while (i < text.size() && std::isspace((unsigned char)text[i])) i++; };
  skip_space();
  if (i + 1 < text.size() && text[i] == '0' && (text[i + 1] == 'x' || text[i + 1] == 'X')) i += 2;
  int digits = 0;
  while (i < text.size() && hexval(text[i]) >= 0 && digits < 8) {
    f.addr = f.addr * 16 + hexval(text[i]);
    i++;
    digits++;
  }
  if (digits == 0) {
    if (why) *why = "thiếu địa chỉ";
    return false;
  }
  skip_space();
  std::string hex;
  for (; i < text.size(); i++) {
    if (std::isspace((unsigned char)text[i])) continue;
    if (hexval(text[i]) < 0) {
      if (why) *why = "dữ liệu không phải hex";
      return false;
    }
    hex.push_back(text[i]);
  }
  if (hex.empty() || hex.size() % 2 != 0 || hex.size() > 16) {
    if (why) *why = "dữ liệu phải là 1..8 byte hex";
    return false;
  }
  for (size_t k = 0; k < hex.size(); k += 2) {
    f.dat.push_back((uint8_t)(hexval(hex[k]) * 16 + hexval(hex[k + 1])));
  }
  if (!validate(f, why)) return false;
  *out = f;
  return true;
}

std::string describe(const Frame &f) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "0x%03X", f.addr);
  std::string s = buf;
  for (uint8_t b : f.dat) {
    std::snprintf(buf, sizeof(buf), " %02x", b);
    s += buf;
  }
  if (const Rule *r = rule_for(f.addr); r != nullptr && f.dat.size() > (size_t)r->level_byte) {
    const int base = r->level_min & 0xF0;
    const int level = f.dat[r->level_byte] - base;
    std::snprintf(buf, sizeof(buf), " (%s %s)", r->name, level == 0 ? "tắt" : ("mức " + std::to_string(level)).c_str());
    s += buf;
  }
  return s;
}

bool Sender::request(const Frame &f, double now, std::string *why) {
  if (!validate(f, why)) return false;
  if (active()) {
    if (why) *why = "đang gửi lệnh trước";
    return false;
  }
  if (now - last_request_ < kMinGap) {
    if (why) *why = "quá nhanh: tối đa 1 lệnh mỗi giây";
    return false;
  }
  frame_ = f;
  pending_ = true;
  last_request_ = now;
  return true;
}

void Sender::tick(double now, Io &io) {
  if (pending_ && state_ == State::Idle) {
    io.set_safety_mode(kAllOutput);
    state_ = State::Sending;
    pending_ = false;
    sent_ = 0;
    next_ = now;
  }
  if (state_ != State::Sending || now < next_) return;
  if (sent_ < kRepeats) {
    io.send(frame_);
    sent_++;
    next_ = now + kPeriod;
    return;
  }
  // back to what pandad wants now (it may have gone on/offroad meanwhile); never leave it on allOutput
  uint8_t mode = io.resting_mode();
  io.set_safety_mode(mode == kAllOutput ? kSilent : mode);
  state_ = State::Idle;
}

}  // namespace vf_comfort
