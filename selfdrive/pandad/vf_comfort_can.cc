#include "selfdrive/pandad/vf_comfort_can.h"

#include <cctype>
#include <cstdio>

namespace vf_comfort {

namespace {

// One request carried by a message: a bit field that sits on `idle` until the screen asks for something.
struct Field {
  int byte;
  uint8_t shift, bits;   // value = (dat[byte] >> shift) & ((1 << bits) - 1)
  uint8_t idle;
  uint8_t min, max;
  enum Kind { Fan, Temp, Intake, Seat, Fixed } kind;  // Fixed: must stay on idle
  const char *name;
};

struct Rule {
  uint32_t addr;
  uint8_t len;
  uint8_t fixed[8];      // expected byte where fixed_mask is set
  uint8_t fixed_mask;
  Field fields[6];
  int n_fields;
  bool whole_state;      // the frame carries every field's value (no idle): each must be in range, any number may be set
};

// Decoded with can_watch.py and checked against the climate status messages (vf9-comma-tools
// can-decode/README.md). Each request message is sent by the screen with every field on its idle value
// except the one being changed: exactly one field may leave idle per frame.
//  0x405 (front, rows 1-2):
//    b1 low nibble  = fan level 1..6, idle 7 (19/12/2026)                  -> status 0x300 b1 >> 4
//    b1 high nibble = air intake 0 inside, 1 outside, 2 auto, idle 3 (20/12) -> status 0x300 b2 >> 6
//    b3             = driver temperature °C * 2, idle 0xFF (20/12)      -> status 0x300 b5
//    b4             = passenger temperature °C * 2, idle 0xFF (20/12)   -> status 0x300 b6
//                     (16-32 °C as row 3)
//  0x220 (row 3):
//    b1 low nibble  = fan level 0..6 (0 = off), idle 7, high nibble always 1 (19-20/12) -> status 0x310 b1 >> 4
//    b3             = temperature °C * 2, 16-32 °C (screen limits), idle 0xFF (20/12)  -> status 0x310 b5
//  0x406 (seat cooling, 31/12/2026, can_watch while the owner set every seat 1-2-3-off twice):
//    b2 bits 0-2 = driver, bits 3-5 = passenger, b3 bits 0-2 = rear left, bits 3-5 = rear right, level 0..3 (0 = off);
//    b2, b3 bits 6-7 always 11; b0, b1 always 0xC0 (seat heating? never touched). No idle value seen: the frame
//    carries all four seats, so a request has to repeat the other seats' level (status 0x419 b1 front, 0x41A b0 rear).
const Rule kRules[] = {
  {0x405, 6, {0x30, 0x00, 0x07, 0x00, 0x00, 0x3F}, 0b100101,
   {{1, 0, 4, 7, 1, 6, Field::Fan, "quạt hàng 1-2"},
    {1, 4, 4, 3, 0, 2, Field::Intake, "lấy gió"},
    {3, 0, 8, 0xFF, 0x20, 0x40, Field::Temp, "nhiệt độ bên lái"},
    {4, 0, 8, 0xFF, 0x20, 0x40, Field::Temp, "nhiệt độ bên phụ"}}, 4},
  {0x220, 6, {0x00, 0x00, 0xE7, 0x00, 0xFF, 0x3F}, 0b110101,
   {{1, 0, 4, 7, 0, 6, Field::Fan, "quạt hàng 3"},
    {1, 4, 4, 1, 1, 1, Field::Fixed, "byte 1 nửa cao"},
    {3, 0, 8, 0xFF, 0x20, 0x40, Field::Temp, "nhiệt độ hàng 3"}}, 3},
  {0x406, 4, {0xC0, 0xC0, 0x00, 0x00}, 0b0011,
   {{2, 0, 3, 0, 0, 3, Field::Seat, "ghế lái"},
    {2, 3, 3, 0, 0, 3, Field::Seat, "ghế phụ"},
    {2, 6, 2, 3, 3, 3, Field::Fixed, "byte 2 bit cao"},
    {3, 0, 3, 0, 0, 3, Field::Seat, "ghế sau trái"},
    {3, 3, 3, 0, 0, 3, Field::Seat, "ghế sau phải"},
    {3, 6, 2, 3, 3, 3, Field::Fixed, "byte 3 bit cao"}}, 6, true},
};

uint8_t field_value(const Field &fd, const std::vector<uint8_t> &dat) {
  return (uint8_t)((dat[fd.byte] >> fd.shift) & ((1u << fd.bits) - 1u));
}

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
  char buf[112];
  auto fail = [&](const char *msg) { if (why) *why = msg; return false; };
  if (r == nullptr) {
    std::snprintf(buf, sizeof(buf), "0x%X không nằm trong danh sách cho phép", f.addr);
    return fail(buf);
  }
  if (f.dat.size() != r->len) {
    std::snprintf(buf, sizeof(buf), "0x%X phải dài %d byte, nhận %zu", f.addr, r->len, f.dat.size());
    return fail(buf);
  }
  for (int i = 0; i < r->len; i++) {
    if (((r->fixed_mask >> i) & 1) && f.dat[i] != r->fixed[i]) {
      std::snprintf(buf, sizeof(buf), "0x%X byte %d phải là %02X, nhận %02X", f.addr, i, r->fixed[i], f.dat[i]);
      return fail(buf);
    }
  }
  int requests = 0;
  for (int k = 0; k < r->n_fields; k++) {
    const Field &fd = r->fields[k];
    const uint8_t v = field_value(fd, f.dat);
    if (r->whole_state && fd.kind != Field::Fixed) {
      if (v < fd.min || v > fd.max) {
        std::snprintf(buf, sizeof(buf), "0x%X %s = %d ngoài khoảng %d..%d", f.addr, fd.name, v, fd.min, fd.max);
        return fail(buf);
      }
      continue;
    }
    if (v == fd.idle) continue;
    if (fd.kind == Field::Fixed) {
      std::snprintf(buf, sizeof(buf), "0x%X %s phải là %X, nhận %X", f.addr, fd.name, fd.idle, v);
      return fail(buf);
    }
    if (v < fd.min || v > fd.max) {
      std::snprintf(buf, sizeof(buf), "0x%X byte %d (%s) = %02X ngoài khoảng %02X..%02X", f.addr, fd.byte, fd.name, v,
                    fd.min, fd.max);
      return fail(buf);
    }
    requests++;
  }
  if (!r->whole_state && requests != 1) {
    std::snprintf(buf, sizeof(buf), "0x%X phải có đúng 1 lệnh trong frame, có %d", f.addr, requests);
    return fail(buf);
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
  const Rule *r = rule_for(f.addr);
  if (r == nullptr || f.dat.size() != r->len) return s;
  for (int k = 0; k < r->n_fields; k++) {
    const Field &fd = r->fields[k];
    const uint8_t v = field_value(fd, f.dat);
    if (fd.kind == Field::Seat) {
      std::snprintf(buf, sizeof(buf), " (%s %s)", fd.name, v == 0 ? "tắt" : ("mức " + std::to_string(v)).c_str());
      s += buf;
      continue;
    }
    if (v == fd.idle || fd.kind == Field::Fixed) continue;
    if (fd.kind == Field::Fan) {
      std::snprintf(buf, sizeof(buf), " (%s %s)", fd.name, v == 0 ? "tắt" : ("mức " + std::to_string(v)).c_str());
    } else if (fd.kind == Field::Intake) {
      static const char *kIntake[] = {"trong", "ngoài", "tự động"};
      std::snprintf(buf, sizeof(buf), " (%s %s)", fd.name, v < 3 ? kIntake[v] : "?");
    } else {
      std::snprintf(buf, sizeof(buf), " (%s %.1f °C)", fd.name, v * 0.5);
    }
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

// ---- StateWatch ----

void StateWatch::feed(uint32_t addr, const uint8_t *dat, size_t len, double now) {
  Seen *seen = addr == 0x300 ? &s300_ : addr == 0x310 ? &s310_ : addr == 0x3F7 ? &s3f7_
             : addr == 0x1A1 ? &s1a1_ : addr == 0xD9 ? &sd9_ : addr == 0x302 ? &s302_ : addr == 0x2CA ? &s2ca_
             : addr == 0x419 ? &s419_ : addr == 0x41A ? &s41a_ : nullptr;
  if (seen == nullptr) return;
  if (addr == 0x1A1 || addr == 0xD9 || addr == 0x302 || addr == 0x2CA) {
    // 50 / 25 / 1 / 10 Hz, and 0x302 carries a pressure that changes every frame: keep the latest, rewrite the
    // file at most every kSoftPeriod
    seen->dat.assign(dat, dat + len);
    seen->t = now;
    soft_ = true;
    return;
  }
  std::vector<uint8_t> d(dat, dat + len);
  if (addr == 0x3F7) {
    // bytes 0-1 change on every frame (counter/checksum?): only the button bytes count as a change
    bool changed = seen->dat.size() != d.size();
    if (!changed && d.size() == 8) {
      for (size_t i = 2; i < 8; i++) {
        const uint8_t rise = d[i] & ~seen->dat[i];
        if (d[i] != seen->dat[i]) changed = true;
        for (int b = 0; b < 8; b++) {
          if ((rise >> b) & 1) {
            presses_.push_back({++seq_, now, (int)i, b});
            if (presses_.size() > kPressRing) presses_.pop_front();
          }
        }
      }
    }
    if (changed) dirty_ = true;
  } else if (d != seen->dat) {
    dirty_ = true;
  }
  seen->dat = d;
  seen->t = now;
}

void StateWatch::set_engaged(bool full, bool mads, double now) {
  if ((int)full != full_ || (int)mads != mads_) dirty_ = true;  // a change: at once
  else soft_ = true;                                             // same: keep the time fresh, every kSoftPeriod
  full_ = full;
  mads_ = mads;
  eng_t_ = now;
}

std::string StateWatch::render(double now) {
  auto hex = [](const std::vector<uint8_t> &d) {
    std::string out;
    char b[3];
    for (uint8_t x : d) { std::snprintf(b, sizeof(b), "%02x", x); out += b; }
    return out;
  };
  char line[96];
  std::string out;
  std::snprintf(line, sizeof(line), "t %.3f\n", now);
  out += line;
  const std::pair<const char *, const Seen *> all[] = {{"0x300", &s300_}, {"0x310", &s310_}, {"0x3f7", &s3f7_},
                                                       {"0x1a1", &s1a1_}, {"0xd9", &sd9_},
                                                       {"0x302", &s302_}, {"0x2ca", &s2ca_},
                                                       {"0x419", &s419_}, {"0x41a", &s41a_}};
  for (const auto &[name, seen] : all) {
    if (seen->t < 0) continue;
    std::snprintf(line, sizeof(line), "%s %s %.3f\n", name, hex(seen->dat).c_str(), seen->t);
    out += line;
  }
  if (eng_t_ >= 0) {
    std::snprintf(line, sizeof(line), "eng %d %d %.3f\n", full_, mads_, eng_t_);
    out += line;
  }
  for (const auto &p : presses_) {
    std::snprintf(line, sizeof(line), "press %llu %.3f %d.%d\n", (unsigned long long)p.seq, p.t, p.byte, p.bit);
    out += line;
  }
  dirty_ = false;
  soft_ = false;
  last_write_ = now;
  return out;
}

}  // namespace vf_comfort
