// g++ -std=c++17 -I. selfdrive/pandad/vf_comfort_can.cc selfdrive/pandad/tests/test_vf_comfort_can.cc -o /tmp/t && /tmp/t
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

#include "selfdrive/pandad/vf_comfort_can.h"

using namespace vf_comfort;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); failures++; } } while (0)

static Frame F(uint32_t addr, std::vector<uint8_t> d) { Frame f; f.addr = addr; f.dat = d; return f; }

int main() {
  // --- whitelist ---
  std::string why;
  CHECK(validate(F(0x405, {0x30, 0x32, 0x07, 0xff, 0xff, 0x3f})));           // front fan 2 (sent on the car 19/12)
  CHECK(validate(F(0x405, {0x30, 0x36, 0x07, 0xff, 0xff, 0x3f})));           // front fan 6
  CHECK(validate(F(0x220, {0x00, 0x12, 0xe7, 0xff, 0xff, 0x3f})));           // row 3 fan 2
  CHECK(validate(F(0x220, {0x00, 0x10, 0xe7, 0xff, 0xff, 0x3f})));           // row 3 off
  CHECK(!validate(F(0x405, {0x30, 0x37, 0x07, 0xff, 0xff, 0x3f}), &why));    // 0x37 = "no request": refused
  CHECK(!validate(F(0x405, {0x30, 0x39, 0x07, 0xff, 0xff, 0x3f}), &why));    // level 9
  CHECK(validate(F(0x220, {0x00, 0x16, 0xe7, 0xff, 0xff, 0x3f})));           // row 3 fan 6 (20/12: row 3 goes to 6)
  CHECK(!validate(F(0x220, {0x00, 0x17, 0xe7, 0xff, 0xff, 0x3f}), &why));    // 0x17 = no request, and nothing else: refused
  CHECK(!validate(F(0x220, {0x00, 0x18, 0xe7, 0xff, 0xff, 0x3f}), &why));    // row 3 level 8
  CHECK(validate(F(0x220, {0x00, 0x17, 0xe7, 0x33, 0xff, 0x3f})));           // row 3 temperature 25.5 °C (seen 20/12)
  CHECK(validate(F(0x220, {0x00, 0x17, 0xe7, 0x38, 0xff, 0x3f})));           // row 3 temperature 28.0 °C
  CHECK(validate(F(0x220, {0x00, 0x17, 0xe7, 0x20, 0xff, 0x3f})));           // 16 °C: screen minimum
  CHECK(validate(F(0x220, {0x00, 0x17, 0xe7, 0x40, 0xff, 0x3f})));           // 32 °C: screen maximum
  CHECK(!validate(F(0x220, {0x00, 0x17, 0xe7, 0x1f, 0xff, 0x3f}), &why));    // 15.5 °C: below the screen's range
  CHECK(!validate(F(0x220, {0x00, 0x17, 0xe7, 0x41, 0xff, 0x3f}), &why));    // 32.5 °C: above
  CHECK(!validate(F(0x220, {0x00, 0x17, 0xe7, 0x50, 0xff, 0x3f}), &why));    // 40 °C: out of range
  std::printf("refused 40 °C: %s\n", why.c_str());
  CHECK(!validate(F(0x220, {0x00, 0x12, 0xe7, 0x33, 0xff, 0x3f}), &why));    // fan and temperature in one frame
  std::printf("refused fan+temp: %s\n", why.c_str());
  // air intake, front (20/12): 0x405 b1 high nibble 0 inside, 1 outside, 2 auto, 3 = no request
  CHECK(validate(F(0x405, {0x30, 0x27, 0x07, 0xff, 0xff, 0x3f})));           // auto (seen 09:49:26)
  CHECK(validate(F(0x405, {0x30, 0x17, 0x07, 0xff, 0xff, 0x3f})));           // outside
  CHECK(validate(F(0x405, {0x30, 0x07, 0x07, 0xff, 0xff, 0x3f})));           // inside
  CHECK(!validate(F(0x405, {0x30, 0x47, 0x07, 0xff, 0xff, 0x3f}), &why));    // intake 4: unknown
  CHECK(!validate(F(0x405, {0x30, 0x22, 0x07, 0xff, 0xff, 0x3f}), &why));    // intake + fan in one frame
  CHECK(!validate(F(0x220, {0x00, 0x27, 0xe7, 0xff, 0xff, 0x3f}), &why));    // 0x220 b1 high nibble must stay 1
  std::printf("refused 0x220 b1=27: %s\n", why.c_str());
  // driver temperature (20/12 09:52): 0x405 b3 = °C * 2, idle 0xFF; seen 0x33..0x37
  CHECK(validate(F(0x405, {0x30, 0x37, 0x07, 0x33, 0xff, 0x3f})));           // 25.5 °C
  CHECK(validate(F(0x405, {0x30, 0x37, 0x07, 0x40, 0xff, 0x3f})));           // 32 °C
  CHECK(!validate(F(0x405, {0x30, 0x37, 0x07, 0x50, 0xff, 0x3f}), &why));    // 40 °C
  CHECK(!validate(F(0x405, {0x30, 0x32, 0x07, 0x33, 0xff, 0x3f}), &why));    // fan + temperature in one frame
  // passenger temperature (20/12 09:54): 0x405 b4 = °C * 2, idle 0xFF; seen 0x33..0x37
  CHECK(validate(F(0x405, {0x30, 0x37, 0x07, 0xff, 0x33, 0x3f})));           // 25.5 °C
  CHECK(!validate(F(0x405, {0x30, 0x37, 0x07, 0xff, 0x1f, 0x3f}), &why));    // 15.5 °C
  CHECK(!validate(F(0x405, {0x30, 0x37, 0x07, 0x33, 0x33, 0x3f}), &why));    // driver + passenger in one frame
  std::printf("refused driver+passenger: %s | %s | %s\n", why.c_str(),
              describe(F(0x405, {0x30, 0x37, 0x07, 0x33, 0xff, 0x3f})).c_str(),
              describe(F(0x405, {0x30, 0x37, 0x07, 0xff, 0x37, 0x3f})).c_str());
  CHECK(!validate(F(0x405, {0x31, 0x32, 0x07, 0xff, 0xff, 0x3f}), &why));    // fixed byte 0 changed
  CHECK(!validate(F(0x405, {0x30, 0x32, 0x07, 0xff, 0xff}), &why));          // short
  CHECK(!validate(F(0x300, {0x50, 0x34, 0xbf, 0xc5, 0x1f, 0x34, 0x34, 0xff}), &why));  // climate status: not a request
  CHECK(!validate(F(0x3F7, {0, 0, 0, 0, 0, 0, 3, 0x21}), &why));             // OK button
  std::printf("refused 0x3F7: %s\n", why.c_str());

  // --- parsing the request file ---
  Frame f;
  CHECK(parse_request("405 303207ffff3f\n", &f) && f.addr == 0x405 && f.dat.size() == 6 && f.dat[1] == 0x32);
  CHECK(parse_request("0x220 00 12 e7 ff ff 3f", &f) && f.addr == 0x220 && f.dat[1] == 0x12);
  CHECK(!parse_request("", &f, &why));
  CHECK(!parse_request("405 30320", &f, &why));       // odd hex
  CHECK(!parse_request("405 zz", &f, &why));
  CHECK(!parse_request("7DF 0201", &f, &why));        // diagnostics: refused
  std::printf("describe: %s | %s | %s\n", describe(F(0x405, {0x30, 0x32, 0x07, 0xff, 0xff, 0x3f})).c_str(),
              describe(F(0x220, {0x00, 0x10, 0xe7, 0xff, 0xff, 0x3f})).c_str(),
              describe(F(0x220, {0x00, 0x17, 0xe7, 0x33, 0xff, 0x3f})).c_str());
  std::printf("describe: %s | %s | %s\n", describe(F(0x405, {0x30, 0x27, 0x07, 0xff, 0xff, 0x3f})).c_str(),
              describe(F(0x405, {0x30, 0x17, 0x07, 0xff, 0xff, 0x3f})).c_str(),
              describe(F(0x405, {0x30, 0x07, 0x07, 0xff, 0xff, 0x3f})).c_str());

  // --- sender state machine (100 Hz like pandad) ---
  std::vector<std::string> trace;
  uint8_t mode = kSilent;  // red panda onroad
  uint8_t resting = kSilent;
  int sends = 0;
  double t = 0.0;
  Io io;
  io.set_safety_mode = [&](uint8_t m) { mode = m; trace.push_back("t=" + std::to_string(t).substr(0, 4) + " mode " + std::to_string(m)); };
  io.resting_mode = [&]() { return resting; };
  io.send = [&](const Frame &) { sends++; CHECK(mode == kAllOutput); trace.push_back("t=" + std::to_string(t).substr(0, 4) + " send"); };

  Sender s;
  CHECK(s.request(F(0x405, {0x30, 0x32, 0x07, 0xff, 0xff, 0x3f}), 0.0, &why));
  CHECK(!s.request(F(0x220, {0x00, 0x12, 0xe7, 0xff, 0xff, 0x3f}), 0.0, &why));  // busy
  double allout_since = -1, allout_total = 0;
  for (int i = 0; i < 200; i++, t = i * 0.01) {
    s.tick(t, io);
    if (mode == kAllOutput && allout_since < 0) allout_since = t;
    if (mode != kAllOutput && allout_since >= 0) { allout_total += t - allout_since; allout_since = -1; }
  }
  CHECK(sends == Sender::kRepeats);
  CHECK(mode == kSilent);
  CHECK(!s.active());
  CHECK(allout_total > 0.45 && allout_total < 0.6);
  for (auto &l : trace) std::printf("  %s\n", l.c_str());
  std::printf("allOutput total: %.2f s\n", allout_total);

  // too soon after the last request, then fine
  CHECK(!s.request(F(0x220, {0x00, 0x12, 0xe7, 0xff, 0xff, 0x3f}), 0.5, &why));
  std::printf("0.5 s later: %s\n", why.c_str());
  CHECK(s.request(F(0x220, {0x00, 0x12, 0xe7, 0xff, 0xff, 0x3f}), 2.0, &why));

  // car goes offroad meanwhile: it goes back to noOutput, not to the mode it had before
  resting = kNoOutput;
  for (int i = 200; i < 400; i++, t = i * 0.01) s.tick(t, io);
  CHECK(mode == kNoOutput);
  CHECK(sends == 2 * Sender::kRepeats);

  // --- StateWatch: climate status + steering-wheel button presses ---
  {
    StateWatch w;
    const uint8_t idle[8] = {0x12, 0x34, 0, 0, 0, 0, 0, 0x01};
    w.feed(0x3F7, idle, 8, 10.0);
    CHECK(w.dirty());                       // first frame: something to write
    std::string txt = w.render(10.0);
    CHECK(!w.dirty());
    CHECK(txt.find("0x3f7 1234000000000001 10.000") != std::string::npos);
    CHECK(txt.find("press") == std::string::npos);
    const uint8_t idle2[8] = {0x56, 0x78, 0, 0, 0, 0, 0, 0x01};   // counter only
    w.feed(0x3F7, idle2, 8, 10.1);
    CHECK(!w.dirty());
    const uint8_t ok[8] = {0x9a, 0xbc, 0, 0, 0, 0, 0, 0x21};      // OK pressed: byte 7 bit 5
    w.feed(0x3F7, ok, 8, 10.2);
    w.feed(0x3F7, ok, 8, 10.34);                                   // held: no second press
    w.feed(0x3F7, idle, 8, 10.48);                                 // released
    const uint8_t b43[8] = {0, 0, 0, 0, 0x08, 0, 0, 0x01};         // byte 4 bit 3
    w.feed(0x3F7, b43, 8, 11.0);
    CHECK(w.dirty());
    txt = w.render(11.0);
    CHECK(txt.find("press 1 10.200 7.5") != std::string::npos);
    CHECK(txt.find("press 2 11.000 4.3") != std::string::npos);
    CHECK(txt.find("press 3") == std::string::npos);
    const uint8_t s300[8] = {0x00, 0x20, 0x80, 0, 0, 0x2e, 0x2e, 0};
    w.feed(0x300, s300, 8, 11.5);
    CHECK(w.dirty());
    txt = w.render(11.5);
    CHECK(txt.find("0x300 00208000002e2e00 11.500") != std::string::npos);
    w.feed(0x300, s300, 8, 12.5);                                  // same status a second later
    CHECK(!w.dirty());
    for (int i = 0; i < 20; i++) {                                 // ring keeps the last 16
      w.feed(0x3F7, idle, 8, 20.0 + i);
      w.feed(0x3F7, b43, 8, 20.5 + i);
    }
    txt = w.render(40.0);
    CHECK(txt.find("press 6 ") == std::string::npos);
    CHECK(txt.find("press 7 ") != std::string::npos);
    CHECK(txt.find("press 22 ") != std::string::npos);
    CHECK(!StateWatch::wanted(0x405) && StateWatch::wanted(0x310));
  }

  // --- StateWatch: speed (0x1A1) / gear (0xD9) rewrite the file at most every kSoftPeriod ---
  {
    StateWatch w;
    CHECK(StateWatch::wanted(0x1A1) && StateWatch::wanted(0xD9));
    const uint8_t sp[8] = {0, 0, 0x0A, 0x00, 0, 0, 0, 0};    // 0x0A00 / 64 = 40 km/h
    const uint8_t gd[8] = {0, 0, 0, 0, 0x03, 0, 0, 0};       // D
    w.feed(0x1A1, sp, 8, 1.0);
    w.feed(0xD9, gd, 8, 1.0);
    CHECK(!w.dirty());                                      // not a "change" by itself
    CHECK(w.due(1.0));                                      // never written yet
    std::string txt = w.render(1.0);
    CHECK(txt.find("0x1a1 00000a0000000000 1.000") != std::string::npos);
    CHECK(txt.find("0xd9 0000000003000000 1.000") != std::string::npos);
    w.feed(0x1A1, sp, 8, 1.02);
    CHECK(!w.due(1.2));                                     // within kSoftPeriod
    CHECK(w.due(1.51));
    const uint8_t s300[8] = {0, 0x20, 0x80, 0, 0, 0x2e, 0x2e, 0};
    w.render(1.51);
    w.feed(0x300, s300, 8, 1.6);
    CHECK(w.due(1.6));                                      // a climate change: at once
  }

  // --- StateWatch: openpilot engaged (Full / MADS) for vf9-comma-tools, no socket there ---
  {
    StateWatch w;
    w.render(0.5);
    CHECK(w.render(0.6).find("eng ") == std::string::npos);  // not told yet: no line
    w.set_engaged(false, false, 1.0);
    CHECK(w.due(1.0));                                      // first state: at once
    CHECK(w.render(1.0).find("eng 0 0 1.000") != std::string::npos);
    w.set_engaged(false, false, 1.1);
    CHECK(!w.due(1.2));                                     // same state: only every kSoftPeriod
    CHECK(w.due(1.55));
    w.render(1.55);
    w.set_engaged(false, true, 1.6);                        // MADS on
    CHECK(w.due(1.6));
    CHECK(w.render(1.6).find("eng 0 1 1.600") != std::string::npos);
    w.set_engaged(true, true, 2.0);                         // Full
    CHECK(w.render(2.0).find("eng 1 1 2.000") != std::string::npos);
  }

  // --- 0x406 seat cooling (whole state: all four seats in one frame) ---
  {
    std::string why;
    CHECK(validate(F(0x406, {0xc0, 0xc0, 0xc2, 0xc0}), &why));   // driver 2, others off
    CHECK(validate(F(0x406, {0xc0, 0xc0, 0xd2, 0xc9}), &why));   // driver 2, passenger 2, rear left 1, rear right 1
    CHECK(validate(F(0x406, {0xc0, 0xc0, 0xc0, 0xc0}), &why));   // all off
    CHECK(!validate(F(0x406, {0xc0, 0xc0, 0xc4, 0xc0}), &why));  // level 4
    std::printf("refused seat 4: %s\n", why.c_str());
    CHECK(!validate(F(0x406, {0xc0, 0xc0, 0x02, 0xc0}), &why));  // top bits not 11
    std::printf("refused 0x406 b2=02: %s\n", why.c_str());
    CHECK(!validate(F(0x406, {0xc1, 0xc0, 0xc2, 0xc0}), &why));  // b0 not C0 (heating? never sent)
    CHECK(!validate(F(0x406, {0xc0, 0xc0, 0xc2}), &why));        // 3 bytes
    std::printf("describe: %s\n", describe(F(0x406, {0xc0, 0xc0, 0xc2, 0xc0})).c_str());
    StateWatch w;
    CHECK(StateWatch::wanted(0x419) && StateWatch::wanted(0x41A));
    const uint8_t s419[2] = {0x00, 0x02};
    w.render(0.5);
    w.feed(0x419, s419, 2, 1.0);
    CHECK(w.due(1.0));                                      // a seat change: at once
    CHECK(w.render(1.0).find("0x419 0002 1.000") != std::string::npos);
  }

  // --- StateWatch: temperatures (0x302 cabin/outside, 0x2CA outside) are soft too ---
  {
    StateWatch w;
    CHECK(StateWatch::wanted(0x302) && StateWatch::wanted(0x2CA));
    const uint8_t t302[6] = {0xf5, 0xf7, 0x03, 0x88, 0x8d, 0x53};  // cabin 28.0, outside 30.5 °C
    const uint8_t t2ca[8] = {0x62, 0xf4, 0x8e, 0x00, 0x8e, 0x7f, 0xff, 0xff};  // outside 31.0 °C
    w.render(0.5);
    w.feed(0x302, t302, 6, 1.0);
    w.feed(0x2CA, t2ca, 8, 1.0);
    CHECK(!w.dirty());
    CHECK(w.due(1.0));
    std::string txt = w.render(1.0);
    CHECK(txt.find("0x302 f5f703888d53 1.000") != std::string::npos);
    CHECK(txt.find("0x2ca 62f48e008e7fffff 1.000") != std::string::npos);
    const uint8_t t302b[6] = {0x27, 0xf7, 0x03, 0x88, 0x8d, 0x59};  // pressure changed only
    w.feed(0x302, t302b, 6, 1.1);
    CHECK(!w.due(1.2));                                     // no 10 Hz rewrite for the pressure
    CHECK(w.due(1.6));
  }

  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
