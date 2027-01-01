#include "selfdrive/pandad/pandad.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "cereal/gen/cpp/car.capnp.h"
#include "cereal/messaging/messaging.h"
#include "cereal/services.h"
#include "common/ratekeeper.h"
#include "common/swaglog.h"
#include "common/timing.h"
#include "common/util.h"
#include "system/hardware/hw.h"
#include "selfdrive/pandad/vf_comfort_can.h"

// -- Multi-panda conventions --
// Ordering:
// - The internal panda will always be the first panda
// - Consecutive pandas will be sorted based on panda type, and then serial number
// Connecting:
// - If a panda connection is dropped, pandad will reconnect to all pandas
// - If a panda is added, reconnect while offroad, and onroad while nothing is
//   engaged: a cold boot already has CAN ignition, and the OTG dongle can
//   enumerate a minute or more after the first list.
// CAN buses:
// - Each panda will have its block of 4 buses. E.g.: the second panda will use
//   bus numbers 4, 5, 6 and 7
// - The internal panda will always be used for accessing the OBD2 port,
//   and thus firmware queries
// Safety:
// - SafetyConfig is a list, which is mapped to the connected pandas
// - If there are more pandas connected than there are SafetyConfigs,
//   the excess pandas will remain in "silent" or "noOutput" mode
// Ignition:
// - If any of the ignition sources in any panda is high, ignition is high

#define MAX_IR_PANDA_VAL 50
#define CUTOFF_IL 400
#define SATURATE_IL 1000

#define ALT_EXP_MADS_DISENGAGE_LATERAL_ON_BRAKE 2048

ExitHandler do_exit;

static bool fingerprint_is_vinfast(const std::string &fp) {
  return fp.rfind("VINFAST_", 0) == 0;
}

static bool car_params_blob_is_vinfast(const std::string &blob) {
  if (blob.size() < 8) {
    return false;
  }
  try {
    AlignedBuffer aligned_buf;
    capnp::FlatArrayMessageReader cmsg(aligned_buf.align(blob.data(), blob.size()));
    return fingerprint_is_vinfast(cmsg.getRoot<cereal::CarParams>().getCarFingerprint().cStr());
  } catch (...) {
    return false;
  }
}

static bool vinfast_harness_from_params(Params &params) {
  const std::string bundle = params.get("CarPlatformBundle");
  if (bundle.find("VINFAST_") != std::string::npos || bundle.find("vinfast") != std::string::npos) {
    return true;
  }
  for (const char *key : {"CarParams", "CarParamsCache", "CarParamsPersistent", "CarParamsPrevRoute"}) {
    if (car_params_blob_is_vinfast(params.get(key))) {
      return true;
    }
  }
  return false;
}

bool check_all_connected(const std::vector<Panda *> &pandas) {
  for (const auto& panda : pandas) {
    if (!panda->connected()) {
      do_exit = true;
      return false;
    }
  }
  return true;
}

bool process_mads_heartbeat(SubMaster *sm) {
  if (!sm->allAliveAndValid({"selfdriveStateSP", "carParams"})) {
    return false;
  }
  const int &alt_exp = (*sm)["carParams"].getCarParams().getAlternativeExperience();
  const bool disengage_lateral_on_brake = (alt_exp & ALT_EXP_MADS_DISENGAGE_LATERAL_ON_BRAKE) != 0;

  const auto &mads = (*sm)["selfdriveStateSP"].getSelfdriveStateSP().getMads();
  const bool heartbeat_type = disengage_lateral_on_brake ? mads.getActive() : mads.getEnabled();

  const bool engaged = sm->allAliveAndValid({"selfdriveStateSP"}) && heartbeat_type;

  return engaged;
}

Panda *connect(std::string serial="", uint32_t index=0) {
  std::unique_ptr<Panda> panda;
  try {
    panda = std::make_unique<Panda>(serial, (index * PANDA_BUS_OFFSET));
  } catch (std::exception &e) {
    return nullptr;
  }

  // common panda config
  if (getenv("BOARDD_LOOPBACK")) {
    panda->set_loopback(true);
  }
  //panda->enable_deepsleep();

  for (int i = 0; i < PANDA_BUS_CNT; i++) {
    panda->set_can_fd_auto(i, true);
  }

  bool is_supported_panda = std::find(SUPPORTED_PANDA_TYPES.begin(), SUPPORTED_PANDA_TYPES.end(), panda->hw_type) != SUPPORTED_PANDA_TYPES.end();

  if (!is_supported_panda) {
    LOGW("panda %s is not supported (hw_type: %i), skipping firmware check...", panda->hw_serial().c_str(), static_cast<uint16_t>(panda->hw_type));
    return panda.release();
  }

  if (!panda->up_to_date() && !getenv("BOARDD_SKIP_FW_CHECK")) {
    throw std::runtime_error("Panda firmware out of date. Run pandad.py to update.");
  }

  return panda.release();
}

void can_send_thread(std::vector<Panda *> pandas, bool fake_send) {
  util::set_thread_name("pandad_can_send");

  AlignedBuffer aligned_buf;
  std::unique_ptr<Context> context(Context::create());
  // Must match PubMaster queue_size for sendcan (see cereal/services.py); default 1MB here corrupts msgq vs 2MB publisher.
  std::unique_ptr<SubSocket> subscriber(SubSocket::create(context.get(), "sendcan", "127.0.0.1", false, true,
                                                          services.at("sendcan").queue_size));
  assert(subscriber != NULL);
  subscriber->setTimeout(100);

  // run as fast as messages come in
  while (!do_exit && check_all_connected(pandas)) {
    std::unique_ptr<Message> msg(subscriber->receive());
    if (!msg) {
      continue;
    }

    capnp::FlatArrayMessageReader cmsg(aligned_buf.align(msg.get()));
    cereal::Event::Reader event = cmsg.getRoot<cereal::Event>();

    // Match clock with Python can_list_to_can_capnp (time.monotonic -> CLOCK_MONOTONIC), not CLOCK_BOOTTIME.
    const uint64_t mono_nanos = nanos_monotonic();
    const int64_t age_ns = (int64_t)mono_nanos - (int64_t)event.getLogMonoTime();
    // Don't send if older than 1 second (signed avoids uint64 underflow if logMonoTime is slightly ahead)
    if (age_ns >= 0 && age_ns < (int64_t)1e9 && !fake_send) {
      for (const auto& panda : pandas) {
        LOGT("sending sendcan to panda: %s", (panda->hw_serial()).c_str());
        panda->can_send(event.getSendcan());
        LOGT("sendcan sent to panda: %s", (panda->hw_serial()).c_str());
      }
    } else {
      LOGE("sendcan too old to send: mono_ns=%" PRIu64 ", logMonoTime=%" PRIu64 ", age_ns=%" PRId64,
           mono_nanos, event.getLogMonoTime(), age_ns);
    }
  }
}

// watch: climate/button frames from the red panda's CAN0 (src == watch_bus) go to vf_comfort's StateWatch too
void can_recv(std::vector<Panda *> &pandas, PubMaster *pm, vf_comfort::StateWatch *watch = nullptr, long watch_bus = -1) {
  static std::vector<can_frame> raw_can_data;
  {
    bool comms_healthy = true;
    raw_can_data.clear();
    for (const auto& panda : pandas) {
      comms_healthy &= panda->can_receive(raw_can_data);
    }

    MessageBuilder msg;
    auto evt = msg.initEvent();
    evt.setValid(comms_healthy);
    auto canData = evt.initCan(raw_can_data.size());
    for (size_t i = 0; i < raw_can_data.size(); ++i) {
      canData[i].setAddress(raw_can_data[i].address);
      canData[i].setDat(kj::arrayPtr((uint8_t*)raw_can_data[i].dat.data(), raw_can_data[i].dat.size()));
      canData[i].setSrc(raw_can_data[i].src);
      if (watch != nullptr && raw_can_data[i].src == watch_bus && vf_comfort::StateWatch::wanted(raw_can_data[i].address)) {
        const std::string &d = raw_can_data[i].dat;
        watch->feed(raw_can_data[i].address, (const uint8_t *)d.data(), d.size(), nanos_since_boot() * 1e-9);
      }
    }
    pm->send("can", msg);
  }
}

void fill_panda_state(cereal::PandaState::Builder &ps, cereal::PandaState::PandaType hw_type, const health_t &health) {
  ps.setVoltage(health.voltage_pkt);
  ps.setCurrent(health.current_pkt);
  ps.setUptime(health.uptime_pkt);
  ps.setSafetyTxBlocked(health.safety_tx_blocked_pkt);
  ps.setSafetyRxInvalid(health.safety_rx_invalid_pkt);
  ps.setIgnitionLine(health.ignition_line_pkt);
  ps.setIgnitionCan(health.ignition_can_pkt);
  ps.setControlsAllowed(health.controls_allowed_pkt);
  ps.setControlsAllowedLateral(health.controls_allowed_lateral_pkt);
  ps.setTxBufferOverflow(health.tx_buffer_overflow_pkt);
  ps.setRxBufferOverflow(health.rx_buffer_overflow_pkt);
  ps.setPandaType(hw_type);
  ps.setSafetyModel(cereal::CarParams::SafetyModel(health.safety_mode_pkt));
  ps.setSafetyParam(health.safety_param_pkt);
  ps.setFaultStatus(cereal::PandaState::FaultStatus(health.fault_status_pkt));
  ps.setPowerSaveEnabled((bool)(health.power_save_enabled_pkt));
  ps.setHeartbeatLost((bool)(health.heartbeat_lost_pkt));
  ps.setAlternativeExperience(health.alternative_experience_pkt);
  ps.setHarnessStatus(cereal::PandaState::HarnessStatus(health.car_harness_status_pkt));
  ps.setInterruptLoad(health.interrupt_load_pkt);
  ps.setFanPower(health.fan_power);
  ps.setSafetyRxChecksInvalid((bool)(health.safety_rx_checks_invalid_pkt));
  ps.setSpiErrorCount(health.spi_error_count_pkt);
  ps.setSbu1Voltage(health.sbu1_voltage_mV / 1000.0f);
  ps.setSbu2Voltage(health.sbu2_voltage_mV / 1000.0f);
}

void fill_panda_can_state(cereal::PandaState::PandaCanState::Builder &cs, const can_health_t &can_health) {
  cs.setBusOff((bool)can_health.bus_off);
  cs.setBusOffCnt(can_health.bus_off_cnt);
  cs.setErrorWarning((bool)can_health.error_warning);
  cs.setErrorPassive((bool)can_health.error_passive);
  cs.setLastError(cereal::PandaState::PandaCanState::LecErrorCode(can_health.last_error));
  cs.setLastStoredError(cereal::PandaState::PandaCanState::LecErrorCode(can_health.last_stored_error));
  cs.setLastDataError(cereal::PandaState::PandaCanState::LecErrorCode(can_health.last_data_error));
  cs.setLastDataStoredError(cereal::PandaState::PandaCanState::LecErrorCode(can_health.last_data_stored_error));
  cs.setReceiveErrorCnt(can_health.receive_error_cnt);
  cs.setTransmitErrorCnt(can_health.transmit_error_cnt);
  cs.setTotalErrorCnt(can_health.total_error_cnt);
  cs.setTotalTxLostCnt(can_health.total_tx_lost_cnt);
  cs.setTotalRxLostCnt(can_health.total_rx_lost_cnt);
  cs.setTotalTxCnt(can_health.total_tx_cnt);
  cs.setTotalRxCnt(can_health.total_rx_cnt);
  cs.setTotalFwdCnt(can_health.total_fwd_cnt);
  cs.setCanSpeed(can_health.can_speed);
  cs.setCanDataSpeed(can_health.can_data_speed);
  cs.setCanfdEnabled(can_health.canfd_enabled);
  cs.setBrsEnabled(can_health.brs_enabled);
  cs.setCanfdNonIso(can_health.canfd_non_iso);
  cs.setIrq0CallRate(can_health.irq0_call_rate);
  cs.setIrq1CallRate(can_health.irq1_call_rate);
  cs.setIrq2CallRate(can_health.irq2_call_rate);
  cs.setCanCoreResetCnt(can_health.can_core_reset_cnt);
}

std::optional<bool> send_panda_states(PubMaster *pm, const std::vector<Panda *> &pandas, bool close_relay, bool spoofing_started, bool always_offroad, bool mask_vinfast_harness_ignition, int hold_panda = -1) {
  bool ignition_local = false;
  const uint32_t pandas_cnt = pandas.size();

  // build msg
  MessageBuilder msg;
  auto evt = msg.initEvent();
  auto pss = evt.initPandaStates(pandas_cnt);

  std::vector<health_t> pandaStates;
  pandaStates.reserve(pandas_cnt);

  std::vector<std::array<can_health_t, PANDA_CAN_CNT>> pandaCanStates;
  pandaCanStates.reserve(pandas_cnt);

  const bool red_panda_comma_three = (pandas.size() == 2) &&
                                     (pandas[0]->hw_type == cereal::PandaState::PandaType::DOS) &&
                                     (pandas[1]->hw_type == cereal::PandaState::PandaType::RED_PANDA);

  for (const auto& panda : pandas){
    auto health_opt = panda->get_state();
    if (!health_opt) {
      return std::nullopt;
    }

    health_t health = *health_opt;

    std::array<can_health_t, PANDA_CAN_CNT> can_health{};
    for (uint32_t i = 0; i < PANDA_CAN_CNT; i++) {
      auto can_health_opt = panda->get_can_state(i);
      if (!can_health_opt) {
        return std::nullopt;
      }
      can_health[i] = *can_health_opt;
    }
    pandaCanStates.push_back(can_health);

    if (spoofing_started) {
      health.ignition_line_pkt = 1;
    }

    // on comma three setups with a red panda, the dos can
    // get false positive ignitions due to the harness box
    // without a harness connector, so ignore it
    if (red_panda_comma_three && (panda->hw_type == cereal::PandaState::PandaType::DOS)) {
      health.ignition_line_pkt = 0;
    }

    // VinFast harness taps FCAM/KL30 power, not KL15 — use CAN ignition only
    if (mask_vinfast_harness_ignition) {
      health.ignition_line_pkt = 0;
    }

    ignition_local |= ((health.ignition_line_pkt != 0) || (health.ignition_can_pkt != 0)) && !always_offroad;

    pandaStates.push_back(health);
  }

  for (uint32_t i = 0; i < pandas_cnt; i++) {
    auto panda = pandas[i];
    const auto &health = pandaStates[i];

    // SILENT -> NO_OUTPUT was meant to wake buses for fingerprinting; doing it while onroad fights
    // PandaSafety::configureSafetyMode (same tick we may apply vinfast). Only do this offroad.
    // vf_comfort_can: the red panda is on allOutput on purpose for ~0.5 s while it sends a climate request
    const bool hold = ((int)i == hold_panda);
    if (!hold && close_relay && health.safety_mode_pkt == (uint8_t)(cereal::CarParams::SafetyModel::SILENT)) {
      panda->set_safety_model(cereal::CarParams::SafetyModel::NO_OUTPUT);
    }

    bool power_save_desired = close_relay && (!ignition_local);
    if (health.power_save_enabled_pkt != power_save_desired) {
      panda->set_power_saving(power_save_desired);
    }

    // NO_OUTPUT when offroad and not driving (!IsOnroad && !deviceState.started).
    bool should_close_relay = always_offroad || close_relay;
    if (!hold && should_close_relay && (health.safety_mode_pkt != (uint8_t)(cereal::CarParams::SafetyModel::NO_OUTPUT))) {
      panda->set_safety_model(cereal::CarParams::SafetyModel::NO_OUTPUT);
    }

    if (!panda->comms_healthy()) {
      evt.setValid(false);
    }

    auto ps = pss[i];
    fill_panda_state(ps, panda->hw_type, health);

    auto cs = std::array{ps.initCanState0(), ps.initCanState1(), ps.initCanState2()};
    for (uint32_t j = 0; j < PANDA_CAN_CNT; j++) {
      fill_panda_can_state(cs[j], pandaCanStates[i][j]);
    }

    // Convert faults bitset to capnp list
    std::bitset<sizeof(health.faults_pkt) * 8> fault_bits(health.faults_pkt);
    auto faults = ps.initFaults(fault_bits.count());

    size_t j = 0;
    for (size_t f = size_t(cereal::PandaState::FaultType::RELAY_MALFUNCTION);
         f <= size_t(cereal::PandaState::FaultType::HEARTBEAT_LOOP_WATCHDOG); f++) {
      if (fault_bits.test(f)) {
        faults.set(j, cereal::PandaState::FaultType(f));
        j++;
      }
    }
  }

  pm->send("pandaStates", msg);
  return ignition_local;
}

void send_peripheral_state(Panda *panda, PubMaster *pm) {
  // build msg
  MessageBuilder msg;
  auto evt = msg.initEvent();
  evt.setValid(panda->comms_healthy());

  auto ps = evt.initPeripheralState();
  ps.setPandaType(panda->hw_type);

  double read_time = millis_since_boot();
  ps.setVoltage(Hardware::get_voltage());
  ps.setCurrent(Hardware::get_current());
  read_time = millis_since_boot() - read_time;
  if (read_time > 50) {
    LOGW("reading hwmon took %lfms", read_time);
  }

  // fall back to panda's voltage and current measurement
  if (ps.getVoltage() == 0 && ps.getCurrent() == 0) {
    auto health_opt = panda->get_state();
    if (health_opt) {
      health_t health = *health_opt;
      ps.setVoltage(health.voltage_pkt);
      ps.setCurrent(health.current_pkt);
    }
  }

  uint16_t fan_speed_rpm = panda->get_fan_speed();
  ps.setFanSpeedRpm(fan_speed_rpm);

  pm->send("peripheralState", msg);
}

// 683068420a0d15ba 00000077/7b/7c: the dongle was still absent 90 s after boot and
// appeared at the offroad rescan. While nothing is engaged, a restart costs no control.
static constexpr double USB_PANDA_ONROAD_SCAN_PERIOD_MS = 500.0;
// pandad.py can drop a panda that Panda::list() still reports, so every restart would
// find it again. The stamp outlives this process, so that loop runs at most this often.
static constexpr double USB_PANDA_ONROAD_RECONNECT_MIN_MS = 30000.0;
static const char USB_PANDA_RECONNECT_STAMP[] = "/dev/shm/pandad_usb_reconnect";

static bool reconnect_if_new_usb_panda(const std::vector<std::string> &connected_serials) {
  for (std::string &s : Panda::list(true)) {
    if (!std::count(connected_serials.begin(), connected_serials.end(), s)) {
      LOGW("Reconnecting to new panda: %s", s.c_str());
      do_exit = true;
      return true;
    }
  }
  return false;
}

static bool onroad_reconnect_allowed(double now) {
  const std::string stamp = util::read_file(USB_PANDA_RECONNECT_STAMP);
  if (stamp.empty()) {
    return true;
  }
  const double last = std::atof(stamp.c_str());
  return last > now || now - last >= USB_PANDA_ONROAD_RECONNECT_MIN_MS;
}

static void onroad_scan_for_usb_panda(const std::vector<std::string> &connected_serials) {
  static double next_scan = 0.0;
  const double now = millis_since_boot();
  if (now < next_scan) {
    return;
  }
  next_scan = now + USB_PANDA_ONROAD_SCAN_PERIOD_MS;
  if (!onroad_reconnect_allowed(now)) {
    return;
  }
  if (reconnect_if_new_usb_panda(connected_serials)) {
    const std::string stamp = std::to_string(now);
    util::write_file(USB_PANDA_RECONNECT_STAMP, stamp.data(), stamp.size(), O_WRONLY | O_CREAT | O_TRUNC);
  }
}

void process_panda_state(std::vector<Panda *> &pandas, PubMaster *pm, bool engaged, bool engaged_mads, bool close_relay, bool spoofing_started, bool always_offroad, bool mask_vinfast_harness_ignition, int hold_panda = -1) {
  std::vector<std::string> connected_serials;
  for (Panda *p : pandas) {
    connected_serials.push_back(p->hw_serial());
  }

  {
    auto ignition_opt = send_panda_states(pm, pandas, close_relay, spoofing_started, always_offroad, mask_vinfast_harness_ignition, hold_panda);
    if (!ignition_opt) {
      LOGE("Failed to get ignition_opt");
      return;
    }

    // check if we should have pandad reconnect
    if (!ignition_opt.value()) {
      bool comms_healthy = true;
      for (const auto &panda : pandas) {
        comms_healthy &= panda->comms_healthy();
      }

      if (!comms_healthy) {
        LOGE("Reconnecting, communication to pandas not healthy");
        do_exit = true;

      } else {
        reconnect_if_new_usb_panda(connected_serials);
      }
    } else if (!engaged && !engaged_mads) {
      onroad_scan_for_usb_panda(connected_serials);
    }

    for (const auto &panda : pandas) {
      panda->send_heartbeat(engaged, engaged_mads);
    }
  }
}

void process_peripheral_state(Panda *panda, PubMaster *pm, bool no_fan_control) {
  static SubMaster sm({"deviceState", "driverCameraState"});

  static uint64_t last_driver_camera_t = 0;
  static uint16_t prev_fan_speed = 999;
  static int ir_pwr = 0;
  static int prev_ir_pwr = 999;

  static FirstOrderFilter integ_lines_filter(0, 30.0, 0.05);

  {
    sm.update(0);
    if (sm.updated("deviceState") && !no_fan_control) {
      // Fan speed
      uint16_t fan_speed = sm["deviceState"].getDeviceState().getFanSpeedPercentDesired();
      if (fan_speed != prev_fan_speed || sm.frame % 100 == 0) {
        panda->set_fan_speed(fan_speed);
        prev_fan_speed = fan_speed;
      }
    }

    if (sm.updated("driverCameraState")) {
      auto event = sm["driverCameraState"];
      int cur_integ_lines = event.getDriverCameraState().getIntegLines();

      cur_integ_lines = integ_lines_filter.update(cur_integ_lines);
      last_driver_camera_t = event.getLogMonoTime();

      if (cur_integ_lines <= CUTOFF_IL) {
        ir_pwr = 0;
      } else if (cur_integ_lines > SATURATE_IL) {
        ir_pwr = 100;
      } else {
        ir_pwr = 100 * (cur_integ_lines - CUTOFF_IL) / (SATURATE_IL - CUTOFF_IL);
      }
    }

    // Disable IR on input timeout
    if (nanos_since_boot() - last_driver_camera_t > 1e9) {
      ir_pwr = 0;
    }

    if (ir_pwr != prev_ir_pwr || sm.frame % 100 == 0) {
      int16_t ir_panda = util::map_val(ir_pwr, 0, 100, 0, MAX_IR_PANDA_VAL);
      panda->set_ir_pwr(ir_panda);
      Hardware::set_ir_power(ir_pwr);
      prev_ir_pwr = ir_pwr;
    }
  }
}

// ---- vf_comfort_can: VF9 climate requests on the red panda (see vf_comfort_can.h) ----
namespace {

const char *kComfortEnable = "/data/qmpilot/VfComfortCan";       // "1" = on; missing = off
const char *kComfortRequest = "/dev/shm/vf_comfort_can";          // "<addr hex> <payload hex>"
const char *kComfortResult = "/dev/shm/vf_comfort_can.result";    // outcome, for the bot
const char *kComfortState = "/dev/shm/vf_comfort_state";          // StateWatch::render(), for vf9-comma-tools/comfort

bool comfort_enabled() {
  std::ifstream f(kComfortEnable);
  std::string v;
  return f && std::getline(f, v) && !v.empty() && v[0] == '1';
}

void comfort_result(const std::string &text) {
  const std::string tmp = std::string(kComfortResult) + ".tmp";
  {
    std::ofstream f(tmp, std::ios::trunc);
    f << text << "\n";
  }
  std::rename(tmp.c_str(), kComfortResult);
}

void comfort_write_state(vf_comfort::StateWatch &watch, double now) {
  const std::string tmp = std::string(kComfortState) + ".tmp";
  {
    std::ofstream f(tmp, std::ios::trunc);
    f << watch.render(now);
  }
  std::rename(tmp.c_str(), kComfortState);
}

// Called at 10 Hz: take a waiting request, if any.
void comfort_poll(vf_comfort::Sender &sender, bool enabled, double now) {
  struct stat st;
  if (stat(kComfortRequest, &st) != 0) return;
  std::string text;
  {
    std::ifstream f(kComfortRequest);
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
  }
  std::remove(kComfortRequest);
  vf_comfort::Frame frame;
  std::string why;
  if (!enabled) {
    why = "tắt (/data/qmpilot/VfComfortCan khác 1)";
  } else if (vf_comfort::parse_request(text, &frame, &why) && sender.request(frame, now, &why)) {
    LOGW("vf_comfort_can: sending %s", vf_comfort::describe(frame).c_str());
    comfort_result("ok " + vf_comfort::describe(frame));
    return;
  }
  LOGW("vf_comfort_can: refused (%s): %s", why.c_str(), text.c_str());
  comfort_result("refused " + why);
}

}  // namespace

void pandad_run(std::vector<Panda *> &pandas) {
  const bool no_fan_control = getenv("NO_FAN_CONTROL") != nullptr;
  const bool spoofing_started = getenv("STARTED") != nullptr;
  const bool fake_send = getenv("FAKESEND") != nullptr;

  // Start the CAN send thread
  std::thread send_thread(can_send_thread, pandas, fake_send);

  Params params;
  // Default 100 Hz; raise with PANDAD_MAIN_HZ (e.g. 200) if CAN RX is bursty (SPI/USB).
  const float main_hz = std::clamp(util::getenv("PANDAD_MAIN_HZ", 100.0f), 50.0f, 400.0f);
  const int peripheral_div = std::max(1, (int)std::lround(main_hz / 20.0));
  const int panda_state_div = std::max(1, (int)std::lround(main_hz / 10.0));
  const int peripheral_state_div = std::max(1, (int)std::lround(main_hz / 2.0));
  RateKeeper rk("pandad", main_hz);
  SubMaster sm({"selfdriveState", "selfdriveStateSP", "carParams", "carParamsSP", "deviceState"});
  PubMaster pm({"can", "pandaStates", "peripheralState"});
  PandaSafety panda_safety(pandas);
  panda_safety.applyCanFdFromStoredParams();
  Panda *peripheral_panda = pandas[0];
  bool engaged = false;
  bool engaged_mads = false;
  bool apply_car_safety = false;
  bool always_offroad = false;

  // vf_comfort_can: only with a red panda as the second panda (bus 4 = its CAN0)
  Panda *comfort_panda = nullptr;
  if (pandas.size() > 1 && (pandas[1]->hw_type == cereal::PandaState::PandaType::RED_PANDA ||
                            pandas[1]->hw_type == cereal::PandaState::PandaType::RED_PANDA_V2)) {
    comfort_panda = pandas[1];
  }
  vf_comfort::Sender comfort;
  vf_comfort::StateWatch comfort_watch;
  bool comfort_on = false;
  bool comfort_onroad = false;
  vf_comfort::Io comfort_io;
  comfort_io.set_safety_mode = [&](uint8_t m) {
    comfort_panda->set_safety_model((cereal::CarParams::SafetyModel)m);
  };
  // where pandad keeps the red panda: silent onroad (no SafetyConfig for it), noOutput offroad
  comfort_io.resting_mode = [&]() { return comfort_onroad ? vf_comfort::kSilent : vf_comfort::kNoOutput; };
  comfort_io.send = [&](const vf_comfort::Frame &f) {
    MessageBuilder cmsg;
    auto list = cmsg.initEvent().initSendcan(1);
    list[0].setAddress(f.addr);
    list[0].setDat(kj::arrayPtr(f.dat.data(), f.dat.size()));
    list[0].setSrc(comfort_panda->bus_offset);  // the red panda's CAN0
    comfort_panda->can_send(list.asReader());
  };

  // Main loop: receive CAN data and process states
  while (!do_exit && check_all_connected(pandas)) {
    can_recv(pandas, &pm, comfort_panda != nullptr ? &comfort_watch : nullptr,
             comfort_panda != nullptr ? (long)comfort_panda->bus_offset : -1L);

    // Process peripheral state at ~20 Hz (divisor scales with PANDAD_MAIN_HZ)
    if (rk.frame() % peripheral_div == 0) {
      process_peripheral_state(peripheral_panda, &pm, no_fan_control);
    }

    // Process panda state at ~10 Hz
    if (rk.frame() % panda_state_div == 0) {
      sm.update(0);
      engaged = sm.allAliveAndValid({"selfdriveState"}) && sm["selfdriveState"].getSelfdriveState().getEnabled();
      engaged_mads = process_mads_heartbeat(&sm);
      if (comfort_panda != nullptr) {
        const bool mads_active = sm.allAliveAndValid({"selfdriveStateSP"}) &&
                                 sm["selfdriveStateSP"].getSelfdriveStateSP().getMads().getActive();
        comfort_watch.set_engaged(engaged, mads_active, nanos_since_boot() * 1e-9);
      }
      const bool params_is_onroad = params.getBool("IsOnroad");
      const bool stack_started = sm.allAliveAndValid({"deviceState"}) && sm["deviceState"].getDeviceState().getStarted();
      always_offroad = panda_safety.getOffroadMode();

      // Offroad parked: NO_OUTPUT. Onroad driving: apply CarParams safety (vinfast).
      const bool close_relay = always_offroad || (!params_is_onroad && !stack_started);
      apply_car_safety = params_is_onroad || stack_started;

      // Apply CarParams safety before relay/NO_OUTPUT (vinfast must land before offroad close_relay).
      panda_safety.configureSafetyMode(apply_car_safety);

      bool mask_vinfast_harness_ignition = false;
      if (sm.allAliveAndValid({"carParams"})) {
        mask_vinfast_harness_ignition = fingerprint_is_vinfast(sm["carParams"].getCarParams().getCarFingerprint().cStr());
      }
      if (!mask_vinfast_harness_ignition) {
        mask_vinfast_harness_ignition = vinfast_harness_from_params(params);
      }

      comfort_onroad = apply_car_safety && !close_relay;
      if (comfort_panda != nullptr) {
        if (rk.frame() % (panda_state_div * 10) == 0) comfort_on = comfort_enabled();  // ~1 Hz
        comfort_poll(comfort, comfort_on, nanos_since_boot() * 1e-9);
        const double comfort_now = nanos_since_boot() * 1e-9;
        if (comfort_watch.due(comfort_now)) comfort_write_state(comfort_watch, comfort_now);
      }
      process_panda_state(pandas, &pm, engaged, engaged_mads, close_relay, spoofing_started, always_offroad, mask_vinfast_harness_ignition,
                          (comfort_panda != nullptr && comfort.active()) ? 1 : -1);
    }

    if (comfort_panda != nullptr) {
      comfort.tick(nanos_since_boot() * 1e-9, comfort_io);
    }

    // Send out peripheralState at ~2 Hz
    if (rk.frame() % peripheral_state_div == 0) {
      send_peripheral_state(peripheral_panda, &pm);
    }

    // Forward logs from pandas to cloudlog if available
    for (auto *panda : pandas) {
      std::string log = panda->serial_read();
      if (!log.empty()) {
        if (log.find("Register 0x") != std::string::npos) {
          // Log register divergent faults as errors
          LOGE("%s", log.c_str());
        } else {
          LOGD("%s", log.c_str());
        }
      }
    }

    rk.keepTime();
  }

  // Close relay on exit to prevent a fault
  if (apply_car_safety && !engaged) {
    for (auto &p : pandas) {
      if (p->connected()) {
        p->set_safety_model(cereal::CarParams::SafetyModel::NO_OUTPUT);
      }
    }
  }

  send_thread.join();
}

void pandad_main_thread(std::vector<std::string> serials) {
  if (serials.size() == 0) {
    serials = Panda::list();

    if (serials.size() == 0) {
      LOGW("no pandas found, exiting");
      return;
    }
  }

  std::string serials_str;
  for (int i = 0; i < serials.size(); i++) {
    serials_str += serials[i];
    if (i < serials.size() - 1) serials_str += ", ";
  }
  LOGW("connecting to pandas: %s", serials_str.c_str());

  // connect to all provided serials
  std::vector<Panda *> pandas;
  for (int i = 0; i < serials.size() && !do_exit; /**/) {
    Panda *p = connect(serials[i], i);
    if (!p) {
      util::sleep_for(100);
      continue;
    }

    pandas.push_back(p);
    ++i;
  }

  if (!do_exit) {
    LOGW("connected to all pandas");
    pandad_run(pandas);
  }

  for (Panda *panda : pandas) {
    delete panda;
  }
}
