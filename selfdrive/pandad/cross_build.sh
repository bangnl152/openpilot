#!/usr/bin/env bash
# Cross-build selfdrive/pandad/pandad for the comma (aarch64, AGNOS / Ubuntu 24.04) on an x86_64 Ubuntu 24.04 box,
# the way the shipped binary is built (off-device: capnp/kj static, libusb + libzmq dynamic).
#
#   sudo dpkg --add-architecture arm64   # + an arm64 ports.ubuntu.com source
#   sudo apt-get install g++-aarch64-linux-gnu libusb-1.0-0-dev:arm64 libzmq3-dev:arm64 libcapnp-dev:arm64
#   selfdrive/pandad/cross_build.sh [out]        (default: selfdrive/pandad/pandad)
#
# The repo has no panda/board/can.h, can_declarations.h, comms_definitions.h nor third_party/json11: they are fetched
# into a cache dir (panda at a7f31bd = last commit with PANDA_BUS_CNT, CAN_PACKET_VERSION 4; health.h stays the
# repo's own, which matches the shipped firmware). Check after a build: function declaration lines (DWARF) and
# struct sizes (health_t 0x3b, can_health_t 0x40) the same as the binary it replaces.
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$R/selfdrive/pandad/pandad}"
C="${PANDAD_BUILD_CACHE:-/tmp/pandad_cross}"
PANDA_REV=a7f31bdbcc019596a5b918825ebb6040e196fe3d
mkdir -p "$C/hdr/panda/board" "$C/json11" "$C/obj"
for f in can.h can_declarations.h comms_definitions.h; do
  [ -s "$C/hdr/panda/board/$f" ] || curl -sSfL "https://raw.githubusercontent.com/commaai/panda/$PANDA_REV/board/$f" -o "$C/hdr/panda/board/$f"
done
cp "$R/panda/board/health.h" "$C/hdr/panda/board/health.h"
for f in json11.cpp json11.hpp; do
  [ -s "$C/json11/$f" ] || curl -sSfL "https://raw.githubusercontent.com/dropbox/json11/master/$f" -o "$C/json11/$f"
done
[ -f "$R/cereal/services.h" ] || python3 "$R/cereal/services.py" > "$R/cereal/services.h"

CXX=aarch64-linux-gnu-g++
FLAGS=(-std=c++17 -O2 -g -fPIC -DQCOM2 -D__TICI__ -DSUNNYPILOT -mcpu=cortex-a57 -w
       "-fmacro-prefix-map=$R/=" "-fdebug-prefix-map=$R/="
       -I"$C/hdr" -I"$R" -I"$R/msgq_repo" -I"$R/msgq" -I"$R/opendbc_repo" -I"$R/panda" -I"$C/json11" -I"$C" -I"$R/cereal/gen/cpp")
SRC=(selfdrive/pandad/main.cc selfdrive/pandad/pandad.cc selfdrive/pandad/panda_safety.cc
     selfdrive/pandad/panda.cc selfdrive/pandad/panda_comms.cc selfdrive/pandad/spi.cc
     common/params.cc common/swaglog.cc common/util.cc common/ratekeeper.cc
     msgq_repo/msgq/ipc.cc msgq_repo/msgq/event.cc msgq_repo/msgq/impl_msgq.cc msgq_repo/msgq/impl_fake.cc
     msgq_repo/msgq/msgq.cc cereal/messaging/socketmaster.cc
     cereal/gen/cpp/log.capnp.c++ cereal/gen/cpp/car.capnp.c++ cereal/gen/cpp/deprecated.capnp.c++
     cereal/gen/cpp/custom.capnp.c++)
for f in common/watchdog.cc selfdrive/pandad/vf_comfort_can.cc; do [ -f "$R/$f" ] && SRC+=("$f"); done

rm -f "$C"/obj/*.o
cd "$R"
pids=()
OBJS=()
for s in "${SRC[@]}"; do
  o="$C/obj/$(echo "$s" | tr '/' '_').o"
  OBJS+=("$o")
  "$CXX" "${FLAGS[@]}" -c "$s" -o "$o" & pids+=($!)
done
"$CXX" "${FLAGS[@]}" -c "$C/json11/json11.cpp" -o "$C/obj/json11.o" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
"$CXX" -static-libstdc++ -static-libgcc -o "$OUT" "${OBJS[@]}" "$C/obj/json11.o" -L/usr/lib/aarch64-linux-gnu \
  -Wl,-Bstatic -lcapnp -lkj -Wl,-Bdynamic -lusb-1.0 -lzmq -lpthread -lrt
echo "built $OUT"
