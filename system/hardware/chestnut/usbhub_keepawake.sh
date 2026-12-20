#!/bin/bash
# The Genesys hub drops its upstream link if it is allowed to autosuspend
# or enter U1/U2. Keep the external buses awake. Do not cycle port power.
set +e
for d in /sys/bus/usb/devices/usb3 /sys/bus/usb/devices/usb4 \
         /sys/bus/usb/devices/3-1 /sys/bus/usb/devices/4-1 \
         /sys/bus/usb/devices/3-1.* /sys/bus/usb/devices/4-1.*; do
  [ -e "$d/power/control" ] || continue
  echo on | sudo tee "$d/power/control" >/dev/null
done
for p in /sys/bus/usb/devices/4-1:1.0/4-1-port*; do
  [ -e "$p/usb3_lpm_permit" ] || continue
  echo 0 | sudo tee "$p/usb3_lpm_permit" >/dev/null
done
