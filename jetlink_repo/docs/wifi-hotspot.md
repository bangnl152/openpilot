# A phone over its Wi-Fi hotspot

The big model on an iPhone that the comma reaches over the phone's Personal
Hotspot instead of a USB cable. It leaves the comma's USB-C port to whatever
else needs it (a red panda on a hub, for one), and the comma joins the
hotspot it would join anyway for its own internet.

It works, and it is less steady than a cable: a hotspot carries a 393 KB frame
20 times a second in about 15 ms with stalls, and a frame back later than
46 ms is held (the previous plan published again). What this branch adds
for it, and why, is below; the numbers come from drives on an iPhone 16 Pro
Max running Cinque Terre V2.

## Setting it up

On the phone (Jetlink 0.10.4 or later):

1. Settings > Personal Hotspot on, **Maximize Compatibility off** (5 GHz).
2. In Jetlink's Settings, under **Wi-Fi**, turn on **Connect over Wi-Fi**.
   Leave **Compress Frames** on.
3. Pick the model on the comma, then load the same one in the app and run it
   with **Neural Engine Only** if the app offers it: V2 ran 24 ms a frame
   there against 51 on the Neural Engine and the GPU.
4. Settings > Display & Brightness > **Auto-Lock: Never** while driving. A
   locked phone suspends the app, and the comma sees a link that answers
   nothing.

On the comma, over SSH:

```sh
# Wi-Fi: modeld dials the phone, and the USB port is left alone
printf 3 > /data/params/d/JetlinkLink
```

The comma must be on the phone's hotspot (Settings > Network on the comma, or
`nmcli`). With no dial file modeld finds the phone itself: the newest beacon
an Android phone's app sends on the comma's network (UDP 5598, see
[the Android app](android-app.md#over-wi-fi)), else the gateway on `wlan0`,
which is the phone on its own hotspot (an iPhone's is always
`172.20.10.1:5599`), else `172.20.10.1:5599`. An iPhone sends no beacons
(sending broadcasts takes an entitlement Apple grants on request), so on a
network where it is not the gateway, a car's router, name it in
`/data/jetlink_tcp_server`, one line, as for a LAN with static addresses (the
fallback when a hotspot cannot keep up):

```sh
echo wlan0 > /data/jetlink_tcp_server          # the default gateway on wlan0
echo 192.168.61.2 > /data/jetlink_tcp_server   # or a host, :port optional (5599)
```

A server named there also makes a setting of 1 (USB) or 2 (iOS) read as
Wi-Fi: an older comma side read this file with the link set to iOS, and an
update must not start holding the port. Remove the file to go back.

### Wi-Fi power save on the comma

The comma's Wi-Fi sleeps between beacons by default (NetworkManager's
`wifi.powersave = 3`), which adds latency to a link that needs it least.
Jetlink does not change the comma's network profiles. To turn power save off
for the hotspot's connection only, once:

```sh
nmcli -t -f NAME,UUID,TYPE con show | grep wireless   # find the hotspot's connection
sudo nmcli con modify <UUID> 802-11-wireless.powersave 2   # 2 = disable
sudo nmcli con up <UUID>                                  # reconnects: do it parked
```

It survives a reboot (AGNOS keeps the profiles under /data). Undo it with
`802-11-wireless.powersave 0` (the global default).

## What Jetlink does differently over Wi-Fi

Each of these applies only while the setting is Wi-Fi (or the dial file names
a server); USB and a phone's cable are unchanged.

- **Compressed frames.** With **Compress Frames** on, the app lists
  `zstd-hdelta` in its hello and the comma sends each frame's image as row
  deltas, zstd level 1, in 2 chunks on 2 threads: 2.57x on real drive frames
  (150 KB), about 5 ms of the comma's CPU. The comma needs the `zstandard`
  package; without it, or with the app's toggle off, frames go plain.
  [Link protocol](link-protocol.md): `Flag.COMPRESSED`.
- **A short retransmit timeout.** Before each dial, modeld has root give the
  route to the phone `rto_min 60ms quickack 1` (`jetlink-root.sh wifi tune`).
  Linux otherwise resends a lost segment after 200 ms at the least, one lost
  packet turned into four held frames. 60 ms rather than 30: the hotspot
  often holds packets back for tens of ms without losing them, and at 30 ms
  about half of what was resent had already arrived. Only for a phone on the link itself;
  NetworkManager drops the route when the Wi-Fi reconnects, which drops the
  link too, and the next dial puts it back.
- **Wi-Fi power save off.** The same tune turns the comma's radio's power
  save off on every dial, over nl80211 (`jetlink/comma/wifi_ps.py`: the comma
  has no `iw`). Set, never trusted from a read: the comma read off under
  NetworkManager's `powersave = disable` while pings to it ran 63-72 ms on
  average, 15-18 ms once set off. Asleep, the
  radio left the phone holding its ACKs and replies for tens of ms and more:
  TCP then resent what the phone already had (route fc: 189 DSACKs for 401
  resends). A reboot, or NetworkManager on a reconnect, may turn it back on;
  the next dial turns it off again.
- **No queue behind a stall.** A frame the comma can hold is not sent while
  two are unanswered (`TcpTransport.max_in_flight`): a stall otherwise filled
  the socket with frames the phone then ran in turn, every one late.
- **Hold rules for a round trip at the line** (`model_state.WIFI`): 40 frames
  of warm-up and a proof through frame 55 that forgives 3 held frames, not 3
  in a row; below 60 km/h 12 held in a row and 100 in 10 s; a held frame
  whose plan is only one frame old is not a hold. A hand-back for lag is
  retried within 5 s.
- **Rejoining under control.** A ready link while openpilot or MADS is in
  control joins behind the small model, which keeps driving, proves itself on
  the same frames and takes over with the wheel near straight and both models
  asking for the same curvature.

The last two read the car's speed and wheel angle, which modeld writes onto
the model before every frame ([porting](porting.md#modeld)). A modeld
that does not keeps the strict hold limits and waits for a disengaged window,
as over USB.

## Reading a drive's log

modeld logs, every 10 s while the big model runs or proves itself:

```
jetlink: rtt n=200 rtt_p50=41.0 rtt_p90=51.2 rtt_p99=80.3 rtt_max=120.1 server_p50=25.1 server_p90=30.0 link_p50=15.2 link_p90=21.4 skipped=1 lost=0 codec=zstd-hdelta codec_ratio=2.57 codec_kb=150 codec_ms=4.8
```

`server` is the phone's own time per frame and `link` the rest of the round
trip. A frame answered after 250 ms logs where its time went. The swaps say
`large model takes over ...` and `the large model behind the small one let go
after N frames: <why>`, and a hand-back says why it handed back.
