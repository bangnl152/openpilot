"""TcpTransport.radio_stats' readers: TCP_INFO's fields and the Wi-Fi level."""
import struct

from jetlink.transport import tcp


def test_tcp_info_reads_rtt_window_and_retransmits():
  fields = [0] * 24
  fields[15], fields[18], fields[23] = 4200, 37, 9
  raw = struct.pack('<8B24I', *([0] * 8), *fields)
  assert len(raw) == tcp.TCP_INFO_LEN
  assert tcp.tcp_info(raw) == {'rtt_us': 4200, 'snd_cwnd': 37, 'total_retrans': 9}


def test_wifi_level_is_wlan0s_dbm(tmp_path):
  path = tmp_path / 'wireless'
  path.write_text('Inter-| sta-|   Quality        |   Discarded packets\n'
                  ' face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22\n'
                  ' wlan0: 0000   57.  -53.  -256        0      0      0      0      0        0\n')
  assert tcp.wifi_level(str(path)) == -53


def test_wifi_level_is_none_without_the_device(tmp_path):
  path = tmp_path / 'wireless'
  path.write_text('Inter-| sta-|\n face | tus |\n')
  assert tcp.wifi_level(str(path)) is None
  assert tcp.wifi_level(str(tmp_path / 'missing')) is None
