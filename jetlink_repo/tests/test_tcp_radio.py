"""TcpTransport.radio_stats' readers: TCP_INFO's fields and the Wi-Fi level."""
import struct

from jetlink.transport import tcp


def test_tcp_info_reads_rtt_window_and_retransmits():
  fields = [0] * 24
  fields[15], fields[18], fields[23] = 4200, 37, 9
  raw = struct.pack('<8B24I', *([0] * 8), *fields)
  assert len(raw) == tcp.TCP_INFO_LEN
  assert tcp.tcp_info(raw) == {'rtt_us': 4200, 'snd_cwnd': 37, 'total_retrans': 9}
