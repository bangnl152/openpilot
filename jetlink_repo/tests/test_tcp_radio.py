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


class TestWired:
  """Which interface a dial left by, to hold a LAN cable to the USB rules."""

  ADDRS = {'lo': '127.0.0.1', 'wlan0': '192.168.1.20', 'eth0': '10.42.0.1'}

  def wired(self, address, tmp_path):
    (tmp_path / 'wlan0' / 'wireless').mkdir(parents=True)
    (tmp_path / 'eth0').mkdir()
    return tcp.wired_address(address, names=list(self.ADDRS), ipv4_of=self.ADDRS.get, root=str(tmp_path))

  def test_a_cable_is_wired(self, tmp_path):
    assert self.wired('10.42.0.1', tmp_path) is True

  def test_wifi_is_not(self, tmp_path):
    assert self.wired('192.168.1.20', tmp_path) is False

  def test_an_address_no_interface_has_is_unknown(self, tmp_path):
    assert self.wired('172.20.10.2', tmp_path) is None

  def test_loopback_is_unknown(self, tmp_path):
    assert self.wired('127.0.0.1', tmp_path) is None

  def test_a_phy80211_entry_is_wireless(self, tmp_path):
    (tmp_path / 'wlp1s0' / 'phy80211').mkdir(parents=True)
    assert tcp.wireless('wlp1s0', str(tmp_path))
    assert not tcp.wireless('eth9', str(tmp_path))

  def test_a_connected_socket_on_loopback_is_unknown(self):
    import socket
    srv = socket.socket(); srv.bind(('127.0.0.1', 0)); srv.listen(1)
    c = socket.create_connection(srv.getsockname())
    try:
      assert tcp.TcpTransport(c).wired() is None
    finally:
      c.close(); srv.close()
