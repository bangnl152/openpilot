package io.zoompilot.jetlink.settings

import java.net.Inet4Address
import java.net.NetworkInterface

/**
 * Where a comma on Wi-Fi can reach this phone: each IPv4 address on an
 * interface that is up, and what kind of network it is. A comma set to Wi-Fi
 * dials one of these (the file `/data/jetlink_tcp_server` names it).
 */
data class LocalAddress(
    val kind: Kind,
    val iface: String,
    val address: String,
    /** The network's broadcast address, where the app's beacons go (Beacon). */
    val broadcast: String? = null,
) {
    enum class Kind(val title: String) {
        /** The phone's own hotspot: the comma's default gateway on wlan0. */
        Hotspot("Hotspot"),

        /** A Wi-Fi network the phone joined, such as a car's router. */
        WiFi("Wi-Fi"),

        /** A wired network, through a USB-C adapter. */
        Ethernet("Ethernet"),
    }

    /**
     * What to run on the comma over SSH so it dials this phone. On the
     * phone's hotspot the comma's gateway is the phone, wherever Android put
     * the hotspot's network; elsewhere it is the phone's own address.
     */
    val commaCommand: String
        get() = "echo -n ${if (kind == Kind.Hotspot) "wlan0" else address} > $DIAL_FILE"

    companion object {
        const val DIAL_FILE = "/data/jetlink_tcp_server"

        /**
         * What to run on the comma once so it finds this phone by its beacons
         * on any network, hotspot or router, whatever address it has.
         */
        fun autoCommand(phoneId: String): String = "echo -n auto:$phoneId > $DIAL_FILE"

        /**
         * The kind of network an interface is, by its name, or null for one a
         * comma does not reach (cellular, loopback, VPN, Wi-Fi Direct).
         * Android names its hotspot ap0, swlan0, softap0 or wlan1 and up,
         * depending on the phone; wlan0 is the Wi-Fi it joins, unless it
         * holds the hotspot's gateway address (x.y.z.1), as on phones that
         * run the hotspot on the one radio.
         */
        fun kindOf(iface: String, address: String): Kind? {
            val name = iface.lowercase()
            return when {
                name.startsWith("ap") || name.startsWith("swlan") || name.startsWith("softap") -> Kind.Hotspot
                name == "wlan0" -> if (address.endsWith(".1")) Kind.Hotspot else Kind.WiFi
                name.startsWith("wlan") -> Kind.Hotspot
                name.startsWith("eth") -> Kind.Ethernet
                else -> null
            }
        }

        /** The phone's addresses now, hotspot first. Never throws. */
        fun current(): List<LocalAddress> = runCatching {
            NetworkInterface.getNetworkInterfaces()?.toList().orEmpty()
                .filter { runCatching { it.isUp && !it.isLoopback }.getOrDefault(false) }
                .flatMap { iface ->
                    iface.interfaceAddresses.orEmpty().mapNotNull { entry ->
                        val inet = entry.address as? Inet4Address ?: return@mapNotNull null
                        val address = inet.hostAddress ?: return@mapNotNull null
                        kindOf(iface.name, address)?.let { LocalAddress(it, iface.name, address, entry.broadcast?.hostAddress) }
                    }
                }
                .sortedBy { it.kind.ordinal }
        }.getOrDefault(emptyList())
    }
}
