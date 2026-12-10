package io.zoompilot.jetlink.server

import io.zoompilot.jetlink.settings.LocalAddress
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** The beacon a comma's discovery.parse reads (jetlink/openpilot/discovery.py). */
class BeaconTest {
    @Test
    fun aBeaconCarriesTheIdAndThePort() {
        val msg = Json.parseToJsonElement(String(Beacon.payload("a1b2c3d4", 5599, "Pixel 9"))).jsonObject
        assertEquals("beacon", msg["jetlink"]!!.jsonPrimitive.content)
        assertEquals(1, msg["v"]!!.jsonPrimitive.int)
        assertEquals("a1b2c3d4", msg["id"]!!.jsonPrimitive.content)
        assertEquals(5599, msg["port"]!!.jsonPrimitive.int)
        assertEquals("Pixel 9", msg["name"]!!.jsonPrimitive.content)
    }

    @Test
    fun aLongNameStaysUnderTheCommasLimit() {
        val data = Beacon.payload("a1b2c3d4", 5599, "x".repeat(5000))
        assertTrue("${data.size} bytes", data.size < 1024)
    }

    @Test
    fun beaconsGoToEachNetworksBroadcastAddressOnce() {
        val addresses = listOf(
            LocalAddress(LocalAddress.Kind.Hotspot, "swlan0", "192.168.43.1", "192.168.43.255"),
            LocalAddress(LocalAddress.Kind.WiFi, "wlan0", "192.168.1.50", "192.168.1.255"),
            LocalAddress(LocalAddress.Kind.WiFi, "wlan0", "192.168.1.51", "192.168.1.255"),
            LocalAddress(LocalAddress.Kind.Ethernet, "eth0", "10.0.0.2", null),
        )
        assertEquals(listOf("192.168.43.255", "192.168.1.255"), Beacon.targets(addresses))
    }
}
