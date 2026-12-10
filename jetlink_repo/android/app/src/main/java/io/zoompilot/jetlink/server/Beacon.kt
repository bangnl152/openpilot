package io.zoompilot.jetlink.server

import android.os.Build
import android.util.Log
import io.zoompilot.jetlink.settings.LocalAddress
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress

/**
 * Beacons that let a comma find the phone on a Wi-Fi network without its
 * address (the comma's dial file `auto`; jetlink/openpilot/discovery.py): one
 * every [PERIOD_MS] to the broadcast address of each network the phone is
 * on, UDP [PORT], while the server listens over Wi-Fi.
 */
object Beacon {
    const val PORT = 5598
    const val PERIOD_MS = 1_000L
    private const val TAG = "jetlink"

    /** One beacon: what discovery.parse reads. */
    fun payload(phoneId: String, port: Int, name: String): ByteArray = buildJsonObject {
        put("jetlink", "beacon")
        put("v", 1)
        put("id", phoneId)
        put("port", port)
        put("name", name.take(64))
    }.toString().toByteArray(Charsets.UTF_8)

    /** Where the beacons go now: each network's broadcast address, once. */
    fun targets(addresses: List<LocalAddress>): List<String> =
        addresses.mapNotNull { it.broadcast }.filter { it != "0.0.0.0" }.distinct()

    /** Sends beacons until cancelled. Never throws for the network. */
    suspend fun run(phoneId: String, port: Int) = withContext(Dispatchers.IO) {
        val data = payload(phoneId, port, Build.MODEL ?: "Android")
        Log.i(TAG, "beacons as $phoneId for port $port on UDP $PORT")
        DatagramSocket().use { socket ->
            socket.broadcast = true
            var failing = false
            while (isActive) {
                for (target in targets(LocalAddress.current())) {
                    runCatching { socket.send(DatagramPacket(data, data.size, InetAddress.getByName(target), PORT)) }
                        .onSuccess { failing = false }
                        .onFailure {
                            // once per run of failures, not every second
                            if (!failing) Log.w(TAG, "a beacon to $target failed: ${it.message}")
                            failing = true
                        }
                }
                delay(PERIOD_MS)
            }
        }
    }
}
