import asyncio
import json
import logging
import os
import struct
import threading
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Shared state file — other modules (crt_display, etc.) read from this
VITALS_SHARED_FILE = "/tmp/vivian_vitals.json"

# VITALS BLE protocol v1 (vitals-hub-repo/docs/09-ble-protocol.md)
_UUID_BASE = "5d9b{:04x}-8310-4dfd-a710-4f90b6795918"
SERVICE_UUID = _UUID_BASE.format(0x0001)
LIVE_CHAR_UUID = _UUID_BASE.format(0x0002)
STATUS_CHAR_UUID = _UUID_BASE.format(0x0003)
EVENTS_CHAR_UUID = _UUID_BASE.format(0x0005)

# Event codes that are faults to surface on the display. Boot (0x0001) and
# Engine (0x0002) are informational and handled separately (never stored
# as an active fault).
EVENT_NAMES = {
    0x0100: "COOLANT TEMP",
    0x0101: "OIL PRESSURE",
    0x0102: "MISFIRE",
    0x0103: "CHARGING LOW",
    0x0104: "CHARGING HIGH",
    0x0105: "SENSOR FAULT",
    0x0106: "OVER-REV",
    0x0107: "HUB HARDWARE",
}

SENSOR_FAULT = 0x0105
# Live flag bit -> which sensor is behind a SENSOR_FAULT
SENSOR_FLAGS = {
    3: "COOLANT SENSOR UNPLUGGED",
    4: "COOLANT SENSOR SHORTED",
    5: "OIL SENSOR UNPLUGGED",
    6: "OIL SENSOR SHORTED",
    7: "VACUUM SENSOR FAULT",
}

# From the car the Hub often needs a dozen tries before a connection holds.
# Attempts that work mostly do so within 15s; one that hasn't is usually stuck,
# and starting over beats waiting it out.
CONNECT_TIMEOUT_S = 20.0
RETRY_DELAY_S = 1.0


def _u16(v: int) -> Optional[int]:
    """0xFFFF marks an unavailable unsigned field — protocol §9.3: show '—', never a number."""
    return None if v == 0xFFFF else v


def _i16(v: int) -> Optional[int]:
    """0x7FFF marks an unavailable signed field — same rule as _u16."""
    return None if v == 0x7FFF else v


def _parse_live(data: bytes) -> Dict:
    """Decode a 32-byte Live frame (type 0x01, protocol §9.3)."""
    (_type, seq, t_ms, flags, rpm, dwell_us, dwell_deg_x10, burn_us,
     burn_v_x10, vbat_mv, coolant_c_x10, oil_psi_x10, map_kpa_x100,
     board_c_x10, misfires_total, scenario, _reserved) = struct.unpack(
        '<BBIHHHHHHHhHHhHBB', data)

    def c_to_f(c_x10):
        c_x10 = _i16(c_x10)
        return None if c_x10 is None else (c_x10 / 10.0) * 9.0 / 5.0 + 32.0

    def scaled(v, divisor=10.0):
        v = _u16(v)
        return None if v is None else v / divisor

    return {
        'seq': seq,
        't_ms': t_ms,
        'sim': bool(flags & (1 << 0)),
        'running': bool(flags & (1 << 1)),
        'learning': bool(flags & (1 << 8)),
        'fault_active': bool(flags & (1 << 9)),
        'parked': bool(flags & (1 << 11)),  # Rev B asleep: every reading is unavailable
        'sensor_faults': [name for bit, name in SENSOR_FLAGS.items() if flags & (1 << bit)],
        'rpm': _u16(rpm),
        'dwell_us': _u16(dwell_us),
        'dwell_deg': scaled(dwell_deg_x10),
        'burn_us': _u16(burn_us),
        'burn_v': scaled(burn_v_x10),
        'vbat_v': scaled(vbat_mv, 1000.0),
        'coolant_f': c_to_f(coolant_c_x10),
        'oil_psi': scaled(oil_psi_x10),
        'map_kpa': scaled(map_kpa_x100, 100.0),
        'board_f': c_to_f(board_c_x10),
        'misfires_total': _u16(misfires_total),
        'scenario': None if scenario == 0xFF else scenario,
    }


def _parse_status(data: bytes) -> Dict:
    """Decode a 20-byte Status frame (type 0x02, protocol §9.4)."""
    (_type, proto_version, fw_major, fw_minor, fw_patch, hw, uptime_s,
     source, scenario, cylinders, active_faults, stream_interval_ms,
     unix_time) = struct.unpack('<BBBBBBIBBBBHI', data)

    return {
        'proto_version': proto_version,
        'firmware': f"{fw_major}.{fw_minor}.{fw_patch}",
        'hw': hw,
        'uptime_s': uptime_s,
        'simulated': source == 0,
        'scenario': None if scenario == 0xFF else scenario,
        'cylinders': cylinders,
        'active_faults': active_faults,
        'stream_interval_ms': stream_interval_ms,
        'unix_time': unix_time,
    }


def _parse_event(data: bytes) -> Dict:
    """Decode a 16-byte Event frame (type 0x03, protocol §9.6)."""
    (_type, seq, t_ms, code, severity, state, value, _reserved) = struct.unpack(
        '<BBIHBBiH', data)
    return {
        'seq': seq, 't_ms': t_ms, 'code': code,
        'severity': severity, 'state': state, 'value': value,
    }


class VitalsController:
    """BLE bridge to a VITALS Hub.

    Subscribes to the Hub's Live/Status/Events characteristics and publishes
    the latest state to VITALS_SHARED_FILE for crt_display (and anything
    else) to read — same shared-file pattern as gps_controller.py.

    Read-only by design: v1 never writes a Control command to the Hub (set
    stream interval, set cylinders, clear faults, calibrate...). Those are
    owner actions that belong in the VITALS phone app, not the dashboard.

    Reconnects by service UUID, not a pinned address, per the protocol's own
    "no pairing in v1" guidance (§9.1) — any VITALS Hub in range is treated
    as this car's Hub, since in practice only one is ever present.
    """

    def __init__(self, config=None):
        self.config = config
        self.running = False
        self.thread: Optional[threading.Thread] = None

        self._lock = threading.Lock()
        self._connected = False
        self._live: Optional[Dict] = None
        self._last_live_at = 0.0
        self._problem: Optional[str] = None  # why there's no Hub, if it's on our side
        self._status: Optional[Dict] = None
        self._active_faults: Dict[int, Dict] = {}
        self._last_file_write = 0.0

        logger.info("VITALS controller initialized")

    def start(self) -> bool:
        """Start the BLE scan/connect loop in a background thread."""
        if self.running:
            logger.warning("VITALS controller already running")
            return False
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info("VITALS BLE scan/connect loop started")
        return True

    def stop(self):
        """Stop the BLE loop and publish a final disconnected state."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        with self._lock:
            self._connected = False
        self._write_shared_file(force=True)
        logger.info("VITALS controller stopped")

    def _run(self):
        """Thread entry point — owns its own asyncio loop (bleak is async-only)."""
        try:
            asyncio.run(self._run_async())
        except Exception as e:
            logger.error(f"VITALS BLE loop crashed: {e}")

    async def _run_async(self):
        from bleak import BleakClient, BleakScanner

        reconnect_delay = 5.0
        while self.running:
            try:
                device = await BleakScanner.find_device_by_filter(
                    lambda d, ad: SERVICE_UUID in [u.lower() for u in (ad.service_uuids or [])],
                    timeout=10.0,
                )
                self._set_problem(None)
            except Exception as e:
                off = type(e).__name__ == 'BleakBluetoothNotAvailableError'
                self._set_problem("Bluetooth is off" if off else "Bluetooth error", e)
                device = None

            if device is None:
                await asyncio.sleep(reconnect_delay)
                continue

            # The Hub replays active faults on subscribe, so anything kept from
            # the last connection could only be stale.
            with self._lock:
                self._live = None
                self._status = None
                self._active_faults.clear()

            was_connected = False
            try:
                async with BleakClient(device, disconnected_callback=self._on_disconnect,
                                       timeout=CONNECT_TIMEOUT_S) as client:
                    await client.start_notify(LIVE_CHAR_UUID, self._on_live)
                    await client.start_notify(STATUS_CHAR_UUID, self._on_status)
                    await client.start_notify(EVENTS_CHAR_UUID, self._on_event)

                    was_connected = True
                    with self._lock:
                        self._connected = True
                    self._write_shared_file(force=True)
                    logger.info(f"VITALS: connected to {device.address}")

                    # Status already refreshes every 1s on its own, but this
                    # heartbeat keeps the shared file's mtime moving (and
                    # 'connected' accurate) through any lull in notifications.
                    while self.running and client.is_connected:
                        await asyncio.sleep(1.0)
                        self._write_shared_file(force=True)
            except Exception as e:
                logger.warning(f"VITALS: connection lost or failed: {type(e).__name__} {e}")
            finally:
                with self._lock:
                    self._connected = False
                self._write_shared_file(force=True)

            if self.running:
                await asyncio.sleep(reconnect_delay if was_connected else RETRY_DELAY_S)

    def _set_problem(self, problem: Optional[str], error: Optional[Exception] = None):
        if problem != self._problem:
            if problem:
                logger.error(f"VITALS: {problem}: {error}")
            self._problem = problem
        self._write_shared_file(force=True)

    def _named_faults(self, live: Optional[Dict]) -> list:
        """Active faults, worst first, naming the sensor behind a sensor fault."""
        faults = []
        for fault in sorted(self._active_faults.values(), key=lambda f: -f['severity']):
            sensors = (live or {}).get('sensor_faults') or []
            if fault['code'] == SENSOR_FAULT and sensors:
                fault = dict(fault, name=sensors[0] if len(sensors) == 1 else f"{len(sensors)} SENSOR FAULTS")
            faults.append(fault)
        return faults

    def _on_disconnect(self, _client):
        # Also called for each failed connection attempt, which isn't worth a line
        with self._lock:
            was_connected, self._connected = self._connected, False
        if was_connected:
            logger.warning("VITALS: Hub disconnected")

    def _on_live(self, _char, data: bytearray):
        try:
            parsed = _parse_live(bytes(data))
        except struct.error as e:
            logger.debug(f"VITALS: malformed Live frame: {e}")
            return
        with self._lock:
            self._live = parsed
            self._last_live_at = time.monotonic()
        self._write_shared_file()

    def _on_status(self, _char, data: bytearray):
        try:
            parsed = _parse_status(bytes(data))
        except struct.error as e:
            logger.debug(f"VITALS: malformed Status frame: {e}")
            return
        with self._lock:
            self._status = parsed
        self._write_shared_file()

    def _on_event(self, _char, data: bytearray):
        try:
            event = _parse_event(bytes(data))
        except struct.error as e:
            logger.debug(f"VITALS: malformed Event frame: {e}")
            return

        code = event['code']
        if code in (0x0001, 0x0002):
            # Boot / Engine — informational, not a fault to flag on the display
            return

        with self._lock:
            if event['state'] == 1:
                self._active_faults[code] = {
                    'code': code,
                    'name': EVENT_NAMES.get(code, f"FAULT 0x{code:04X}"),
                    'severity': event['severity'],
                    'value': event['value'],
                }
            else:
                self._active_faults.pop(code, None)
        self._write_shared_file(force=True)

    def _write_shared_file(self, force: bool = False):
        """Atomic tmp+replace write, throttled to ~0.25s (matches the CRT's refresh rate)."""
        now = time.monotonic()
        if not force and now - self._last_file_write < 0.25:
            return
        self._last_file_write = now
        try:
            with self._lock:
                # The heartbeat keeps this file fresh, so a stalled Live stream has
                # to be dropped here or the CRT would show frozen readings.
                live = self._live if now - self._last_live_at < 3.0 else None
                data = {
                    'connected': self._connected,
                    'live': live,
                    'status': self._status,
                    'faults': self._named_faults(live),
                    'problem': self._problem,
                    'timestamp': time.time(),
                }
            tmp = VITALS_SHARED_FILE + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(data, f)
            os.replace(tmp, VITALS_SHARED_FILE)
        except Exception as e:
            logger.debug(f"Failed to write shared VITALS file: {e}")

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def get_data(self) -> Dict:
        """Snapshot of the latest state (for callers in this process, e.g. Assistant)."""
        with self._lock:
            return {
                'connected': self._connected,
                'live': self._live,
                'status': self._status,
                'faults': list(self._active_faults.values()),
            }
