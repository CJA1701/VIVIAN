#!/usr/bin/env python3
"""
VIVIAN Mk20 CRT Display
Unified display for the 4.5" B&W CRT via composite video (Pi 5 TP7).
Each page answers one question in large type; critical VITALS faults take over
whichever page is showing.
"""

import argparse
import io
import json
import logging
import math
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytz
import requests

# Set SDL video driver before importing pygame
# Pi 5 uses KMS/DRM; fallback to fbcon or dummy for headless testing
if not os.environ.get('SDL_VIDEODRIVER'):
    os.environ['SDL_VIDEODRIVER'] = 'kmsdrm'
if not os.environ.get('SDL_DRM_DEVICE'):
    os.environ['SDL_DRM_DEVICE'] = '/dev/dri/card1'

# Leave SIGTERM to main.py; SDL would swallow it and keep the process alive
os.environ.setdefault('SDL_NO_SIGNAL_HANDLERS', '1')

import pygame

import map_tiles
import mic_level
import weather_service
from crt_canvas import BLACK, DARK, GRAY, HEIGHT, WHITE, WIDTH, Canvas

try:
    import cairosvg
    CAIROSVG_AVAILABLE = True
except ImportError:
    CAIROSVG_AVAILABLE = False

logger = logging.getLogger(__name__)

# Shared data files written by other controllers
GPS_SHARED_FILE = "/tmp/vivian_gps.json"
SPOTIFY_SHARED_FILE = "/tmp/vivian_spotify.json"
ASSISTANT_SHARED_FILE = "/tmp/vivian_assistant.json"
VITALS_SHARED_FILE = "/tmp/vivian_vitals.json"
DISPLAY_MODE_FILE = "/tmp/vivian_display_mode"
SENTRY_FRAME_FILE = "/tmp/vivian_sentry_frame.jpg"

SEVERITY_WARNING, SEVERITY_CRITICAL = 1, 2

# VITALS fault code -> (headline, live reading to show, its format)
ALERTS = {
    0x0100: (("COOLANT", "TOO HOT"), 'coolant_f', "{:.0f}°F"),
    0x0101: (("LOW OIL", "PRESSURE"), 'oil_psi', "{:.0f} PSI"),
}

SKY = {'Clouds': 'Cloudy', 'Thunderstorm': 'Storms'}

# OpenStreetMap fill colors: motorway, trunk, primary, secondary
MAJOR_ROADS = ((232, 146, 162), (249, 178, 156), (252, 214, 164), (247, 250, 191))


def _load_config() -> Dict:
    """Read config.yaml directly (this module can also run standalone)."""
    try:
        import yaml
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _age_label(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes}m ago" if minutes < 60 else f"{minutes // 60}h ago"


class Config:
    SVG_PATH = "/home/cjatkinson/logo.svg"
    FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    SENTRY_FLAG_PATH = "/tmp/vivian_sentry_enabled"
    TIMEZONE = "America/New_York"

    BOOT_DURATION = 10
    DISPLAY_REFRESH = 0.25
    WEATHER_STALE_S = 1800
    RADAR_REFRESH_S = 300
    SENTRY_FLASH_ON = 2.0
    SENTRY_FLASH_OFF = 1.0
    WARNING_BAR_S = 30         # how long a new warning stays across every page
    ALERT_HOLD_S = 60          # keep a critical alert up this long after losing the Hub
    BURN_IN_SHIFT_S = 180

    MAP_CROP = (216, 144)      # drawn at 2.5x, which makes the roads thick enough to follow
    MAP_MOVE_PX = 2            # redraw once the car has moved this far on the crop
    RADAR_ZOOM = 7
    RADAR_RADIUS_PX = 84       # just past 50 miles


def read_gps_data() -> Dict:
    """Read GPS data from shared file written by GPSController"""
    default = {
        'lat': None, 'lon': None, 'alt': None,
        'speed_mps': None, 'speed_mph': None,
        'mode': 0, 'sats_used': 0, 'sats_visible': 0,
        'has_fix': False, 'timestamp': 0
    }
    try:
        if os.path.exists(GPS_SHARED_FILE):
            with open(GPS_SHARED_FILE, 'r') as f:
                data = json.load(f)
                if time.time() - data.get('timestamp', 0) > 5:
                    data['has_fix'] = False
                return data
    except Exception:
        pass
    return default


def read_spotify_data() -> Dict:
    """Read Spotify playback data from shared file written by SpotifyController."""
    try:
        if os.path.exists(SPOTIFY_SHARED_FILE):
            with open(SPOTIFY_SHARED_FILE, 'r') as f:
                data = json.load(f)
                if time.time() - data.get('timestamp', 0) > 30:
                    return {}
                return data
    except Exception:
        pass
    return {}


def road_map(image) -> 'np.ndarray':
    """Turn an OpenStreetMap crop into gray levels: main roads white, side
    streets gray, water dark, everything else black."""
    rgb = np.asarray(image).astype(np.int16)
    major = np.zeros(rgb.shape[:2], bool)
    for color in MAJOR_ROADS:
        major |= (np.abs(rgb - color) <= 10).all(axis=2)
    minor = (rgb >= 250).all(axis=2)
    water = (rgb[..., 2] - rgb[..., 0] > 25) & (rgb[..., 2] > 190)

    out = np.zeros(rgb.shape[:2], np.uint8)
    out[water] = 40
    for mask, gray in ((minor, 165), (major, 255)):
        # Specks left by labels and buildings have few neighbours; roads have many
        padded = np.pad(mask, 1).astype(np.uint8)
        neighbours = sum(padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx]
                         for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        out[mask & (neighbours >= 3)] = gray
    return out


class CRTDisplay:
    """CRT display via pygame framebuffer."""

    def __init__(self):
        self.config = Config()
        cfg = _load_config()
        crt_cfg = cfg.get('crt') or {}
        # Share of the tube's width/height used; the rest is hidden by its edges
        self._fill = min(1.0, max(0.5, float(crt_cfg.get('fill', 0.75))))
        self._night_brightness = min(1.0, max(0.2, float(crt_cfg.get('night_brightness', 0.6))))
        self._idle_clock_s = 60 * float(crt_cfg.get('idle_clock_minutes', 15))
        self._vitals_enabled = bool((cfg.get('vitals') or {}).get('enabled', False))

        self.hw_screen = None
        self.hw_size = (0, 0)
        self.canvas: Optional[Canvas] = None
        self._logo = None
        self._logo_tried = False
        self._session = requests.Session()
        self._weather = weather_service.shared(cfg.get('weather') or {})

        # Everything slow (HTTP, subprocess) runs on the network thread; the
        # render loop only reads these. The *_wanted fields tell that thread
        # what is on screen, so nothing is downloaded for a page nobody opened.
        self._net_lock = threading.Lock()
        self._net_thread = None
        self._net_thread_lock = threading.Lock()  # start-once guard
        self._osm_wanted = None    # (lat, lon, speed_mph)
        self._osm_pending = None   # raw RGB, made into a Surface on the render thread
        self._osm_surface = None
        self._osm_drawn = None     # (lat, lon, zoom, complete, monotonic) of the last map built
        self._radar_wanted = None  # (lat, lon, monotonic)
        self._radar_pending = None
        self._radar_surface = None
        self._radar_summary = ''
        self._radar_at = None      # (lat, lon, monotonic) of the last radar image
        self._radar_next_try = 0.0
        self._online: Optional[bool] = None
        self._online_checked = float('-inf')
        self._ip = ''
        self._status_shown = float('-inf')

        self.trip_start_time = None  # monotonic; set when driving starts
        self.trip_distance = 0.0
        self.last_position = None  # (lat, lon, monotonic)
        self._last_moving_time = None  # Last time speed was >= 5 mph with good GPS
        self._trip_active = False
        self._min_trip_sats = 4  # Ignore speed readings below this sat count

        self._alert: Optional[Dict] = None
        self._warnings_seen: Dict[int, float] = {}
        self._last_activity = time.monotonic()
        self._has_moved = False
        self._last_mode = None

        self.running = False
        self.ready = threading.Event()  # set once VIVIAN can listen; ends the boot splash
        self._wake = threading.Event()

    def init_display(self) -> 'CRTDisplay':
        """Initialize pygame and open fullscreen display on framebuffer."""
        pygame.init()
        pygame.mouse.set_visible(False)
        try:
            self.hw_screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        except pygame.error:
            self.hw_screen = pygame.display.set_mode((720, 240))
        pygame.display.set_caption("VIVIAN CRT")
        self.hw_size = self.hw_screen.get_size()
        size = tuple(int(side * self._fill) for side in self.hw_size)
        self.canvas = Canvas(size, self.config.FONT_PATH)
        logger.info(f"CRT mode {self.hw_size[0]}x{self.hw_size[1]}, drawing at {size[0]}x{size[1]}")
        return self

    def wake(self):
        """Redraw now instead of at the next tick (knob turned, state changed)."""
        self._wake.set()

    def _load_logo(self, size) -> Optional[pygame.Surface]:
        """Load VIVIAN SVG logo as a pygame surface."""
        if not CAIROSVG_AVAILABLE or not os.path.exists(self.config.SVG_PATH):
            return None
        try:
            png_bytes = cairosvg.svg2png(
                url=self.config.SVG_PATH, output_width=size, output_height=size
            )
            from PIL import Image as PILImage
            pil_img = PILImage.open(io.BytesIO(png_bytes))
            pil_img = pil_img.convert("RGBA")

            # Convert to B&W: white logo on transparent
            pixels = pil_img.load()
            for y in range(pil_img.height):
                for x in range(pil_img.width):
                    r, g, b, a = pixels[x, y]
                    if a > 128:
                        gray = (r + g + b) // 3
                        if gray < 128:
                            pixels[x, y] = (255, 255, 255, 255)
                        else:
                            pixels[x, y] = (0, 0, 0, 0)
                    else:
                        pixels[x, y] = (0, 0, 0, 0)

            # Convert PIL to pygame surface
            raw = pil_img.tobytes()
            surf = pygame.image.fromstring(raw, pil_img.size, "RGBA").convert_alpha()
            return surf
        except Exception:
            return None

    def _draw_logo(self, y, size) -> bool:
        if not self._logo_tried:
            self._logo_tried = True
            self._logo = self.canvas.fit_square(self._load_logo, size)
        if self._logo is None:
            return False
        self.canvas.center_image(self._logo, y)
        return True

    # ------------------------------------------------------------------
    # Data sources
    # ------------------------------------------------------------------

    def _get_gps(self) -> Dict:
        return read_gps_data()

    def _trip_worker(self):
        """Track the trip once a second, whatever page is showing."""
        while self.running:
            try:
                self._update_trip(read_gps_data(), time.monotonic())
            except Exception:
                pass
            time.sleep(1.0)

    def _update_trip(self, data: Dict, now: float):
        """Advance the trip timer/distance from one GPS reading.

        `now` is monotonic: this Pi has no RTC, so the wall clock can jump by
        weeks when NTP syncs mid-drive.
        """
        if not (data['has_fix'] and data['lat'] and data['lon']):
            return
        # Only trust speed and position when we have enough satellites
        if data.get('sats_used', 0) < self._min_trip_sats:
            return
        here = (data['lat'], data['lon'])

        if (data.get('speed_mph') or 0) >= 5:
            self._last_moving_time = now
            if not self._trip_active:
                self.trip_distance = 0.0
                self.last_position = (*here, now)
                self.trip_start_time = now
                self._trip_active = True
        elif self._trip_active and now - self._last_moving_time > 300:
            self._trip_active = False
            self.trip_start_time = None
            self.trip_distance = 0.0
            self.last_position = None

        if not self._trip_active:
            return
        dist = self._haversine(self.last_position[:2], here)
        if dist < 5:
            return  # GPS jitter while stopped must not add up
        # A gap is still real distance (tunnel, dropout) unless no car could cover it
        if dist / max(now - self.last_position[2], 0.5) < 80:
            self.trip_distance += dist
        self.last_position = (*here, now)

    def _haversine(self, p1, p2) -> float:
        """Distance between two points in meters."""
        lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
        lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        return 6371000 * 2 * math.asin(math.sqrt(a))

    def _start_network_thread(self):
        """Start the background fetcher once (idempotent, thread-safe)."""
        with self._net_thread_lock:
            if self._net_thread is not None and self._net_thread.is_alive():
                return
            self._net_thread = threading.Thread(
                target=self._network_worker, name="crt-net", daemon=True
            )
            self._net_thread.start()
            threading.Thread(target=self._trip_worker, name="crt-trip", daemon=True).start()

    def _network_worker(self):
        """Every slow call in this module lives here, off the render loop.
        Each fetcher checks its own timing, so this just ticks once a second."""
        while self.running:
            for fetch in (self._fetch_osm_tile, self._fetch_radar, self._check_online):
                try:
                    fetch()
                except Exception as e:
                    # Must never die: if this thread exits, the maps silently
                    # stop updating for the rest of the drive.
                    logger.debug(f"CRT fetch failed: {type(e).__name__}")
            time.sleep(1.0)

    def _check_online(self):
        now = time.monotonic()
        interval = 10 if now - self._status_shown < 5 else 60
        if now - self._online_checked < interval:
            return
        self._online_checked = now
        try:
            socket.create_connection(("1.1.1.1", 443), timeout=3).close()
            self._online = True
        except OSError:
            self._online = False
        try:
            out = subprocess.run(['hostname', '-I'], capture_output=True, text=True, timeout=2)
            self._ip = (out.stdout.split() or [''])[0]
        except (OSError, subprocess.SubprocessError):
            self._ip = ''

    def _get_osm_tile(self, lat, lon, speed_mph=0) -> Optional[pygame.Surface]:
        """Return the latest map (centred on the car) and tell the fetcher
        where we are. Never fetches: blocking the render loop on downloads
        froze the CRT for ~45s on a bad hotspot."""
        with self._net_lock:
            self._osm_wanted = (lat, lon, speed_mph)
            pending, self._osm_pending = self._osm_pending, None
        if pending is not None:
            # Built here because creating Surfaces off the render thread is
            # untested on this hardware.
            self._osm_surface = pygame.image.fromstring(*pending, 'RGB')
        return self._osm_surface

    def _fetch_osm_tile(self):
        """Background: rebuild the map once the car has visibly moved."""
        with self._net_lock:
            wanted = self._osm_wanted
        if not wanted:
            return  # navigation page hasn't been opened yet, so don't spend data
        lat, lon, speed_mph = wanted
        zoom = map_tiles.zoom_for_speed(speed_mph)
        now = time.monotonic()
        if self._osm_drawn:
            d_lat, d_lon, d_zoom, complete, drawn_at = self._osm_drawn
            if (d_zoom == zoom and (complete or now - drawn_at < 5)
                    and map_tiles.moved_px((d_lat, d_lon), (lat, lon), zoom) < self.config.MAP_MOVE_PX):
                return

        image, complete = map_tiles.tiles.render(lat, lon, zoom, *self.config.MAP_CROP)
        if image is None:
            return  # nothing available: keep the map already on screen
        from PIL import Image as PILImage
        size = self.canvas.surface.get_size()
        rgb = PILImage.fromarray(road_map(image)).resize(size, PILImage.LANCZOS).convert('RGB')
        with self._net_lock:
            self._osm_pending = (rgb.tobytes(), rgb.size)
        self._osm_drawn = (lat, lon, zoom, complete, now)

    def _get_radar(self, lat, lon) -> Tuple[Optional[pygame.Surface], str]:
        """Latest rain radar centred on the car, and a one-line summary."""
        now = time.monotonic()
        with self._net_lock:
            self._radar_wanted = (lat, lon, now)
            pending, self._radar_pending = self._radar_pending, None
        if pending is not None:
            image, self._radar_summary = pending
            self._radar_surface = pygame.image.fromstring(*image, 'RGB')
        if self._radar_surface is None:
            return None, "Loading radar"
        age = now - self._radar_at[2]
        return self._radar_surface, (f"Radar {_age_label(age)}" if age > 1800 else self._radar_summary)

    def _fetch_radar(self):
        """Background: fetch weather radar from RainViewer."""
        with self._net_lock:
            wanted = self._radar_wanted
        now = time.monotonic()
        if not wanted or now - wanted[2] > 5 or now < self._radar_next_try:
            return
        lat, lon, _ = wanted
        zoom, radius = self.config.RADAR_ZOOM, self.config.RADAR_RADIUS_PX
        if (self._radar_at and now - self._radar_at[2] < self.config.RADAR_REFRESH_S
                and map_tiles.moved_px(self._radar_at[:2], (lat, lon), zoom) < 3):
            return
        self._radar_next_try = now + 15  # replaced on success by the refresh interval

        from PIL import Image as PILImage
        r = self._session.get("https://api.rainviewer.com/public/weather-maps.json", timeout=5)
        r.raise_for_status()
        frame = r.json()['radar']['past'][-1]['path']

        cx, cy = map_tiles.world_px(lat, lon, zoom)
        left, top, side = int(cx) - radius, int(cy) - radius, radius * 2
        px = map_tiles.TILE_PX
        crop = PILImage.new('RGBA', (side, side))
        for ty in range(top // px, (top + side - 1) // px + 1):
            for tx in range(left // px, (left + side - 1) // px + 1):
                r = self._session.get(
                    f"https://tilecache.rainviewer.com{frame}/{px}/{zoom}/{tx}/{ty}/2/1_1.png",
                    timeout=5)
                r.raise_for_status()
                crop.paste(PILImage.open(io.BytesIO(r.content)).convert('RGBA'),
                           (tx * px - left, ty * px - top))

        rgba = np.asarray(crop).astype(np.int16)
        rain = rgba[..., 3] > 40
        heavy = rain & (rgba[..., 0] > rgba[..., 2])  # palette runs blue, then yellow to red
        gray = np.zeros((side, side), np.uint8)
        gray[rain] = 130
        gray[heavy] = 255
        rgb = PILImage.fromarray(gray).convert('RGB')
        with self._net_lock:
            self._radar_pending = ((rgb.tobytes(), rgb.size),
                                   self._describe_rain(rain, self._miles_per_px(lat)))
        self._radar_at = (lat, lon, now)
        self._radar_next_try = 0.0

    def _miles_per_px(self, lat) -> float:
        return 156543.03 * math.cos(math.radians(lat)) / 2 ** self.config.RADAR_ZOOM / 1609.34

    def _describe_rain(self, rain: 'np.ndarray', miles_per_px: float) -> str:
        center = rain.shape[0] / 2
        ys, xs = np.nonzero(rain)
        dx, dy = xs + 0.5 - center, ys + 0.5 - center
        miles = np.hypot(dx, dy) * miles_per_px
        near = miles <= 50
        if not near.any():
            return "No rain nearby"
        i = int(np.argmin(np.where(near, miles, np.inf)))
        if miles[i] < 2:
            return "Rain here"
        bearing = math.degrees(math.atan2(dx[i], -dy[i])) % 360
        return f"Rain {miles[i]:.0f} mi {self._cardinal(bearing)}"

    def _cardinal(self, degrees) -> str:
        if degrees is None:
            return "--"
        dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        return dirs[int((degrees + 22.5) / 45) % 8]

    def _read_assistant_state(self) -> Optional[Dict]:
        """Read assistant state from shared file. Returns None if idle."""
        try:
            if not os.path.exists(ASSISTANT_SHARED_FILE):
                return None
            mtime = os.path.getmtime(ASSISTANT_SHARED_FILE)
            if time.time() - mtime > 60:
                return None  # Stale — assistant probably crashed
            with open(ASSISTANT_SHARED_FILE, 'r') as f:
                data = json.load(f)
            if data.get('state') == 'idle':
                return None
            return data
        except Exception:
            return None

    def _read_tts_amplitude(self) -> float:
        """Read current TTS audio amplitude from shared file."""
        try:
            amp_file = "/tmp/vivian_tts_amplitude.json"
            if not os.path.exists(amp_file):
                return 0.0
            with open(amp_file, 'r') as f:
                data = json.load(f)
            # Stale if older than 200ms
            if time.time() - data.get('t', 0) > 0.2:
                return 0.0
            return data.get('amplitude', 0.0)
        except Exception:
            return 0.0

    def _read_display_mode(self) -> int:
        """Read display mode from shared file (written by main.py from rotary switch)."""
        try:
            if os.path.exists(DISPLAY_MODE_FILE):
                with open(DISPLAY_MODE_FILE, 'r') as f:
                    return int(f.read().strip())
        except Exception:
            pass
        return 0  # Default to auto-cycle

    def _read_vitals_state(self) -> Optional[Dict]:
        """Read latest VITALS telemetry from shared file. None if missing/stale.

        3s window (not the 60s one assistant state uses): Live frames stream
        at ~100ms, so a gap this short already means the Hub link is down,
        not just a slow update.
        """
        try:
            if not os.path.exists(VITALS_SHARED_FILE):
                return None
            mtime = os.path.getmtime(VITALS_SHARED_FILE)
            if time.time() - mtime > 3.0:
                return None
            with open(VITALS_SHARED_FILE, 'r') as f:
                return json.load(f)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _flip(self, dim: bool = True):
        """Put the canvas on the tube, dimmed at night and nudged against burn-in."""
        surface = self.canvas.surface
        level = self._brightness() if dim else 1.0
        if level < 1.0:
            surface.fill((int(255 * level),) * 3, special_flags=pygame.BLEND_RGB_MULT)
        nudge = ((0, 0), (2, 0), (2, 2), (0, 2))[
            int(time.monotonic() // self.config.BURN_IN_SHIFT_S) % 4]
        self.hw_screen.fill(BLACK)
        self.hw_screen.blit(surface, (
            (self.hw_size[0] - surface.get_width()) // 2 + nudge[0],
            (self.hw_size[1] - surface.get_height()) // 2 + nudge[1]))
        pygame.display.flip()

    def _brightness(self) -> float:
        data, _age = self._weather.current()
        sun = (data or {}).get('sys') or {}
        if not sun.get('sunrise') or not sun.get('sunset'):
            return 1.0
        # Compared by time of day, so yesterday's sunrise still works
        since_sunrise = (time.time() - sun['sunrise']) % 86400
        return 1.0 if since_sunrise < sun['sunset'] - sun['sunrise'] else self._night_brightness

    def _clock(self) -> str:
        return datetime.now(pytz.timezone(self.config.TIMEZONE)).strftime("%I:%M").lstrip("0")

    def _header(self, title: str):
        self.canvas.text(title, 34, 8, 1, max_w=370, min_size=26)
        self.canvas.text(self._clock(), 34, WIDTH - 8, 1, 'right')
        self.canvas.rect(0, 44, WIDTH, 4, GRAY)

    def _attention_bar(self, text: str, y: float = HEIGHT - 48, h: float = 48):
        """The one style that always means "needs attention"."""
        self.canvas.rect(0, y, WIDTH, h)
        self.canvas.text(text, 34, WIDTH / 2, y + (h - 40) / 2, 'center', BLACK,
                         max_w=WIDTH - 16, min_size=24)

    def _voice_bars(self, level: float, center_y: float, max_h: float):
        """Bars driven by real audio; they sit nearly flat when it is silent."""
        t = time.monotonic()
        count = 31
        for i in range(count):
            envelope = 1.0 - (abs(i - count // 2) / (count // 2 + 3)) ** 1.5
            wave = 0.65 + 0.35 * math.sin(t * 9 + i * 0.9) * math.sin(t * 5.3 + i * 0.37)
            half = 3 + max_h * envelope * wave * level
            self.canvas.rect(24 + i * 16, center_y - half, 10, half * 2)

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _render_main(self):
        c = self.canvas
        gps = self._get_gps()

        weather, age = self._weather.current()
        sky = ''
        if weather:
            condition = weather['weather'][0]['main']
            sky = f"{round(weather['main']['temp'])}°  {SKY.get(condition, condition)}"
            if age > self.config.WEATHER_STALE_S:
                sky += f"  ({_age_label(age)})"
        self._header(sky)
        if self._problems():
            c.rect(376, 2, 36, 39)
            c.text("!", 34, 394, 1, 'center', BLACK)

        if gps['has_fix'] and gps['speed_mph'] is not None:
            speed = str(int(gps['speed_mph']))
            big = len(speed) < 3
            c.text(speed, 200 if big else 146, 160, 16 if big else 48, 'center')
            c.text("MPH", 32, 160, 214, 'center')
        else:
            c.text("NO", 80, 160, 60, 'center', GRAY)
            c.text("GPS", 80, 160, 140, 'center', GRAY)

        trip_start = self.trip_start_time  # the trip thread may clear it mid-draw
        if trip_start is not None:
            minutes = int(time.monotonic() - trip_start) // 60
            c.text(f"{self.trip_distance / 1609.34:.1f} mi", 60, 326, 80, max_w=206, min_size=30)
            c.text(f"{minutes} min" if minutes < 60 else f"{minutes // 60}h {minutes % 60:02d}m",
                   50, 326, 160, max_w=206, min_size=30)
        else:
            c.text("No trip", 44, 326, 124, color=GRAY)

        self._render_music(256)

    def _render_music(self, y):
        c = self.canvas
        music = read_spotify_data()
        c.rect(0, y, WIDTH, 4, GRAY)
        if not music.get('track'):
            if music.get('status') == 'auth':
                self._attention_bar("Spotify login expired", y + 30)
            else:
                c.text("Spotify offline" if music.get('status') == 'offline' else "No music playing",
                       34, WIDTH / 2, y + 32, 'center', GRAY)
            return

        x = 8
        if not music['is_playing']:
            c.rect(x, y + 13, 10, 28)
            c.rect(x + 17, y + 13, 10, 28)
            x += 40
        c.text(music['track'], 34, x, y + 6, max_w=WIDTH - x - 8, min_size=28)
        c.text(music.get('artist', ''), 28, 8, y + 47, color=GRAY, max_w=WIDTH - 16)
        played = min(1.0, music.get('progress_ms', 0) / (music.get('duration_ms') or 1))
        c.rect(8, y + 86, WIDTH - 16, 14, DARK)
        c.rect(8, y + 86, (WIDTH - 16) * played, 14, WHITE if music['is_playing'] else GRAY)

    def _render_navigation(self):
        c = self.canvas
        gps = self._get_gps()
        if not gps['has_fix'] or gps['lat'] is None:
            self._header("MAP")
            c.text("NO GPS", 72, WIDTH / 2, 110, 'center')
            c.text(f"{gps.get('sats_visible', 0)} satellites in view", 34, WIDTH / 2, 210,
                   'center', GRAY)
            return

        surface = self._get_osm_tile(gps['lat'], gps['lon'], speed_mph=gps['speed_mph'])
        if surface:
            c.image(surface, 0, 0, WIDTH, HEIGHT)
        else:
            c.text("Loading map", 36, WIDTH / 2, 70, 'center', GRAY)

        c.circle(WIDTH / 2, HEIGHT / 2, 24, BLACK)
        c.circle(WIDTH / 2, HEIGHT / 2, 14)

        speed = str(int(gps['speed_mph'] or 0))
        width = c.text_width(speed, 64)
        c.rect(0, 288, width + 92, 72, BLACK)
        c.text(speed, 64, 8, 284)
        c.text("MPH", 28, 16 + width, 318)
        c.rect(420, 0, 120, 46, BLACK)
        c.text(self._clock(), 34, WIDTH - 8, 1, 'right')
        c.rect(0, 0, 210, 24, BLACK)
        c.text("© OpenStreetMap", 18, 4, 1, color=GRAY)

    def _render_weather_page(self):
        c = self.canvas
        data, age = self._weather.current()
        gps = self._get_gps()
        self._header((data or {}).get('name') or "WEATHER")

        spot = None
        if gps['has_fix'] and gps['lat'] is not None:
            spot = (gps['lat'], gps['lon'])
        elif data and data.get('coord'):
            spot = (data['coord']['lat'], data['coord']['lon'])
        summary = "Waiting for GPS"
        cx, cy, r = 140, 206, 132
        if spot:
            surface, summary = self._get_radar(*spot)
            if surface:
                c.image(surface, cx - r, cy - r, r * 2, r * 2)
            px_per_mile = r / self.config.RADAR_RADIUS_PX / self._miles_per_px(spot[0])
            for miles in (25, 50):
                c.circle(cx, cy, miles * px_per_mile, (130, 130, 130), outline=3)
            c.text("25 mi", 24, cx, cy + 25 * px_per_mile - 31, 'center', GRAY)
        c.rect(cx - r, cy - r, r * 2, r * 2, GRAY, outline=3)
        c.circle(cx, cy, 12, BLACK)
        c.circle(cx, cy, 8)

        right = WIDTH - 8
        if not data:
            c.text("No weather yet", 32, right, 120, 'right', GRAY, max_w=250, min_size=24)
        else:
            main, wind = data['main'], data.get('wind') or {}
            condition = data['weather'][0]['main']
            c.text(f"{round(main['temp'])}°", 104, right + 2, 40, 'right')
            c.text(SKY.get(condition, condition), 40, right, 158, 'right', max_w=250, min_size=30)
            if age > self.config.WEATHER_STALE_S:
                c.rect(284, 208, 256, 44)
                c.text(f"From {_age_label(age)}", 32, right, 211, 'right', BLACK, max_w=242, min_size=24)
            else:
                feels = round(main.get('feels_like', main['temp']))
                c.text(f"Feels {feels}°", 34, right, 208, 'right')
            c.text(f"Wind {round(wind.get('speed', 0))} {self._cardinal(wind.get('deg'))}",
                   34, right, 252, 'right')
        c.text(summary, 32, right, 306, 'right', max_w=250, min_size=24)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def _status_rows(self) -> List[Tuple[str, str, bool]]:
        """(name, value, healthy) for everything VIVIAN depends on."""
        rows = []
        if self._online is None:
            rows.append(("Internet", "Checking", True))
        else:
            rows.append(("Internet", (self._ip or "OK") if self._online else "OFFLINE", self._online))

        music = read_spotify_data()
        rows.append({
            'ok': ("Spotify", "Playing" if music.get('is_playing') else "OK", True),
            'auth': ("Spotify", "LOGIN EXPIRED", False),
            'offline': ("Spotify", "OFFLINE", False),
        }.get(music.get('status'), ("Spotify", "NOT RUNNING", False)))

        gps = self._get_gps()
        if time.time() - gps.get('timestamp', 0) > 10:
            rows.append(("GPS", "NOT RUNNING", False))
        elif gps['has_fix']:
            rows.append(("GPS", f"{gps.get('sats_used', 0)} satellites", True))
        else:
            rows.append(("GPS", "Searching", True))

        hears = mic_level.age() < 30
        rows.append(("Mic", "OK" if hears else "NO SOUND", hears))

        weather, age = self._weather.current()
        fresh = weather is not None and age < self.config.WEATHER_STALE_S
        rows.append(("Weather", _age_label(age) if weather else "NONE YET", fresh))

        if not self._vitals_enabled:
            rows.append(("VITALS", "Off", True))
        else:
            vitals = self._read_vitals_state()
            connected = bool(vitals and vitals.get('connected'))
            rows.append(("VITALS", "OK" if connected else "NOT CONNECTED", connected))

        temp = self._cpu_temp()
        rows.append(("Computer", f"{temp:.0f}°C" if temp else "--", not temp or temp < 80))
        return rows

    def _problems(self) -> List[str]:
        """Problems worth flagging on Home. Being out of signal is normal in a car."""
        return [name for name, value, healthy in self._status_rows()
                if not healthy and value not in ("OFFLINE", "NONE YET") and name != "Weather"]

    @staticmethod
    def _cpu_temp() -> Optional[float]:
        try:
            with open('/sys/class/thermal/thermal_zone0/temp') as f:
                return int(f.read().strip()) / 1000
        except (OSError, ValueError):
            return None

    def _render_diagnostics(self):
        c = self.canvas
        self._status_shown = time.monotonic()
        self._header("STATUS")
        for i, (name, value, healthy) in enumerate(self._status_rows()):
            y = 50 + i * 38
            if not healthy:
                c.rect(0, y, WIDTH, 37)
            c.text(name, 30, 10, y, color=WHITE if healthy else BLACK)
            c.text(value, 30, WIDTH - 10, y, 'right', GRAY if healthy else BLACK, max_w=330, min_size=24)

        gps = self._get_gps()
        c.rect(0, 318, WIDTH, 4, GRAY)
        if gps['has_fix'] and gps['lat'] is not None:
            where = (f"{abs(gps['lat']):.4f}{'N' if gps['lat'] >= 0 else 'S'}  "
                     f"{abs(gps['lon']):.4f}{'E' if gps['lon'] >= 0 else 'W'}")
            c.text(where, 27, 10, 325)
            if gps['alt'] is not None:
                c.text(f"{int(gps['alt'] * 3.28084)} ft", 27, WIDTH - 10, 325, 'right')
        else:
            c.text("No position yet", 27, 10, 325, color=GRAY)

    # ------------------------------------------------------------------
    # VITALS
    # ------------------------------------------------------------------

    def _render_vitals(self, state: Optional[Dict] = None):
        """Engine telemetry: four big readings, and one bar if anything needs attention."""
        c = self.canvas
        if not state or not state.get('connected'):
            self._header("VITALS")
            detail = (state or {}).get('problem') or "Looking for the Hub"
            c.text("NO SIGNAL" if self._vitals_enabled else "TURNED OFF", 72, WIDTH / 2, 110, 'center')
            c.text(detail if self._vitals_enabled else "Not set up yet",
                   36, WIDTH / 2, 214, 'center', GRAY)
            return

        live = state.get('live') or {}
        if live.get('parked'):
            self._header("VITALS")
            c.text("PARKED", 84, WIDTH / 2, 104, 'center')
            c.text("The Hub is asleep", 36, WIDTH / 2, 214, 'center', GRAY)
            return
        faults = state.get('faults') or []
        if faults:
            notice = faults[0]['name']
        elif live.get('fault_active'):
            notice = "FAULT ACTIVE"
        elif not live:
            notice = "WAITING FOR DATA"
        elif live.get('sim'):
            notice = "SIMULATED DATA"
        else:
            notice = None
        self._header("VITALS" if notice else "ALL NORMAL")
        if notice:
            self._attention_bar(notice)

        bottom = HEIGHT - 48 if notice else HEIGHT
        half = (bottom - 48) / 2
        size = 86 if notice else 108
        readings = (("RPM", 'rpm', "{:.0f}"), ("COOLANT", 'coolant_f', "{:.0f}°"),
                    ("OIL PSI", 'oil_psi', "{:.0f}"), ("VOLTS", 'vbat_v', "{:.1f}"))
        for i, (label, field, fmt) in enumerate(readings):
            x, y = 135 + 270 * (i % 2), 48 + half * (i // 2)
            value = live.get(field)
            c.text(label, 30, x, y + (0 if notice else 3), 'center')
            c.text("--" if value is None else fmt.format(value), size, x,
                   y + 28, 'center', max_w=254, min_size=60)
        c.rect(268, 48, 4, bottom - 48, GRAY)
        c.rect(0, 48 + half - 2, WIDTH, 4, GRAY)

    def _update_alerts(self, state: Optional[Dict], now: float) -> Optional[str]:
        """Track faults. Sets self._alert; returns a new warning to show, if any."""
        if not state or not state.get('connected'):
            # Losing the Hub doesn't mean the engine recovered
            if self._alert and now - self._alert['at'] > self.config.ALERT_HOLD_S:
                self._alert = None
            elif self._alert:
                self._alert['lost'] = True
            return None

        faults = state.get('faults') or []
        critical = next((f for f in faults if f.get('severity') == SEVERITY_CRITICAL), None)
        self._alert = critical and {
            'fault': critical, 'live': state.get('live') or {}, 'at': now, 'lost': False}

        warnings = {f['code']: f['name'] for f in faults if f.get('severity') == SEVERITY_WARNING}
        self._warnings_seen = {code: self._warnings_seen.get(code, now) for code in warnings}
        for code, name in warnings.items():
            if now - self._warnings_seen[code] < self.config.WARNING_BAR_S:
                return name
        return None

    def _render_alert(self):
        c = self.canvas
        fault, live = self._alert['fault'], self._alert['live']
        headline, field, fmt = ALERTS.get(fault['code'], (fault['name'].split(' ', 1), None, ''))
        for i, line in enumerate(headline):
            c.text(line, 74, WIDTH / 2, 24 + i * 76, 'center', max_w=490, min_size=40)
        value = live.get(field) if field else None
        if value is not None:
            c.rect(100, 200, 340, 94)
            c.text(fmt.format(value), 76, WIDTH / 2, 202, 'center', BLACK, max_w=324, min_size=50)
        if self._alert['lost']:
            footer = "LOST SIGNAL - LAST READING"
        elif live.get('sim'):
            footer = "SIMULATED DATA"
        else:
            footer = "" if live.get('rpm') is None else f"{int(live['rpm'])} RPM"
        c.text(footer, 32, WIDTH / 2, 299, 'center', max_w=496, min_size=24)
        if int(time.monotonic() * 2) % 2 == 0:
            c.rect(0, 0, WIDTH, HEIGHT, outline=14)

    # ------------------------------------------------------------------
    # Voice, boot, sentry, idle clock
    # ------------------------------------------------------------------

    def _render_assistant_overlay(self, state_data: Dict):
        """Full-screen assistant state (listening, transcribed, thinking, speaking, error)."""
        c = self.canvas
        state = state_data.get('state', 'listening')
        transcript = state_data.get('transcript', '')
        if state == 'listening':
            c.text("LISTENING", 62, WIDTH / 2, 36, 'center')
            self._voice_bars(mic_level.level(), 220, 105)
        elif state == 'speaking':
            c.paragraph(transcript, 8, 96, sizes=(38, 32, 28))
            self._voice_bars(self._read_tts_amplitude(), 200, 85)
            c.text("VIVIAN", 48, WIDTH / 2, 298, 'center')
        elif state == 'error':
            c.text("ERROR", 62, WIDTH / 2, 50, 'center')
            c.paragraph(transcript, 150, 190, sizes=(40, 34, 28))
        else:
            c.paragraph(transcript, 24, 240, sizes=(52, 44, 36, 30))
            if state == 'thinking':
                c.text("THINKING", 52, WIDTH / 2, 284, 'center')

    def _render_boot(self):
        has_logo = self._draw_logo(50, 130)
        self.canvas.text("VIVIAN", 52, WIDTH / 2, 196 if has_logo else 120, 'center')
        self.canvas.text("Starting", 36, WIDTH / 2, 276, 'center', GRAY)

    def _render_idle_clock(self):
        """Parked a long time: a small clock that wanders, so nothing burns in."""
        step = int(time.monotonic() // 30)
        self.canvas.text(self._clock(), 60, 20 + (step * 97) % 320, 10 + (step * 61) % 260, color=GRAY)

    def _render_sentry(self, flash_on):
        """Camera feed with flashing status text.

        Distinguishes three states so a stale/missing frame never masquerades
        as a live feed: fresh frame -> ACTIVE, no frame yet -> STARTING,
        frame older than 3s -> NO FEED (writer died or camera lost).
        """
        c = self.canvas
        frame_exists = os.path.exists(SENTRY_FRAME_FILE)
        fresh = False
        try:
            if frame_exists and time.time() - os.path.getmtime(SENTRY_FRAME_FILE) < 3.0:
                import cv2
                img = cv2.imread(SENTRY_FRAME_FILE, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    size = c.surface.get_size()
                    img = (cv2.resize(img, size) * 0.35).astype(np.uint8)
                    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    c.surface.blit(pygame.image.fromstring(rgb.tobytes(), size, 'RGB'), (0, 0))
                    fresh = True
        except Exception:
            fresh = False  # Black background fallback

        if flash_on:
            status = "ACTIVE" if fresh else "NO FEED" if frame_exists else "STARTING"
            c.text("SENTRY MODE", 60, WIDTH / 2, 90, 'center')
            c.text(status, 60, WIDTH / 2, 160, 'center')

        # Last threat event stays up between flashes
        last = self._read_sentry_status()
        if last:
            header, detail = last
            c.text(header, 32, WIDTH / 2, 272 if detail else 312, 'center', max_w=WIDTH - 16, min_size=24)
            if detail:
                c.text(detail, 30, WIDTH / 2, 316, 'center', max_w=WIDTH - 16, min_size=22)

    SENTRY_STATUS_PATH = "/tmp/vivian_sentry_status.json"

    def _read_sentry_status(self):
        """Return (header, detail) for the last sentry event, or None.

        header is a short status line (threat level + time); detail is the
        longer human description (shown on a second line, empty for plain
        events). Threat level is on a 1-10 scale.
        """
        try:
            if not os.path.exists(self.SENTRY_STATUS_PATH):
                return None
            with open(self.SENTRY_STATUS_PATH) as f:
                data = json.load(f)
            event = data.get("event", "")
            level = data.get("level")
            desc = data.get("description", "")
            when = data.get("time_str", "")
            if level is not None:
                header = f"THREAT {level}/10   {when}".strip()
                detail = desc
            else:
                header = f"{when}   {event}".strip()
                detail = ""
            return (header, detail)
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def clear(self):
        """Clear the display to black."""
        if self.canvas:
            self.canvas.clear()
            self._flip()

    def show_boot(self, until: Optional[threading.Event] = None, timeout: float = 90.0):
        """Show the splash until `until` is set, or for BOOT_DURATION without one."""
        self.canvas.clear()
        self._render_boot()
        self._flip()
        if until is None:
            time.sleep(self.config.BOOT_DURATION)
            return
        deadline = time.monotonic() + timeout
        while not until.wait(0.1) and time.monotonic() < deadline:
            pygame.event.pump()

    def _note_activity(self, active: bool, mode: int, now: float):
        gps = self._get_gps()
        moving = gps['has_fix'] and (gps.get('speed_mph') or 0) >= 3
        self._has_moved = self._has_moved or moving
        lost_gps_mid_drive = self._has_moved and not gps['has_fix']
        if active or moving or lost_gps_mid_drive or mode != self._last_mode:
            self._last_activity = now
        self._last_mode = mode

    def _render_frame(self, sentry_flash: bool) -> float:
        """Draw whatever matters most right now. Returns seconds until the next frame."""
        now = time.monotonic()
        vitals = self._read_vitals_state()
        warning = self._update_alerts(vitals, now)
        sentry = os.path.exists(self.config.SENTRY_FLAG_PATH)
        assistant = self._read_assistant_state()
        mode = self._read_display_mode()
        self._note_activity(bool(self._alert or warning or sentry or assistant), mode, now)

        if self._alert:
            self._render_alert()
            return self.config.DISPLAY_REFRESH
        if sentry:
            self._render_sentry(sentry_flash)
            return 0.1
        if assistant:
            self._render_assistant_overlay(assistant)
            return 0.04 if assistant.get('state') in ('listening', 'speaking') else 0.25
        if self._idle_clock_s and now - self._last_activity > self._idle_clock_s:
            self._render_idle_clock()
            return self.config.DISPLAY_REFRESH

        if mode == 4:  # the switch position wired to the "unused" pin
            self._render_vitals(vitals)
        else:
            {1: self._render_navigation, 2: self._render_weather_page,
             3: self._render_diagnostics}.get(mode, self._render_main)()
            if warning:
                self._attention_bar(f"WARNING: {warning}")
        return self.config.DISPLAY_REFRESH

    def run_daemon(self):
        """Main loop: draws until stopped, waking early when something changes."""
        sentry_flash, sentry_toggle = True, time.monotonic()
        draw_failing = False
        self.running = True
        self._start_network_thread()  # HTTP must not run in this loop

        try:
            while self.running:
                # Drain pygame events to prevent OS from thinking we're frozen
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                        return

                now = time.monotonic()
                if now - sentry_toggle >= (self.config.SENTRY_FLASH_ON if sentry_flash
                                           else self.config.SENTRY_FLASH_OFF):
                    sentry_flash, sentry_toggle = not sentry_flash, now

                self._wake.clear()
                self.canvas.clear()
                delay = self.config.DISPLAY_REFRESH
                try:
                    delay = self._render_frame(sentry_flash)
                    draw_failing = False
                except Exception as e:
                    # One bad frame must not leave the CRT dead until restart
                    if not draw_failing:
                        logger.error(f"CRT frame error: {e}", exc_info=True)
                    draw_failing = True

                self._flip(dim=self._alert is None)
                self._wake.wait(delay)

        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            self.clear()

    def stop(self):
        """Stop the daemon loop (thread-safe)."""
        self.running = False
        self._wake.set()

    def test(self, seconds: float = 60.0):
        """Border test: steps through box sizes, showing each one's number. The
        largest box with all four sides visible is the value for crt.fill."""
        w, h = self.hw_size
        for i in range(int(seconds / 4)):
            percent = (75, 80, 85, 90, 95, 100)[i % 6]
            bw, bh = w * percent // 100, h * percent // 100
            left, top = (w - bw) // 2, (h - bh) // 2
            self.hw_screen.fill(BLACK)
            self.canvas.clear()
            self.canvas.text(str(percent), 160, WIDTH / 2, 80, 'center')
            self.hw_screen.blit(self.canvas.surface, (
                (w - self.canvas.surface.get_width()) // 2, (h - self.canvas.surface.get_height()) // 2))
            for x, y, dx, dy in ((left, top, bw, 2), (left, top + bh - 2, bw, 2),
                                 (left, top, 4, bh), (left + bw - 4, top, 4, bh)):
                self.hw_screen.fill(WHITE, (x, y, dx, dy))
            pygame.display.flip()
            pygame.event.pump()
            time.sleep(4)

    def cleanup(self):
        """Shut down pygame."""
        self.clear()
        pygame.quit()


# ------------------------------------------------------------------
# Standalone CLI
# ------------------------------------------------------------------

def set_sentry_mode(enabled):
    try:
        if enabled:
            with open(Config.SENTRY_FLAG_PATH, "w") as f:
                f.write("on\n")
            print("Sentry mode enabled")
        else:
            if os.path.exists(Config.SENTRY_FLAG_PATH):
                os.remove(Config.SENTRY_FLAG_PATH)
            print("Sentry mode disabled")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="VIVIAN CRT Display")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--boot", action="store_true", help="Show boot splash")
    group.add_argument("--daemon", action="store_true", help="Run the display (default)")
    group.add_argument("--sentry-on", action="store_true", help="Set sentry flag")
    group.add_argument("--sentry-off", action="store_true", help="Clear sentry flag")
    group.add_argument("--clear", action="store_true", help="Clear display")
    group.add_argument("--test", action="store_true", help="Show the border test for 60 seconds")
    args = parser.parse_args()

    if args.sentry_on or args.sentry_off:
        set_sentry_mode(args.sentry_on)
        return

    crt = CRTDisplay().init_display()
    try:
        if args.boot:
            crt.show_boot()
        elif args.clear:
            crt.clear()
        elif args.test:
            crt.test()
        else:
            crt.run_daemon()
    except KeyboardInterrupt:
        pass
    finally:
        crt.cleanup()


if __name__ == "__main__":
    main()
