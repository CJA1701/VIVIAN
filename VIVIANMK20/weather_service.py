"""One shared current-weather cache for the CRT, Glass HUD and dashboard."""

import json
import logging
import math
import threading
import time
from typing import Dict, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

WEATHER_API_URL = "https://api.openweathermap.org/data/2.5/weather"
GPS_SHARED_FILE = "/tmp/vivian_gps.json"

REFRESH_S = 300
RETRY_S = 20
MOVE_CHECK_S = 30
MOVE_REFETCH_KM = 15


class WeatherService:
    """Non-blocking: current() returns the cache and refreshes in the background."""

    def __init__(self, weather_config: Dict):
        cfg = weather_config or {}
        self._api_key = cfg.get('api_key', '')
        self._city = ",".join(filter(None, [
            cfg.get('city'), cfg.get('state'), cfg.get('country', 'US'),
        ]))
        self._lock = threading.Lock()
        self._data: Optional[Dict] = None
        self._fetched_at = 0.0
        self._location: Optional[Tuple[float, float]] = None
        self._next_fetch = 0.0
        self._next_move_check = 0.0
        self._fetching = False
        self._failing = False

    def current(self) -> Tuple[Optional[Dict], Optional[float]]:
        """(OpenWeather response, age in seconds), or (None, None) before the first success."""
        now = time.monotonic()
        with self._lock:
            if self._api_key and not self._fetching:
                due = now >= self._next_fetch
                if not due and not self._failing and now >= self._next_move_check:
                    self._next_move_check = now + MOVE_CHECK_S
                    due = self._has_moved()
                if due:
                    self._fetching = True
                    threading.Thread(target=self._fetch, name="weather", daemon=True).start()
            if self._data is None:
                return None, None
            return self._data, now - self._fetched_at

    def summary(self, max_age_s: float = 3600) -> Optional[Dict]:
        """{'temp_f', 'condition'} for the HUD/dashboard; None once it is too old to trust."""
        data, age = self.current()
        if data is None or age > max_age_s:
            return None
        return {'temp_f': round(data['main']['temp']), 'condition': data['weather'][0]['main']}

    def _has_moved(self) -> bool:
        here = self._gps_position()
        if here is None:
            return False
        if self._location is None:
            return True
        dlat = here[0] - self._location[0]
        dlon = (here[1] - self._location[1]) * math.cos(math.radians(here[0]))
        return math.hypot(dlat, dlon) * 111.2 > MOVE_REFETCH_KM

    @staticmethod
    def _gps_position() -> Optional[Tuple[float, float]]:
        try:
            with open(GPS_SHARED_FILE) as f:
                gps = json.load(f)
            if gps.get('has_fix') and time.time() - gps.get('timestamp', 0) < 10:
                return round(gps['lat'], 2), round(gps['lon'], 2)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _fetch(self):
        here = self._gps_position()
        params = {'appid': self._api_key, 'units': 'imperial'}
        if here:
            params.update(lat=here[0], lon=here[1])
        else:
            params['q'] = self._city
        data = None
        try:
            r = requests.get(WEATHER_API_URL, params=params, timeout=5)
            r.raise_for_status()
            data = r.json()
            data['main']['temp'], data['weather'][0]['main']
        except Exception as e:
            data = None
            # Never log the exception text: it contains the URL, API key included.
            if not self._failing:
                logger.warning(f"Weather fetch failed ({type(e).__name__}), retrying every {RETRY_S}s")
        finally:
            now = time.monotonic()
            with self._lock:
                self._fetching = False
                self._failing = data is None
                if data is None:
                    self._next_fetch = now + RETRY_S
                else:
                    self._data = data
                    self._fetched_at = now
                    self._location = here
                    self._next_fetch = now + REFRESH_S


_shared: Optional[WeatherService] = None
_shared_lock = threading.Lock()


def shared(weather_config: Dict) -> WeatherService:
    """The process-wide instance; the first caller's config wins (they all pass `weather:`)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = WeatherService(weather_config)
        return _shared
