"""Shared OpenStreetMap tile store for the CRT and Glass HUD, cached on disk."""

import io
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from typing import Optional, Tuple

import requests
from PIL import Image

logger = logging.getLogger(__name__)

TILE_PX = 256
CACHE_DIR = os.path.expanduser("~/.cache/vivian_tiles")
MAX_AGE_S = 30 * 86400
MAX_DISK_TILES = 5000
MEMORY_TILES = 24
OFFLINE_BACKOFF_S = 15


def zoom_for_speed(speed_mph) -> int:
    """Wider view the faster we go: 17 is ~250ft across, 12 is ~5mi."""
    for limit, zoom in ((5, 17), (15, 16), (35, 15), (55, 14), (70, 13)):
        if (speed_mph or 0) < limit:
            return zoom
    return 12


def world_px(lat, lon, zoom) -> Tuple[float, float]:
    n = TILE_PX * 2 ** zoom
    lat_rad = math.radians(lat)
    return ((lon + 180) / 360 * n,
            (1 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2 * n)


def moved_px(a, b, zoom) -> float:
    """On-screen distance between two (lat, lon) points at this zoom."""
    ax, ay = world_px(*a, zoom)
    bx, by = world_px(*b, zoom)
    return math.hypot(ax - bx, ay - by)


class TileStore:
    def __init__(self, cache_dir: str = CACHE_DIR):
        self._dir = cache_dir
        self._lock = threading.Lock()
        self._memory: "OrderedDict[tuple, Image.Image]" = OrderedDict()
        self._session = requests.Session()
        self._session.headers['User-Agent'] = 'VIVIAN/1.0'
        self._offline_until = 0.0
        self._pruned = False

    def render(self, lat, lon, zoom, width, height) -> Tuple[Optional[Image.Image], bool]:
        """Map crop centred on (lat, lon), and whether every tile was available.

        The image is None when no tile was available, so callers keep the map
        they already have instead of replacing it with a blank one.
        """
        cx, cy = world_px(lat, lon, zoom)
        left, top = int(cx) - width // 2, int(cy) - height // 2
        canvas = Image.new('RGB', (width, height), (255, 255, 255))
        found = missing = 0
        with self._lock:
            for ty in range(top // TILE_PX, (top + height - 1) // TILE_PX + 1):
                for tx in range(left // TILE_PX, (left + width - 1) // TILE_PX + 1):
                    tile = self._tile(zoom, tx, ty)
                    if tile is None:
                        missing += 1
                    else:
                        found += 1
                        canvas.paste(tile, (tx * TILE_PX - left, ty * TILE_PX - top))
        return (canvas if found else None), missing == 0

    def _tile(self, z, x, y) -> Optional[Image.Image]:
        key = (z, x, y)
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key]

        path = os.path.join(self._dir, str(z), str(x), f"{y}.png")
        tile, fresh = self._read_disk(path)
        if not fresh:
            tile = self._download(z, x, y, path) or tile
        if tile is not None:
            self._memory[key] = tile
            if len(self._memory) > MEMORY_TILES:
                self._memory.popitem(last=False)
        return tile

    @staticmethod
    def _read_disk(path) -> Tuple[Optional[Image.Image], bool]:
        try:
            age = time.time() - os.path.getmtime(path)
            with open(path, 'rb') as f:
                return Image.open(io.BytesIO(f.read())).convert('RGB'), age < MAX_AGE_S
        except Exception:
            # Missing, or truncated by ignition-off mid-write: fetch it again.
            return None, False

    def _download(self, z, x, y, path) -> Optional[Image.Image]:
        if time.monotonic() < self._offline_until:
            return None
        try:
            r = self._session.get(f"https://tile.openstreetmap.org/{z}/{x}/{y}.png", timeout=5)
            r.raise_for_status()
            tile = Image.open(io.BytesIO(r.content)).convert('RGB')
        except Exception as e:
            # Back off as a whole, or every missing tile costs its own timeout.
            self._offline_until = time.monotonic() + OFFLINE_BACKOFF_S
            logger.debug(f"Map tile download failed: {e}")
            return None
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + '.tmp', 'wb') as f:
                f.write(r.content)
            os.replace(path + '.tmp', path)
            if not self._pruned:
                self._pruned = True
                self._prune()
        except OSError as e:
            logger.debug(f"Map tile not saved: {e}")
        return tile

    def _prune(self):
        """Once per run, drop the oldest tiles beyond the cap (~20KB each)."""
        files = [os.path.join(d, f) for d, _, names in os.walk(self._dir) for f in names]
        if len(files) > MAX_DISK_TILES:
            files.sort(key=os.path.getmtime)
            for old in files[:len(files) - MAX_DISK_TILES]:
                os.remove(old)


tiles = TileStore()
