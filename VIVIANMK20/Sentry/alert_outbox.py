"""Durable alert delivery for the sentry.

Every alert is written to disk first and deleted only once it has been
delivered, so a dead spot, a stalled server or a reboot delays it instead of
losing it. Discord and email run independently: one can't hold up the other.
"""

import json
import logging
import os
import smtplib
import threading
import time
import uuid
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pytz
import requests

logger = logging.getLogger(__name__)

RETRY_DELAYS_S = (5, 15, 30, 60, 120, 300)
MAX_AGE_S = 48 * 3600
MAX_QUEUED = 200
LATE_AFTER_S = 120

VEHICLE = "1969 Mustang"


class PermanentFailure(Exception):
    """The server understood and refused; sending the same thing again is pointless."""


def severity(level: int) -> str:
    return "LOW" if level <= 3 else "MODERATE" if level <= 6 else "HIGH" if level <= 8 else "CRITICAL"


def _late_note(job: Dict) -> str:
    late = time.time() - job['created']
    return f"Delivered {late / 60:.0f} min late (no connection at the time)." if late > LATE_AFTER_S else ""


class AlertOutbox:
    def __init__(self, directory: Path, settings: Dict, timezone: str = "US/Eastern"):
        """settings is the parsed sentry_config.yaml."""
        self._dir = Path(directory)
        self._tz = pytz.timezone(timezone)
        email = settings.get('email') or {}
        self._email = email
        self._webhook = (settings.get('discord') or {}).get('webhook_url', '')
        self._channels: Dict[str, Callable[[Dict], None]] = {}
        if self._webhook:
            self._channels['discord'] = self._send_discord
        if email.get('sender') and email.get('app_password') and email.get('recipient'):
            self._channels['email'] = self._send_email
        self._wake = {name: threading.Event() for name in self._channels}
        self._sequence = 0
        self._lock = threading.Lock()
        for name in self._channels:
            (self._dir / name).mkdir(parents=True, exist_ok=True)
            threading.Thread(target=self._deliver, args=(name,), name=f"alerts-{name}",
                             daemon=True).start()
        if not self._channels:
            logger.warning("Sentry alerts: neither Discord nor email is configured")

    @property
    def channels(self) -> List[str]:
        return list(self._channels)

    def send(self, title: str, text: str, level: Optional[int] = None,
             location: str = '', image: Optional[Path] = None,
             video: Optional[Path] = None, only: Optional[str] = None):
        """Queue an alert on every channel, or just one. Returns immediately."""
        now = time.time()
        job = {
            'title': title, 'text': text, 'level': level, 'location': location,
            'image': str(image) if image else None, 'video': str(video) if video else None,
            'created': now,
            'when': datetime.fromtimestamp(now, self._tz).strftime("%b %d, %I:%M:%S %p %Z"),
        }
        for name in self._channels:
            if only and name != only:
                continue
            with self._lock:
                self._sequence += 1
                filename = f"{int(now * 1000):014d}-{self._sequence:05d}-{uuid.uuid4().hex[:6]}.json"
            path = self._dir / name / filename
            try:
                tmp = path.with_suffix('.tmp')
                with open(tmp, 'w') as f:
                    json.dump(job, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
            except OSError as e:
                # A full SD card must not silence the alarm: try once from memory
                logger.error(f"Could not save alert, sending it directly: {e}")
                threading.Thread(target=self._send_once, args=(name, job), daemon=True).start()
            self._wake[name].set()

    def pending(self) -> int:
        return sum(len(list((self._dir / name).glob('*.json'))) for name in self._channels)

    def _send_once(self, name: str, job: Dict):
        try:
            self._channels[name](job)
        except Exception as e:
            logger.error(f"Direct {name} alert failed: {type(e).__name__}")

    def _deliver(self, name: str):
        failures = 0
        while True:
            self._wake[name].clear()
            try:
                all_sent = self._drain(name)
            except Exception as e:
                logger.error(f"Alert delivery error ({name}): {type(e).__name__}: {e}")
                all_sent = False
            if all_sent:
                failures = 0
                self._wake[name].wait()
            else:
                delay = RETRY_DELAYS_S[min(failures, len(RETRY_DELAYS_S) - 1)]
                failures += 1
                self._wake[name].wait(delay)

    def _drain(self, name: str) -> bool:
        paths = sorted((self._dir / name).glob('*.json'))
        all_sent = True
        for old in paths[:-MAX_QUEUED]:
            self._finish(old, None)
        for path in paths[-MAX_QUEUED:]:
            try:
                with open(path) as f:
                    job = json.load(f)
            except (OSError, ValueError):
                self._finish(path, None)  # cut off by a power loss mid-write
                continue
            if time.time() - job['created'] > MAX_AGE_S:
                self._finish(path, job)
                continue
            try:
                self._channels[name](job)
                logger.info(f"Alert delivered ({name}): {job['title']}")
                self._finish(path, job)
            except PermanentFailure as e:
                logger.error(f"Alert refused ({name}), dropping it: {e}")
                self._finish(path, job)
            except Exception as e:
                # Exception text can contain the webhook URL, so log the type only
                logger.warning(f"Alert not delivered yet ({name}): {type(e).__name__}")
                all_sent = False
                if not isinstance(e, (requests.HTTPError, smtplib.SMTPResponseException)):
                    break  # no connection, so the rest would fail too
        return all_sent

    @staticmethod
    def _finish(path: Path, job: Optional[Dict]):
        path.unlink(missing_ok=True)
        if job and job.get('video'):
            Path(job['video']).unlink(missing_ok=True)  # the compressed copy, not the original

    # ------------------------------------------------------------------
    # Channels
    # ------------------------------------------------------------------

    def _send_discord(self, job: Dict):
        level = job['level']
        color = 0x3498DB if level is None else (
            0x2ECC71 if level <= 3 else 0xF39C12 if level <= 6 else 0xE74C3C if level <= 8 else 0x8B0000)
        text = "\n".join(filter(None, [job['text'], job['location'], _late_note(job)]))
        embed = {'title': job['title'][:256], 'description': text[:4000], 'color': color,
                 'footer': {'text': f"VIVIAN Sentry  |  {job['when']}"}}
        files = {}
        for key, mime in (('image', 'image/jpeg'), ('video', 'video/mp4')):
            path = Path(job[key]) if job.get(key) else None
            if path and path.exists():
                files[f'files[{len(files)}]'] = (path.name, path.read_bytes(), mime)
                if key == 'image':
                    embed['image'] = {'url': f'attachment://{path.name}'}
        payload = {'embeds': [embed]}
        if files:
            r = requests.post(self._webhook, data={'payload_json': json.dumps(payload)},
                              files=files, timeout=(10, 90))
        else:
            r = requests.post(self._webhook, json=payload, timeout=(10, 20))
        if r.status_code == 413 and job.get('video'):
            raise PermanentFailure("clip too large")
        if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
            raise PermanentFailure(f"HTTP {r.status_code}")
        r.raise_for_status()

    def _send_email(self, job: Dict):
        level = job['level']
        prefix = f"[{severity(level)} {level}/10] " if level is not None else ""
        message = EmailMessage()
        message['From'] = self._email['sender']
        message['To'] = self._email['recipient']
        message['Subject'] = f"{prefix}{VEHICLE}: {job['title']}"
        message.set_content("\n\n".join(filter(None, [
            job['text'], job['location'], f"Time: {job['when']}", _late_note(job), "VIVIAN Sentry"])))
        image = Path(job['image']) if job.get('image') else None
        if image and image.exists():
            message.add_attachment(image.read_bytes(), maintype='image', subtype='jpeg',
                                   filename=image.name)
        with smtplib.SMTP(self._email.get('smtp_server', 'smtp.gmail.com'),
                          self._email.get('smtp_port', 587), timeout=20) as server:
            server.starttls()
            server.login(self._email['sender'], self._email['app_password'])
            server.send_message(message)
