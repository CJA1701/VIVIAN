"""Keeps short voice clips on the Pi, for training the wake word and comparing
speech-to-text models later.

What is kept, each in its own folder under voice_log/:
  wake/     the seconds that set off the wake word
  missed/   something that sounded a bit like it but wasn't enough
  button/   the seconds before a button press, often a wake word that failed
  command/  what was said to VIVIAN, with what whisper heard
  noise/    road noise with nobody talking

Conversation is not kept: outside the cases above the audio only passes through
a few seconds of memory. index.jsonl has a line for every clip. It records the
car's speed but never its position. Nothing here is uploaded.
"""

import atexit
import json
import logging
import queue
import shutil
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

GPS_SHARED_FILE = "/tmp/vivian_gps.json"
VITALS_SHARED_FILE = "/tmp/vivian_vitals.json"

RATE = 16000
WAKE_S = 4.0            # how much to keep from before a trigger
MISSED_SCORE = 0.15     # a quiet cabin stays under 0.02
MISSED_AFTER_S = 1.0    # let the word finish, and see if it triggers after all
MISSED_GAP_S = 5.0
NOISE_S = 10.0
NOISE_MAX_SPEECH = 0.3  # voice detector's score; above this somebody may be talking
NOISE_DRIVING_MPH = 5
NOISE_PARKED_EVERY = 12  # parked cabins all sound the same: one for every 12 driving
MIN_FREE_MB = 2000


def _shared(path, max_age_s=10):
    try:
        with open(path) as f:
            data = json.load(f)
        return data if time.time() - data.get('timestamp', 0) < max_age_s else {}
    except (OSError, ValueError):
        return {}


class VoiceLog:
    """Every public method is safe to call from the audio path: they never raise,
    and all disk work happens on a thread of its own."""

    def __init__(self, settings=None, base_dir=None):
        settings = settings or {}
        self.enabled = bool(settings.get('enabled', False))
        folder = Path(settings.get('dir', 'voice_log')).expanduser()
        self.dir = folder if folder.is_absolute() else Path(base_dir or Path(__file__).parent) / folder
        self.max_bytes = float(settings.get('max_mb', 5000)) * 1e6
        self.noise_every_s = float(settings.get('noise_every_minutes', 5)) * 60
        self._recent = deque()
        self._samples = 0
        self._loudest_speech = deque()
        self._missed = None         # (when, best score)
        self._last_missed = -1e9
        self._last_noise = time.monotonic()
        self._count = 0
        self._queue = queue.Queue(maxsize=40)
        if not self.enabled:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.dir.chmod(0o700)
        except OSError as e:
            logger.error(f"Voice log off, can't use {self.dir}: {e}")
            self.enabled = False
            return
        threading.Thread(target=self._writer, daemon=True, name="voice-log").start()
        atexit.register(self.flush)
        logger.info(f"Voice log on: {self.dir} (up to {self.max_bytes / 1e6:.0f} MB)")

    # -- From the wake word loop -------------------------------------------

    def restart(self):
        """The microphone was reopened: what came before isn't continuous."""
        self._recent.clear()
        self._loudest_speech.clear()
        self._samples = 0
        self._missed = None

    def hear(self, samples: np.ndarray):
        """16kHz audio, before the wind-noise filter."""
        if not self.enabled or not samples.size:
            return
        self._recent.append(samples)
        self._samples += samples.size
        while self._recent and self._samples - self._recent[0].size >= NOISE_S * RATE:
            self._samples -= self._recent.popleft().size

    def scored(self, score, speech):
        """The wake word score and voice detector score for the latest frame."""
        if not self.enabled:
            return
        try:
            now = time.monotonic()
            if speech is not None:
                self._loudest_speech.append((now, float(speech)))
                while now - self._loudest_speech[0][0] > NOISE_S:
                    self._loudest_speech.popleft()

            if score is not None and score >= MISSED_SCORE and now - self._last_missed > MISSED_GAP_S:
                when, best = self._missed or (now, 0.0)
                self._missed = (when, max(best, float(score)))
            if self._missed and now - self._missed[0] >= MISSED_AFTER_S:
                self._keep('missed', WAKE_S, score=round(self._missed[1], 3))
                self._missed, self._last_missed = None, now

            if now - self._last_noise >= self.noise_every_s and self._quiet():
                mph = self._speed()
                driving = mph is not None and mph >= NOISE_DRIVING_MPH
                if driving or now - self._last_noise >= self.noise_every_s * NOISE_PARKED_EVERY:
                    self._keep('noise', NOISE_S)
                    self._last_noise = now
                else:
                    self._loudest_speech.clear()  # look again in ten seconds, not every frame
        except Exception as e:
            logger.warning(f"Voice log: {e}")

    def triggered(self, kind, score=None):
        """The wake word ('wake') or the button ('button') just went off."""
        if not self.enabled:
            return
        self._missed = None
        self._keep(kind, WAKE_S, score=None if score is None else round(float(score), 3))

    def _quiet(self):
        """Nobody has spoken for as long as a noise clip lasts."""
        heard = self._loudest_speech
        return (self._samples >= (NOISE_S - 0.5) * RATE and len(heard) > 1
                and heard[-1][0] - heard[0][0] >= NOISE_S - 0.5
                and max(s for _, s in heard) < NOISE_MAX_SPEECH)

    # -- From an interaction -------------------------------------------------

    def take(self, wav_path):
        """Read a recording before the transcriber deletes it."""
        if not self.enabled:
            return None
        try:
            with wave.open(str(wav_path), 'rb') as w:
                return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        except Exception as e:
            logger.warning(f"Voice log: {e}")
            return None

    def command(self, samples, text, model=None):
        """What was said, and what whisper made of it. text None: it failed."""
        if self.enabled and samples is not None and samples.size:
            self._put('command', samples, text=text, model=model)

    # -- Saving ----------------------------------------------------------------

    @staticmethod
    def _speed():
        gps = _shared(GPS_SHARED_FILE)
        return gps.get('speed_mph') if gps.get('has_fix') else None

    def _keep(self, kind, seconds, **facts):
        if self._recent:
            self._put(kind, np.concatenate(self._recent)[-int(seconds * RATE):], **facts)

    def _put(self, kind, samples, **facts):
        try:
            self._queue.put_nowait((kind, samples, datetime.now(), facts))
        except queue.Full:
            logger.warning("Voice log is behind, dropped a clip")

    def flush(self, timeout_s=2.0):
        end = time.monotonic() + timeout_s
        while self._queue.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.02)

    def _writer(self):
        try:
            self._prune()
        except Exception as e:
            logger.warning(f"Voice log cleanup: {e}")
        while True:
            job = self._queue.get()
            try:
                self._save(*job)
            except Exception as e:
                logger.warning(f"Voice log could not save a clip: {e}")
            finally:
                self._queue.task_done()

    def _save(self, kind, samples, when, facts):
        if shutil.disk_usage(self.dir).free < MIN_FREE_MB * 1e6:
            logger.warning("Voice log paused: the card is nearly full")
            return
        folder = self.dir / kind
        folder.mkdir(exist_ok=True)
        # The clock can jump back at boot, so a time alone may repeat
        path = folder / f"{when:%Y%m%d_%H%M%S}_{time.monotonic_ns() // 1000000 % 1000000:06d}.wav"
        with wave.open(str(path), 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
        mph = self._speed()
        rpm = (_shared(VITALS_SHARED_FILE).get('live') or {}).get('rpm')
        entry = dict(file=f"{kind}/{path.name}", kind=kind, time=when.isoformat(timespec='seconds'),
                     seconds=round(len(samples) / RATE, 1),
                     speed_mph=None if mph is None else round(mph), rpm=rpm, **facts)
        with open(self.dir / 'index.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        logger.info(f"Voice log: kept {entry['file']} ({entry['seconds']}s)")
        self._count += 1
        if self._count % 50 == 0:
            self._prune()

    def _prune(self):
        """Over the limit: drop the oldest clips, and their lines in the index."""
        clips = [(p.stat().st_mtime, p.stat().st_size, p) for p in self.dir.glob('*/*.wav')]
        total = sum(size for _, size, _ in clips)
        if total <= self.max_bytes:
            return
        gone = set()
        for _, size, path in sorted(clips):
            if total <= self.max_bytes * 0.95:
                break
            path.unlink(missing_ok=True)
            gone.add(f"{path.parent.name}/{path.name}")
            total -= size
        index = self.dir / 'index.jsonl'
        if index.exists():
            kept = []
            for line in index.read_text(encoding='utf-8').splitlines():
                try:
                    if json.loads(line)['file'] not in gone:
                        kept.append(line + '\n')
                except (ValueError, KeyError):
                    pass  # cut short by a power loss
            new = index.with_suffix('.tmp')
            new.write_text(''.join(kept), encoding='utf-8')
            new.replace(index)
        logger.info(f"Voice log: removed the {len(gone)} oldest clips to stay under {self.max_bytes / 1e6:.0f} MB")
