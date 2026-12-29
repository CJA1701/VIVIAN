import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytz
import yaml

SENTRY_DIR = Path(__file__).parent / 'Sentry'
sys.path.insert(0, str(SENTRY_DIR))

from alert_outbox import VEHICLE, AlertOutbox  # noqa: E402  (light: no ML imports)

logger = logging.getLogger(__name__)

# CRT display sentry flag file path
SENTRY_FLAG_PATH = "/tmp/vivian_sentry_enabled"

# Shared camera frame for CRT display during sentry mode
SENTRY_FRAME_PATH = "/tmp/vivian_sentry_frame.jpg"

# Last threat assessment, for the CRT / dashboard / Glass to display
SENTRY_STATUS_PATH = "/tmp/vivian_sentry_status.json"

# Exists exactly while the car should be guarded. Deliberately not in /tmp:
# finding it at startup means power was lost or VIVIAN died while armed.
ARMED_PATH = Path(__file__).parent / 'sentry_armed.json'
MAX_REARMS = 3          # in a row; stops a crash loop from re-arming forever
STABLE_AFTER_S = 600    # an armed run this long resets that count

# Pre-cached WAV audio directory (populated by Sentry/generate_audio.py)
AUDIO_DIR = SENTRY_DIR / 'audio'

# Image extensions recognized in the face database (flat-file layout)
FACE_IMAGE_EXTS = {'.jpg', '.jpeg', '.png'}

END_MESSAGES = {
    'manual_stop': ("Sentry off", "Turned off remotely."),
    'camera_failed': ("Sentry did NOT start", "The camera didn't respond. The car is not being watched."),
    'camera_lost': ("Sentry stopped", "The camera was lost and didn't come back. The car is not being watched."),
    'error': ("Sentry stopped", "Something went wrong. The car is not being watched."),
}


class SentryController:
    """Bridge between VIVIAN and the vehicle sentry.

    Arms it, reports how each run ended, and remembers across a power loss
    that the car was meant to be guarded.
    """

    def __init__(self, config, tts, hardware):
        self.config = config
        self.tts = tts
        self.hardware = hardware

        # Resolve sentry config path relative to this file's directory
        sentry_cfg = self.config.sentry
        cfg_path = sentry_cfg.get('config_path', 'Sentry/sentry_config.yaml')
        self.sentry_config_path = Path(__file__).parent / cfg_path

        # TTS output device for sentry announcements
        self.tts_output = sentry_cfg.get('tts_output', 'internal_plug')

        # Created now, not at arming, so alerts still queued from before a
        # power loss go out as soon as VIVIAN is back.
        try:
            with open(self.sentry_config_path) as f:
                settings = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as e:
            logger.error(f"Sentry config unreadable, alerts disabled: {e}")
            settings = {}
        self.outbox = AlertOutbox(SENTRY_DIR / 'outbox', settings, self.config.timezone)

        self._active = False
        self._stop_requested = threading.Event()
        self._sentry = None  # set only while sentry is running

        # YOLO + InsightFace stay loaded across activations (~20-30s otherwise
        # paid every time). Rebuilt only when sentry_config.yaml changes.
        self._cached = None
        self._cached_mtime = None

        logger.info("SentryController initialized")

    @property
    def is_active(self) -> bool:
        """True from the moment arming starts, including while models load."""
        return self._active

    def _get_sentry(self):
        """The cached VehicleSentry, rebuilt when sentry_config.yaml changes."""
        try:
            mtime = os.path.getmtime(self.sentry_config_path)
        except OSError:
            mtime = None
        if self._cached is not None and mtime == self._cached_mtime:
            self._cached.reset_for_run()
            logger.info("Reusing cached sentry (models already loaded)")
            return self._cached

        # Imported here to avoid loading heavy ML libs at VIVIAN startup
        from SentryMk3 import SentryConfig, VehicleSentry

        cfg = SentryConfig.from_yaml(self.sentry_config_path)
        cfg.known_person_stops = True  # recognizing the owner disarms
        for name in ('face_database_path', 'snapshot_dir', 'log_dir', 'yolo_model', 'recording_dir'):
            path = Path(getattr(cfg, name))
            if not path.is_absolute():
                setattr(cfg, name, str(self.sentry_config_path.parent / path))

        logger.info("Building sentry (loading detection models)...")
        voice = _SentryVoice(self, self.tts, self.tts_output, self.config.timezone,
                             cfg.face_database_path)
        self._cached = VehicleSentry(cfg, self.outbox, voice)
        self._cached_mtime = mtime
        return self._cached

    # ------------------------------------------------------------------
    # Surviving a restart
    # ------------------------------------------------------------------

    def _read_armed(self):
        try:
            with open(ARMED_PATH) as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {'rearms': 0}  # half-written at power loss, but it was armed

    def _write_armed(self, rearms: int):
        try:
            tmp = ARMED_PATH.with_suffix('.tmp')
            with open(tmp, 'w') as f:
                json.dump({'rearms': rearms}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, ARMED_PATH)
        except OSError as e:
            logger.error(f"Could not save armed state: {e}")

    def should_rearm(self) -> bool:
        """Call once at startup: was the car being guarded when we went down?"""
        armed = self._read_armed()
        if armed is None:
            return False
        if armed.get('rearms', 0) >= MAX_REARMS:
            logger.error("Sentry keeps going down while armed, not arming again")
            ARMED_PATH.unlink(missing_ok=True)
            self.outbox.send("Sentry is OFF", f"It restarted {MAX_REARMS} times in a row while armed, "
                                              "so it has stopped trying. The car is not being watched.", 10)
            return False
        return True

    # ------------------------------------------------------------------
    # Arming
    # ------------------------------------------------------------------

    def activate(self) -> dict:
        """Run sentry mode (blocking).

        Returns:
            dict with keys:
                'reason': 'known_person' | 'manual_stop' | 'camera_failed' | 'camera_lost' | 'error'
                'known_names': list of recognized names (empty if none)
        """
        self._stop_requested.clear()
        self._active = True
        result = {'reason': 'error', 'known_names': []}

        previous = self._read_armed()
        self._rearms = previous.get('rearms', 0) + 1 if previous is not None else 0
        self._write_armed(self._rearms)
        # The CRT shows "STARTING" until camera frames flow
        self._write_sentry_flag(True)

        try:
            sentry = self._get_sentry()
            self._sentry = sentry
            # Checked after publishing _sentry, so a stop can't fall in between
            if not self._stop_requested.is_set():
                sentry.run()
            reason = 'manual_stop' if self._stop_requested.is_set() else sentry.end_reason
            result['reason'] = {'known': 'known_person', 'stopped': 'manual_stop',
                                'crashed': 'error'}.get(reason, reason)
            result['known_names'] = list(sentry.detected_known)
        except KeyboardInterrupt:
            # VIVIAN is being shut down, not disarmed: leave the marker in
            # place so the car is guarded again when she comes back.
            self._clean_up()
            raise
        except Exception as e:
            logger.error(f"Sentry activation error: {e}", exc_info=True)

        ARMED_PATH.unlink(missing_ok=True)
        self._clean_up()
        if result['reason'] == 'known_person':
            title, text = "Sentry off", f"Recognized {', '.join(result['known_names'])}."
        else:
            title, text = END_MESSAGES[result['reason']]
        watched = result['reason'] in ('known_person', 'manual_stop')
        self.outbox.send(title, text, None if watched else 10,
                         only='discord' if watched and 'discord' in self.outbox.channels else None)
        return result

    def _clean_up(self):
        self._sentry = None
        self._active = False
        self._write_sentry_flag(False)
        for path in (SENTRY_STATUS_PATH, SENTRY_FRAME_PATH):
            try:
                os.remove(path)
            except OSError:
                pass

    def armed(self, run: threading.Event):
        """The camera is confirmed working: announce it and share frames."""
        if self._rearms:
            title, text = "Sentry is back on", "VIVIAN restarted while armed. Watching again."
        else:
            title, text = "Sentry on", f"Watching the {VEHICLE}."
        self.outbox.send(title, text, only='discord' if 'discord' in self.outbox.channels else None)
        threading.Thread(target=self._share_frames, args=(self._sentry, run), daemon=True).start()

        def settle():
            if not run.wait(STABLE_AFTER_S):
                self._write_armed(0)
        threading.Thread(target=settle, daemon=True).start()

    @staticmethod
    def _share_frames(sentry, run: threading.Event):
        """Write the latest camera frame to disk for the CRT and dashboard."""
        import cv2
        last_id = -1
        tmp_path = SENTRY_FRAME_PATH.replace(".jpg", "_tmp.jpg")
        while not run.wait(0.08):
            frame, frame_id = sentry.latest_frame()
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id
            try:
                small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                if sentry.config.rotate_180:
                    small = cv2.rotate(small, cv2.ROTATE_180)
                if cv2.imwrite(tmp_path, small, [cv2.IMWRITE_JPEG_QUALITY, 60]) and not run.is_set():
                    os.replace(tmp_path, SENTRY_FRAME_PATH)
            except Exception as e:
                logger.debug(f"Sentry frame share failed: {e}")

    def deactivate(self) -> bool:
        """Stop sentry mode externally, at any point after arming began.

        Returns False if sentry isn't active (lets callers detect a stale
        flag file).
        """
        if not self._active:
            return False
        self._stop_requested.set()
        sentry = self._sentry
        if sentry is not None:
            sentry.stop()
        return True

    def _write_sentry_flag(self, enabled: bool):
        """Write or remove the OLED sentry flag file."""
        try:
            if enabled:
                with open(SENTRY_FLAG_PATH, 'w') as f:
                    f.write('on\n')
                logger.info("OLED sentry flag written")
            else:
                if os.path.exists(SENTRY_FLAG_PATH):
                    os.remove(SENTRY_FLAG_PATH)
                    logger.info("OLED sentry flag removed")
        except Exception as e:
            logger.error(f"Sentry flag file error: {e}")


class _SentryVoice:
    """The sentry's hooks: speech, displays and arming notices.

    Uses file-based TTS (synthesize to WAV → play with aplay) instead of
    VIVIAN's chunked-pipeline speak(), so each step completes fully even
    while the camera and YOLO are consuming CPU/USB bandwidth.
    """

    # Sentry speaks in the GLaDOS voice profile (the assistant uses "default").
    TTS_PROFILE = "sentry"

    def __init__(self, controller, tts_engine, tts_device, timezone, face_db):
        self._controller = controller
        self._tts_engine = tts_engine
        self._tts_device = tts_device
        self._face_db = face_db
        # Display timezone for CRT/dashboard timestamps (config, not the Pi's
        # system clock — which may be set to a different region).
        self._tz = pytz.timezone(timezone)
        self._tts_lock = threading.Lock()

        # Background: generate any missing welcome WAVs for known persons
        threading.Thread(target=self._ensure_welcome_wavs, daemon=True).start()

    def armed(self):
        self._controller.armed(self._controller._sentry._stop)

    def say(self, key: str, text: str):
        self._speak_or_play_async(text, key)

    def welcome(self, names):
        text = f"Identity confirmed. Welcome back, {', '.join(names)}."
        if len(names) == 1:
            self._speak_or_play_blocking(text, f"welcome_back_{names[0].lower()}")
        else:
            self._speak_blocking(text)

    def deterrent(self, threat):
        """Speak the AI-written warning, or a recorded one if there isn't one."""
        if not threat.error and threat.deterrent_message:
            self._speak_async(threat.deterrent_message)
            return
        level = 5 if threat.error else threat.threat_level
        key = "low" if level <= 3 else "medium" if level <= 6 else "high"
        self._speak_or_play_async(
            "You are being recorded. Leave this vehicle now.", f"deterrent_{key}")

    def status(self, event: str, threat=None) -> None:
        """Write the latest sentry event/threat to a shared file for the CRT,
        dashboard, and Glass to display."""
        import json
        from datetime import datetime
        now = datetime.now(self._tz)
        data = {"event": event, "timestamp": time.time(),
                "time_str": now.strftime("%I:%M %p").lstrip("0")}
        if threat is not None:
            data["level"] = getattr(threat, "threat_level", None)
            data["description"] = getattr(threat, "description", "")
        try:
            tmp = SENTRY_STATUS_PATH + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, SENTRY_STATUS_PATH)
        except Exception as e:
            logger.debug(f"Sentry status write failed: {e}")

    def _file_speak(self, text):
        """File-based TTS: synthesize locally to a WAV file → aplay.

        More reliable than the chunked speak() pipeline under heavy CPU/USB
        load from YOLO + camera. Each step completes fully before the next.
        """
        wav_path = None
        try:
            logger.info(f"Sentry TTS: {text}")

            wav_fd, wav_path = tempfile.mkstemp(suffix='.wav')
            os.close(wav_fd)

            if not self._tts_engine.synthesize_to_wav(
                text, wav_path, profile=self.TTS_PROFILE
            ):
                logger.error("Sentry TTS synthesis failed")
                return

            subprocess.run(
                ["aplay", "-D", self._tts_device, wav_path],
                timeout=30,
                stderr=subprocess.PIPE
            )

            logger.info("Sentry TTS playback complete")

        except Exception as e:
            logger.error(f"Sentry TTS error: {e}")
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass

    def _speak_async(self, text):
        """Non-blocking TTS in a background thread."""
        def _speak():
            with self._tts_lock:
                self._file_speak(text)
        t = threading.Thread(target=_speak, daemon=True)
        t.start()

    def _speak_blocking(self, text):
        """Blocking TTS - waits for speech to finish."""
        with self._tts_lock:
            self._file_speak(text)

    # ------------------------------------------------------------------
    # Pre-cached WAV playback helpers
    # ------------------------------------------------------------------

    def _play_wav_blocking(self, wav_path: Path) -> None:
        """Block until a pre-cached WAV file finishes playing."""
        try:
            subprocess.run(
                ["aplay", "-D", self._tts_device, str(wav_path)],
                timeout=30,
                stderr=subprocess.PIPE
            )
        except Exception as e:
            logger.error(f"WAV playback error ({wav_path.name}): {e}")

    def _play_wav_async(self, wav_path: Path) -> None:
        """Play a pre-cached WAV in a background thread (serialised via lock)."""
        def _play():
            with self._tts_lock:
                self._play_wav_blocking(wav_path)
        threading.Thread(target=_play, daemon=True).start()

    def _speak_or_play_async(self, text: str, wav_key: str) -> None:
        """Use pre-cached WAV if available, otherwise fall back to live TTS (async)."""
        wav_path = AUDIO_DIR / f"{wav_key}.wav"
        if wav_path.exists():
            self._play_wav_async(wav_path)
        else:
            self._speak_async(text)

    def _speak_or_play_blocking(self, text: str, wav_key: str) -> None:
        """Use pre-cached WAV if available, otherwise fall back to live TTS (blocking)."""
        wav_path = AUDIO_DIR / f"{wav_key}.wav"
        if wav_path.exists():
            with self._tts_lock:
                self._play_wav_blocking(wav_path)
        else:
            self._speak_blocking(text)

    # ------------------------------------------------------------------
    # Auto-generate welcome WAVs for new/unknown faces
    # ------------------------------------------------------------------

    def _generate_wav_file(self, text: str, out_path: Path) -> bool:
        """Synthesize TTS audio locally and save as WAV. Returns True on success."""
        return self._tts_engine.synthesize_to_wav(
            text, out_path, profile=self.TTS_PROFILE
        )

    def _ensure_welcome_wavs(self) -> None:
        """Scan face_database/ and generate any missing 'Welcome back' WAVs.

        Runs in a background daemon thread at sentry startup so it never
        blocks detection. If a WAV already exists it is skipped.
        Supports both database layouts: face_database/PersonName/*.jpg
        (subfolders) and face_database/PersonName.jpg (flat files).
        """
        face_db = Path(self._face_db)
        if not face_db.exists():
            return

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)

        names = set()
        for entry in sorted(face_db.iterdir()):
            if entry.name.startswith('.'):
                continue
            if entry.is_dir():
                names.add(entry.name)
            elif entry.is_file() and entry.suffix.lower() in FACE_IMAGE_EXTS:
                names.add(entry.stem)

        for name in sorted(names):
            wav_path = AUDIO_DIR / f"welcome_back_{name.lower()}.wav"
            if wav_path.exists():
                logger.info(f"Welcome WAV already exists for {name}")
                continue
            logger.info(f"Generating welcome WAV for new person: {name}")
            text = f"Identity confirmed. Welcome back, {name}."
            if self._generate_wav_file(text, wav_path):
                logger.info(f"Welcome WAV saved: {wav_path.name}")
            else:
                logger.warning(f"Failed to generate welcome WAV for {name} — will use live TTS")
