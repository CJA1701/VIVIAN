#!/usr/bin/env python3
"""
Vehicle Sentry System Mk3 - Enhanced Person Detection, Facial Recognition & AI Threat Analysis
For Raspberry Pi 5 (8GB) with IMX179 UVC Camera
Python 3.11

Features:
- YOLOv8s person detection with motion pre-filter
- ByteTrack object tracking with persistent IDs
- InsightFace recognition with quality scoring
- Multi-frame confirmation (tolerates 1-2 frame gaps)
- Per-track voting buffers for multi-person support
- AI-powered threat classification using Claude vision
- Known person cooldown (pause, not stop)
- Auto-recovery and graceful degradation
- Log rotation and snapshot management
- Signal handling for clean shutdown
"""

import cv2
import numpy as np
import yaml
import sys
import subprocess
import traceback
import math
from datetime import datetime, timedelta
import time
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from collections import defaultdict, deque
import threading
import queue
import base64
import json

from alert_outbox import VEHICLE, AlertOutbox, severity

# The spoken deterrent waits for this, so keep it short. Watching, recording and
# the first alert don't wait: analysis runs on its own thread.
THREAT_ANALYSIS_TIMEOUT_S = 20.0

# Third-party imports with graceful fallback
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: ultralytics not installed. Install with: pip install ultralytics")

try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("Warning: insightface not installed. Install with: pip install insightface onnxruntime")

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic not installed. Install with: pip install anthropic")


# ============================================================================
# Configuration
# ============================================================================

CONFIG_FILE = Path(__file__).parent / 'sentry_config.yaml'


@dataclass
class SentryConfig:
    """All configurable parameters for the sentry system"""

    # Camera settings
    camera_index: int = 0
    resolution: Tuple[int, int] = (1920, 1080)
    fps: int = 30
    rotate_180: bool = True
    brightness_mode: str = 'adaptive'
    manual_brightness: float = 1.0

    # Motion detection
    motion_enabled: bool = True
    motion_threshold: int = 25
    motion_min_area: int = 5000
    motion_blur_kernel: int = 21

    # Person detection (YOLO)
    yolo_model: str = 'yolov8n.pt'
    yolo_confidence: float = 0.5
    yolo_iou_threshold: float = 0.45
    yolo_imgsz: int = 640          # inference size; interior subjects are large, 480 is plenty
    person_class_id: int = 0

    # Interior-only filtering
    # Persons inside the cabin appear large; persons outside the windows are
    # small. 0.0 disables the height filter.
    min_person_height_ratio: float = 0.0
    # Fraction of a person bbox that must overlap a deadzone to be discarded
    # (replaces the old center-point-in-zone test, which let through anyone
    # whose bbox center fell outside the zone).
    deadzone_overlap_ratio: float = 0.5

    # Multi-frame confirmation
    confirmation_frames: int = 5
    confirmation_min_hits: int = 4  # Allow 1 gap in 5 frames

    # Object tracking
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    track_buffer: int = 30

    # Face recognition
    face_database_path: str = 'face_database'
    face_similarity_threshold: float = 0.4
    face_voting_frames: int = 7
    face_voting_majority: int = 4
    face_voting_timeout_frames: int = 21  # Give up after this many frames

    # Face quality thresholds
    min_blur_score: float = 100.0
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    min_face_size: int = 80

    # Known person behavior
    known_person_cooldown: float = 300.0  # 5 min pause after owner recognized
    known_person_stops: bool = False

    # Motion warmup - bypass motion detection for first N seconds
    motion_warmup_seconds: float = 10.0

    # Snapshot management
    snapshot_dir: str = 'snapshots'
    snapshot_known_retention_days: int = 30
    snapshot_unknown_retention_days: int = 30
    # Hard ceiling per snapshot dir, oldest deleted first. Age-based retention
    # cannot bound a busy night, and a full SD card breaks the sentry silently.
    snapshot_max_files: int = 400

    # Logging
    log_dir: str = 'logs'
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 5
    detection_log_max_bytes: int = 5 * 1024 * 1024
    detection_log_backup_count: int = 3

    # Camera watchdog
    watchdog_timeout: float = 5.0
    watchdog_max_retries: int = 3
    watchdog_retry_delay: float = 2.0
    watchdog_backoff_multiplier: float = 2.0

    # Intruder incidents: one full alert per incident, then follow-ups only if
    # it gets worse. Watching, recording and owner recognition never pause.
    unknown_cooldown_seconds: float = 45.0
    recheck_seconds: float = 45.0  # how often to re-assess someone still inside

    # Processing
    process_every_n_frames: int = 2

    # Tamper detection
    tamper_cooldown_seconds: float = 300.0  # 5 min between tamper alerts
    tamper_obstruction_variance_threshold: float = 5.0  # Pixel variance below this = suspicious
    tamper_obstruction_consecutive_seconds: float = 5.0  # Sustained low variance before alert
    tamper_obstruction_check_interval: int = 15  # Check every N frames to save CPU
    # A USB glitch recovers within this; only a longer outage is worth an alarm
    camera_lost_alert_seconds: float = 15.0

    # Movement while armed (theft or towing), from the GPS
    movement_enabled: bool = True
    movement_speed_mph: float = 8.0
    movement_distance_m: float = 150.0
    movement_update_seconds: float = 60.0

    # Detection deadzones — list of (x_min, y_min, x_max, y_max) regions to ignore
    deadzones: List[Tuple[int, int, int, int]] = field(default_factory=list)

    # Video recording
    recording_dir: str = 'recordings'
    recording_duration_seconds: float = 30.0
    recording_fps: float = 6.0
    recording_codec: str = 'MJPG'
    recording_max_files: int = 35
    recording_enabled: bool = True
    # Clips sent to Discord per incident (~2-5MB each over cellular); 0 = none
    recording_upload_clips: int = 4

    # AI Threat Analysis
    anthropic_api_key: str = ''
    threat_analysis_model: str = 'claude-sonnet-5-6'
    threat_analysis_effort: str = ''  # low|medium|high; empty = the model's default
    threat_analysis_enabled: bool = True
    threat_analysis_diagnostic_mode: bool = False
    # Free-text description of the camera's vantage point, injected into the
    # threat prompt so the model places occupants correctly (front/rear,
    # driver/passenger). Empty = no hint.
    threat_analysis_camera_perspective: str = ''

    @classmethod
    def from_yaml(cls, path: Path) -> 'SentryConfig':
        """Load config from YAML file, falling back to defaults for missing keys"""
        if not path.exists():
            print(f"Config file not found: {path} - using defaults")
            return cls()

        with open(path, 'r') as f:
            cfg = yaml.safe_load(f) or {}

        cam = cfg.get('camera', {})
        mot = cfg.get('motion', {})
        det = cfg.get('detection', {})
        trk = cfg.get('tracking', {})
        fr = cfg.get('face_recognition', {})
        fq = cfg.get('face_quality', {})
        kp = cfg.get('known_person', {})
        snap = cfg.get('snapshots', {})
        log = cfg.get('logging', {})
        wd = cfg.get('watchdog', {})
        tamper = cfg.get('tamper_detection', {})
        rec = cfg.get('recording', {})
        mov = cfg.get('movement', {})
        ta = cfg.get('threat_analysis', {})

        return cls(
            camera_index=cam.get('index', 0),
            resolution=(cam.get('width', 1920), cam.get('height', 1080)),
            fps=cam.get('fps', 30),
            rotate_180=cam.get('rotate_180', True),
            brightness_mode=cam.get('brightness_mode', 'adaptive'),
            manual_brightness=cam.get('manual_brightness', 1.0),

            motion_enabled=mot.get('enabled', True),
            motion_threshold=mot.get('threshold', 25),
            motion_min_area=mot.get('min_area', 5000),
            motion_blur_kernel=mot.get('blur_kernel', 21),

            yolo_model=det.get('model', 'yolov8n.pt'),
            yolo_confidence=det.get('confidence', 0.5),
            yolo_iou_threshold=det.get('iou_threshold', 0.45),
            yolo_imgsz=det.get('imgsz', 640),
            min_person_height_ratio=det.get('min_person_height_ratio', 0.0),
            deadzone_overlap_ratio=det.get('deadzone_overlap_ratio', 0.5),
            confirmation_frames=det.get('confirmation_frames', 5),
            confirmation_min_hits=det.get('confirmation_min_hits', 4),
            process_every_n_frames=det.get('process_every_n_frames', 2),

            track_high_thresh=trk.get('high_thresh', 0.5),
            track_low_thresh=trk.get('low_thresh', 0.1),
            track_buffer=trk.get('buffer', 30),
            recheck_seconds=trk.get('recheck_seconds', 45.0),
            unknown_cooldown_seconds=trk.get('unknown_cooldown', 45.0),

            face_database_path=fr.get('database_path', 'face_database'),
            face_similarity_threshold=fr.get('similarity_threshold', 0.4),
            face_voting_frames=fr.get('voting_frames', 7),
            face_voting_majority=fr.get('voting_majority', 4),
            face_voting_timeout_frames=fr.get('voting_timeout_frames', 21),

            min_blur_score=fq.get('min_blur_score', 100.0),
            min_brightness=fq.get('min_brightness', 40.0),
            max_brightness=fq.get('max_brightness', 220.0),
            min_face_size=fq.get('min_face_size', 80),

            known_person_cooldown=kp.get('cooldown_seconds', 300.0),
            known_person_stops=kp.get('stop_system', False),
            motion_warmup_seconds=mot.get('warmup_seconds', 10.0),

            snapshot_dir=snap.get('directory', 'snapshots'),
            snapshot_known_retention_days=snap.get('known_retention_days', 30),
            snapshot_unknown_retention_days=snap.get('unknown_retention_days', 30),
            snapshot_max_files=snap.get('max_files', 400),

            log_dir=log.get('directory', 'logs'),
            log_max_bytes=log.get('max_bytes', 10 * 1024 * 1024),
            log_backup_count=log.get('backup_count', 5),
            detection_log_max_bytes=log.get('detection_log_max_bytes', 5 * 1024 * 1024),
            detection_log_backup_count=log.get('detection_log_backup_count', 3),

            watchdog_timeout=wd.get('timeout', 5.0),
            watchdog_max_retries=wd.get('max_retries', 3),
            watchdog_retry_delay=wd.get('retry_delay', 2.0),
            watchdog_backoff_multiplier=wd.get('backoff_multiplier', 2.0),

            tamper_cooldown_seconds=tamper.get('cooldown_seconds', 300.0),
            tamper_obstruction_variance_threshold=tamper.get('obstruction_variance_threshold', 5.0),
            tamper_obstruction_consecutive_seconds=tamper.get('obstruction_consecutive_seconds', 5.0),
            tamper_obstruction_check_interval=tamper.get('obstruction_check_interval', 15),

            camera_lost_alert_seconds=tamper.get('camera_lost_seconds', 15.0),

            movement_enabled=mov.get('enabled', True),
            movement_speed_mph=mov.get('speed_mph', 8.0),
            movement_distance_m=mov.get('distance_m', 150.0),
            movement_update_seconds=mov.get('update_seconds', 60.0),

            recording_dir=rec.get('directory', 'recordings'),
            recording_duration_seconds=rec.get('duration_seconds', 30.0),
            recording_fps=rec.get('fps', 6.0),
            recording_codec=rec.get('codec', 'MJPG'),
            recording_max_files=rec.get('max_files', 35),
            recording_enabled=rec.get('enabled', True),
            recording_upload_clips=rec.get('upload_clips', 4),

            anthropic_api_key=ta.get('anthropic_api_key', ''),
            threat_analysis_model=ta.get('model', 'claude-sonnet-5-6'),
            threat_analysis_effort=ta.get('effort', ''),
            threat_analysis_enabled=ta.get('enabled', True),
            threat_analysis_diagnostic_mode=ta.get('diagnostic_mode', False),
            threat_analysis_camera_perspective=ta.get('camera_perspective', ''),

            deadzones=[
                tuple(dz['region']) for dz in det.get('deadzones', [])
                if 'region' in dz and len(dz['region']) == 4
            ],
        )


# ============================================================================
# Logging Setup
# ============================================================================

class LogManager:
    """Manages logging with rotation for all log files"""

    def __init__(self, config: SentryConfig):
        self.config = config
        self.log_dir = Path(config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Main system logger
        self.logger = logging.getLogger('SentryMk3')
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()

        # Rotating file handler
        file_handler = RotatingFileHandler(
            self.log_dir / 'sentry_system.log',
            maxBytes=config.log_max_bytes,
            backupCount=config.log_backup_count
        )
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(file_handler)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        ))
        self.logger.addHandler(console_handler)

        # Detection log with rotation
        self._detection_logger = logging.getLogger('SentryMk3.detections')
        self._detection_logger.setLevel(logging.INFO)
        self._detection_logger.handlers.clear()
        self._detection_logger.propagate = False

        det_handler = RotatingFileHandler(
            self.log_dir / 'detections.log',
            maxBytes=config.detection_log_max_bytes,
            backupCount=config.detection_log_backup_count
        )
        det_handler.setFormatter(logging.Formatter('%(message)s'))
        self._detection_logger.addHandler(det_handler)

    def log_detection(self, person_count: int, confidence: float,
                      identity: str, face_confidence: float, track_ids: List[int]):
        """Log a structured detection event"""
        timestamp = datetime.now().isoformat()
        track_str = ','.join(map(str, track_ids))
        self._detection_logger.info(
            f"{timestamp}|{person_count}|{confidence:.3f}|{identity}|{face_confidence:.3f}|{track_str}"
        )

    def info(self, msg: str):
        self.logger.info(msg)

    def warning(self, msg: str):
        self.logger.warning(msg)

    def error(self, msg: str):
        self.logger.error(msg)

    def debug(self, msg: str):
        self.logger.debug(msg)


# ============================================================================
# Motion Detection
# ============================================================================

class MotionDetector:
    """Frame differencing for motion detection pre-filter"""

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self.previous_frame: Optional[np.ndarray] = None
        self.motion_detected = False
        self.start_time: Optional[float] = None  # Set when sentry starts
        self._deadzone_mask: Optional[np.ndarray] = None

    def _get_deadzone_mask(self, shape) -> Optional[np.ndarray]:
        """0/1 mask that zeroes the window deadzones, so movement seen
        through the glass (cars, pedestrians) can't wake the YOLO pipeline."""
        if not self.config.deadzones:
            return None
        if self._deadzone_mask is None or self._deadzone_mask.shape != shape[:2]:
            h, w = shape[:2]
            mask = np.ones((h, w), dtype=np.uint8)
            for x1, y1, x2, y2 in self.config.deadzones:
                mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 0
            self._deadzone_mask = mask
        return self._deadzone_mask

    def detect(self, frame: np.ndarray) -> bool:
        if not self.config.motion_enabled:
            return True

        # Grace period: bypass motion detection for first N seconds
        if self.start_time is not None:
            elapsed = time.monotonic() - self.start_time
            if elapsed < self.config.motion_warmup_seconds:
                return True

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.config.motion_blur_kernel,) * 2, 0)

        mask = self._get_deadzone_mask(gray.shape)
        if mask is not None:
            gray = gray * mask

        if self.previous_frame is None:
            self.previous_frame = gray
            return False

        frame_delta = cv2.absdiff(self.previous_frame, gray)
        self.previous_frame = gray

        thresh = cv2.threshold(frame_delta, self.config.motion_threshold, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        max_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            max_area = max(max_area, area)
            if area >= self.config.motion_min_area:
                self.motion_detected = True
                return True

        self.motion_detected = False
        return False

    def reset(self):
        self.previous_frame = None
        self.motion_detected = False


# ============================================================================
# Person Detection with YOLOv8
# ============================================================================

class PersonDetector:
    """YOLOv8 person detection with ByteTrack tracking"""

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self.model: Optional[YOLO] = None
        self.confirmation_buffer: deque = deque(maxlen=config.confirmation_frames)
        self.tracked_persons: Dict[int, Dict] = {}

        self._load_model()

    def _load_model(self):
        if not YOLO_AVAILABLE:
            self.logger.error("YOLO not available - person detection disabled")
            return
        try:
            self.model = YOLO(self.config.yolo_model)
            self.logger.info(f"Loaded YOLO model: {self.config.yolo_model}")
        except Exception as e:
            self.logger.error(f"Failed to load YOLO model: {e}")
            self.model = None

    def detect(self, frame: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
        if self.model is None:
            return [], frame

        results = self.model.track(
            frame,
            persist=True,
            conf=self.config.yolo_confidence,
            iou=self.config.yolo_iou_threshold,
            imgsz=self.config.yolo_imgsz,
            classes=[self.config.person_class_id],
            tracker="bytetrack.yaml",
            verbose=False
        )

        detections = []
        annotated_frame = frame.copy()

        if results and len(results) > 0:
            result = results[0]

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()

                track_ids = None
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.cpu().numpy().astype(int)

                for i, (box, conf) in enumerate(zip(boxes, confidences)):
                    x1, y1, x2, y2 = map(int, box)
                    track_id = int(track_ids[i]) if track_ids is not None else None

                    # Interior-only filters (size + deadzone overlap)
                    if not self._passes_interior_filters((x1, y1, x2, y2), frame.shape):
                        continue

                    detection = {
                        'bbox': (x1, y1, x2, y2),
                        'confidence': float(conf),
                        'track_id': track_id
                    }
                    detections.append(detection)

                    if track_id is not None:
                        self.tracked_persons[track_id] = {
                            'last_seen': datetime.now(),
                            'bbox': (x1, y1, x2, y2),
                            'confidence': float(conf)
                        }

                    color = (0, 255, 0)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    label = f"Person {track_id or '?'}: {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return detections, annotated_frame

    def _passes_interior_filters(self, bbox: Tuple[int, int, int, int],
                                 frame_shape) -> bool:
        """Return True if a person bbox looks like it's INSIDE the cabin.

        1. Size filter: interior persons are close to the camera and appear
           large; persons outside the windows are small.
        2. Deadzone overlap: discard when >= deadzone_overlap_ratio of the
           bbox area falls inside any window deadzone. (A center-point test
           let through anyone whose bbox center fell outside the zone.)
        """
        x1, y1, x2, y2 = bbox
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)

        min_ratio = self.config.min_person_height_ratio
        if min_ratio > 0 and height < min_ratio * frame_shape[0]:
            return False

        bbox_area = width * height
        for dx1, dy1, dx2, dy2 in self.config.deadzones:
            ix = max(0, min(x2, dx2) - max(x1, dx1))
            iy = max(0, min(y2, dy2) - max(y1, dy1))
            if (ix * iy) / bbox_area >= self.config.deadzone_overlap_ratio:
                return False

        return True

    def confirm_detection(self, detections: List[Dict]) -> bool:
        """
        Multi-frame confirmation that tolerates brief gaps.
        Requires confirmation_min_hits out of confirmation_frames.
        """
        has_person = len(detections) > 0
        self.confirmation_buffer.append(has_person)

        if len(self.confirmation_buffer) < self.config.confirmation_frames:
            return False

        hit_count = sum(self.confirmation_buffer)
        return hit_count >= self.config.confirmation_min_hits

    def cleanup_old_tracks(self, max_age_seconds: float = 60.0):
        now = datetime.now()
        cutoff = timedelta(seconds=max_age_seconds)
        old_tracks = [
            tid for tid, info in self.tracked_persons.items()
            if now - info['last_seen'] > cutoff
        ]
        for tid in old_tracks:
            del self.tracked_persons[tid]

    def reset_confirmation(self):
        self.confirmation_buffer.clear()


# ============================================================================
# Face Quality Scoring
# ============================================================================

class FaceQualityScorer:
    """Assess face quality before recognition"""

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger

    def compute_blur_score(self, face_img: np.ndarray) -> float:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def compute_brightness_score(self, face_img: np.ndarray) -> Tuple[float, float]:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray)), float(np.std(gray))

    def score_face(self, face_img: np.ndarray,
                   face_bbox: Tuple[int, int, int, int]) -> Dict:
        x1, y1, x2, y2 = face_bbox
        width = x2 - x1
        height = y2 - y1

        size_ok = width >= self.config.min_face_size and height >= self.config.min_face_size

        blur_score = self.compute_blur_score(face_img)
        blur_ok = blur_score >= self.config.min_blur_score

        brightness, contrast = self.compute_brightness_score(face_img)
        brightness_ok = self.config.min_brightness <= brightness <= self.config.max_brightness

        quality_ok = size_ok and blur_ok and brightness_ok

        return {
            'quality_ok': quality_ok,
            'size': (width, height),
            'size_ok': size_ok,
            'blur_score': blur_score,
            'blur_ok': blur_ok,
            'brightness': brightness,
            'contrast': contrast,
            'brightness_ok': brightness_ok
        }


# ============================================================================
# Face Recognition with InsightFace (multi-person, per-track voting)
# ============================================================================

class FaceRecognizer:
    """InsightFace-based face recognition with per-track voting"""

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self.app: Optional[FaceAnalysis] = None
        self.known_faces: Dict[str, List[np.ndarray]] = {}
        self.quality_scorer = FaceQualityScorer(config, logger)

        # Per-track voting: track_id -> deque of vote dicts
        self.track_voting: Dict[int, deque] = {}
        # Per-track frame counters for timeout
        self.track_vote_frames: Dict[int, int] = {}
        # Consecutive frames a voting track has been absent from detections,
        # used to evict buffers for tracks ByteTrack has re-IDed away.
        self.track_missing_frames: Dict[int, int] = {}

        self._initialize()

    def _initialize(self):
        if not INSIGHTFACE_AVAILABLE:
            self.logger.error("InsightFace not available - face recognition disabled")
            return
        try:
            self.app = FaceAnalysis(
                name='buffalo_l',
                # The other three models (age, landmarks) aren't used here and
                # take two thirds of the time
                allowed_modules=['detection', 'recognition'],
                providers=['CPUExecutionProvider']
            )
            # Faces are detected inside person-bbox crops (close-range,
            # large faces), so a small det_size is sufficient and ~4x
            # cheaper than the old full-frame 640x640 pass.
            self.app.prepare(ctx_id=-1, det_size=(320, 320))
            self.logger.info("InsightFace initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize InsightFace: {e}")
            self.app = None
            return
        self._load_known_faces()

    def _load_known_faces(self):
        db_path = Path(self.config.face_database_path)
        db_path.mkdir(parents=True, exist_ok=True)

        if self.app is None:
            return

        image_extensions = ['*.jpg', '*.jpeg', '*.png']

        # Subfolder structure: face_database/PersonName/*.jpg
        for person_dir in db_path.iterdir():
            if person_dir.is_dir() and not person_dir.name.startswith('.'):
                person_name = person_dir.name
                self.known_faces[person_name] = []
                for ext in image_extensions:
                    for img_path in person_dir.glob(ext):
                        self._load_face_image(img_path, person_name)

        # Flat structure: face_database/PersonName.jpg
        for ext in image_extensions:
            for img_path in db_path.glob(ext):
                if img_path.is_file():
                    person_name = img_path.stem
                    if person_name not in self.known_faces:
                        self.known_faces[person_name] = []
                    self._load_face_image(img_path, person_name)

        total_faces = sum(len(embs) for embs in self.known_faces.values())
        self.logger.info(f"Loaded {total_faces} face encodings for {len(self.known_faces)} persons")

    def _load_face_image(self, img_path: Path, person_name: str):
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                self.logger.warning(f"Could not read image: {img_path}")
                return
            faces = self.app.get(img)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                self.known_faces[person_name].append(face.embedding)
                self.logger.info(f"Loaded face: {person_name} from {img_path.name}")
            else:
                self.logger.warning(f"No face found in {img_path}")
        except Exception as e:
            self.logger.error(f"Error loading {img_path}: {e}")

    def identify_face(self, embedding: np.ndarray) -> Tuple[str, float]:
        if not self.known_faces:
            return 'Unknown', 0.0

        best_match = 'Unknown'
        best_similarity = 0.0

        for name, embeddings in self.known_faces.items():
            for known_emb in embeddings:
                similarity = np.dot(embedding, known_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(known_emb)
                )
                if similarity > best_similarity:
                    best_similarity = similarity
                    if similarity >= self.config.face_similarity_threshold:
                        best_match = name

        return best_match, float(best_similarity)

    def _detect_face_in_crop(self, frame: np.ndarray,
                             person_bbox: Tuple[int, int, int, int]) -> Optional[Dict]:
        """Run face detection on a person-bbox crop (much cheaper than the
        full frame) and return the largest face, or None."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = person_bbox
        # Margin so faces at the bbox edge aren't clipped
        mx = int((x2 - x1) * 0.15)
        my = int((y2 - y1) * 0.10)
        cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
        cx2, cy2 = min(w, x2 + mx), min(h, y2 + my)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.shape[0] < 40 or crop.shape[1] < 40:
            return None

        try:
            faces = self.app.get(crop)
        except Exception as e:
            self.logger.error(f"Face detection error: {e}")
            return None
        if not faces:
            return None

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        fx1, fy1, fx2, fy2 = map(int, face.bbox)
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2, fy2 = min(crop.shape[1], fx2), min(crop.shape[0], fy2)
        if fx2 <= fx1 or fy2 <= fy1:
            return None

        face_img = crop[fy1:fy2, fx1:fx2]
        quality = self.quality_scorer.score_face(face_img, (fx1, fy1, fx2, fy2))

        return {
            'embedding': face.embedding,
            'quality': quality,
        }

    def identify_all_persons(self, frame: np.ndarray,
                             person_detections: List[Dict]) -> Optional[Dict]:
        """
        Identify faces (per person-bbox crop) using per-track voting buffers.

        Returns:
            Dict with results when ANY track reaches voting majority, or None if still collecting.
            Result keys: known_names, unknown_track_ids, has_known, all_results
        """
        # Track which person tracks have faces this frame
        tracks_with_faces = set()

        for det in person_detections:
            track_id = det.get('track_id')
            if track_id is None:
                continue

            face_info = self._detect_face_in_crop(frame, det['bbox'])
            if face_info is None:
                continue

            tracks_with_faces.add(track_id)

            # Pick quality faces or fall back to best available
            if not face_info['quality']['quality_ok']:
                # Still use it but note low quality
                self.logger.debug(f"Low quality face for track {track_id}")

            name, similarity = self.identify_face(face_info['embedding'])

            # Initialize per-track voting buffer if needed
            if track_id not in self.track_voting:
                self.track_voting[track_id] = deque(maxlen=self.config.face_voting_frames)
                self.track_vote_frames[track_id] = 0

            self.track_voting[track_id].append({
                'name': name,
                'similarity': similarity,
                'quality': face_info['quality']
            })

        # Increment frame counters for all active tracks
        active_track_ids = [d.get('track_id') for d in person_detections if d.get('track_id') is not None]
        for tid in active_track_ids:
            if tid in self.track_vote_frames:
                self.track_vote_frames[tid] += 1

        self.age_votes(active_track_ids)

        # Check if any tracks have reached voting threshold or timed out
        resolved_tracks: Dict[int, Dict] = {}  # track_id -> result
        timed_out_tracks: List[int] = []

        for tid in list(self.track_voting.keys()):
            votes = self.track_voting[tid]
            frames_elapsed = self.track_vote_frames.get(tid, 0)

            # Try to resolve first, so a track that has both a full buffer and
            # a clear majority resolves normally even on its timeout frame.
            if len(votes) >= self.config.face_voting_frames:
                # Tally votes
                vote_counts: Dict[str, int] = defaultdict(int)
                vote_sims: Dict[str, List[float]] = defaultdict(list)
                for vote in votes:
                    vote_counts[vote['name']] += 1
                    vote_sims[vote['name']].append(vote['similarity'])

                winner_name, winner_votes = max(vote_counts.items(), key=lambda x: x[1])

                if winner_votes >= self.config.face_voting_majority:
                    avg_sim = float(np.mean(vote_sims[winner_name]))
                    resolved_tracks[tid] = {
                        'name': winner_name,
                        'identified': winner_name != 'Unknown',
                        'confidence': avg_sim,
                        'votes': winner_votes,
                        'total_frames': self.config.face_voting_frames
                    }
                    continue

            # Couldn't resolve (too few votes, or a full buffer with no
            # majority). Time out once we've waited long enough. The old check
            # also required len(votes) < face_voting_frames, which meant a FULL
            # buffer that never reached a majority could never time out — its
            # entry then lived forever, and because a lingering entry keeps
            # has_any_votes True it permanently disabled the confirmed-no-face
            # alert path for anyone whose face never resolves.
            if frames_elapsed >= self.config.face_voting_timeout_frames:
                timed_out_tracks.append(tid)

        # Clean up timed-out tracks (treat as no-face / unknown)
        for tid in timed_out_tracks:
            resolved_tracks[tid] = {
                'name': 'Unknown',
                'identified': False,
                'confidence': 0.0,
                'votes': 0,
                'total_frames': self.track_vote_frames.get(tid, 0),
                'timed_out': True
            }

        if not resolved_tracks:
            return None

        # Clean up resolved track buffers
        for tid in resolved_tracks:
            self.track_voting.pop(tid, None)
            self.track_vote_frames.pop(tid, None)
            self.track_missing_frames.pop(tid, None)

        # Categorize results
        known_names = []
        unknown_track_ids = []
        for tid, result in resolved_tracks.items():
            if result['identified']:
                known_names.append(result['name'])
            else:
                unknown_track_ids.append(tid)

        return {
            'has_known': len(known_names) > 0,
            'known_names': known_names,
            'unknown_track_ids': unknown_track_ids,
            'all_results': resolved_tracks
        }

    def age_votes(self, active_track_ids):
        """Drop votes for people who have been gone a while, but keep them through
        a missed frame or two, so recognizing the owner doesn't start over."""
        # Evict vote buffers for tracks that are no longer being detected.
        # ByteTrack re-IDs a person after an occlusion (id 5 becomes id 9) and
        # the abandoned id's buffer used to live forever: track_vote_frames only
        # advances for tids present in the current frame, so the abandoned
        # entry's timeout could never fire. A lingering entry keeps
        # has_any_votes True in process_frame, which zeroes the
        # confirmed-no-face counter every frame — permanently disabling the only
        # alert path for an intruder whose face never resolves.
        active_set = set(active_track_ids)
        for tid in list(self.track_voting.keys()):
            if tid in active_set:
                self.track_missing_frames.pop(tid, None)
                continue
            missed = self.track_missing_frames.get(tid, 0) + 1
            self.track_missing_frames[tid] = missed
            if missed >= self.config.face_voting_timeout_frames:
                self.logger.debug(
                    f"Evicting stale vote buffer for track {tid} "
                    f"(absent {missed} frames)"
                )
                self.track_voting.pop(tid, None)
                self.track_vote_frames.pop(tid, None)
                self.track_missing_frames.pop(tid, None)

    def reset_voting(self, track_id: Optional[int] = None):
        """Clear voting buffers. If track_id given, only that track."""
        if track_id is not None:
            self.track_voting.pop(track_id, None)
            self.track_vote_frames.pop(track_id, None)
            self.track_missing_frames.pop(track_id, None)
        else:
            self.track_voting.clear()
            self.track_vote_frames.clear()
            self.track_missing_frames.clear()

    def reload_database(self):
        self.known_faces.clear()
        self._load_known_faces()


# ============================================================================
# Snapshot Management
# ============================================================================

class SnapshotManager:
    """Manages snapshot storage and cleanup"""

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self.snapshot_dir = Path(config.snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.known_dir = self.snapshot_dir / 'known'
        self.unknown_dir = self.snapshot_dir / 'unknown'
        self.known_dir.mkdir(exist_ok=True)
        self.unknown_dir.mkdir(exist_ok=True)

    def save_snapshot(self, frame: np.ndarray, person_count: int,
                      is_known: bool = False, person_name: str = '') -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        if is_known and person_name:
            subdir = self.known_dir / person_name
            subdir.mkdir(exist_ok=True)
            filename = subdir / f"{timestamp}_{person_count}p.jpg"
        else:
            filename = self.unknown_dir / f"detection_{timestamp}_{person_count}p.jpg"

        # Check the return value: on a full SD card imwrite fails silently, and
        # the caller then hands a non-existent path to the threat analyzer, whose
        # encode step raises and is swallowed into a bogus level-5 "analysis
        # unavailable". A loud log here is the difference between "disk is full"
        # and "the AI is broken".
        if not cv2.imwrite(str(filename), frame):
            self.logger.error(
                f"Snapshot write FAILED (disk full or unwritable?): {filename}"
            )
        else:
            self.logger.info(f"Snapshot saved: {filename}")
        return filename

    def cleanup_old_snapshots(self):
        now = datetime.now()

        unknown_cutoff = now - timedelta(days=self.config.snapshot_unknown_retention_days)
        self._cleanup_directory(self.unknown_dir, unknown_cutoff)

        known_cutoff = now - timedelta(days=self.config.snapshot_known_retention_days)
        self._cleanup_directory(self.known_dir, known_cutoff, recursive=True)

        # Legacy flat snapshots
        legacy_cutoff = now - timedelta(days=self.config.snapshot_unknown_retention_days)
        self._cleanup_directory(self.snapshot_dir, legacy_cutoff, recursive=False)

        # Age-based retention alone cannot bound disk usage: a night of repeated
        # triggers writes hundreds of JPEGs that are all well inside the
        # retention window. Recordings are capped by file count; snapshots were
        # not, so a full SD card silently broke snapshotting AND threat analysis
        # (a missing file makes _encode_image_base64 raise, which the analyzer
        # swallows into a bogus level-5 "analysis unavailable").
        self._enforce_count_cap(self.unknown_dir, recursive=False)
        self._enforce_count_cap(self.known_dir, recursive=True)

    def _enforce_count_cap(self, directory: Path, recursive: bool = False):
        """Delete oldest-first so a directory never exceeds the file cap."""
        cap = self.config.snapshot_max_files
        if cap <= 0 or not directory.exists():
            return
        pattern = '**/*.jpg' if recursive else '*.jpg'
        try:
            images = sorted(
                (p for p in directory.glob(pattern) if p.is_file()),
                key=lambda p: p.stat().st_mtime
            )
            excess = len(images) - cap
            for old in images[:excess] if excess > 0 else []:
                old.unlink()
            if excess > 0:
                self.logger.info(
                    f"Snapshot cap ({cap}): deleted {excess} oldest from {directory}"
                )
        except Exception as e:
            self.logger.error(f"Snapshot cap enforcement failed for {directory}: {e}")

    def _cleanup_directory(self, directory: Path, cutoff: datetime, recursive: bool = False):
        if not directory.exists():
            return
        pattern = '**/*.jpg' if recursive else '*.jpg'
        deleted = 0
        for img_path in directory.glob(pattern):
            if img_path.is_file():
                try:
                    mtime = datetime.fromtimestamp(img_path.stat().st_mtime)
                    if mtime < cutoff:
                        img_path.unlink()
                        deleted += 1
                except Exception as e:
                    self.logger.error(f"Error deleting {img_path}: {e}")
        if deleted > 0:
            self.logger.info(f"Cleaned up {deleted} old snapshots from {directory}")


# ============================================================================
# Video Recorder
# ============================================================================

class VideoRecorder:
    """Records video clips on detection events using a background writer thread.

    Uses MJPG/.avi for crash-safe files (no moov atom issues like MP4).
    Only one recording at a time; subsequent start_recording calls are
    rejected while a recording is active.
    """

    def __init__(self, config: SentryConfig, logger: LogManager, on_saved=None):
        self.config = config
        self.logger = logger
        self.on_saved = on_saved  # called with (path, frame count) from the writer thread
        # Frames arrive from the camera thread while alerts start recordings
        self._lock = threading.RLock()
        self.recording_dir = Path(config.recording_dir)
        self.recording_dir.mkdir(parents=True, exist_ok=True)

        self._recording = False
        self._frame_queue: Optional[queue.Queue] = None
        self._stop_event = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        self._recording_start: Optional[float] = None

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start_recording(self, trigger_type: str) -> bool:
        """Begin a new recording. Returns False if already recording."""
        with self._lock:
            return self._start(trigger_type)

    def _start(self, trigger_type: str) -> bool:
        if self._recording:
            return False

        # A previous writer may still be draining. It must be finished before we
        # rebind state, otherwise it wakes up on the NEW queue and writes this
        # recording's frames into the PREVIOUS file (and the old stop_event
        # signal is erased by clear()), splitting both clips in half.
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=5)
            if self._writer_thread.is_alive():
                self.logger.error(
                    "Previous recording writer still running — refusing to "
                    f"start {trigger_type} recording"
                )
                return False

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{trigger_type}_{timestamp}.avi"
        filepath = self.recording_dir / filename

        # Per-recording queue and stop event, handed to the thread as arguments
        # rather than shared through instance attributes, so a lingering writer
        # can never observe the next recording's state.
        frame_queue: "queue.Queue" = queue.Queue(maxsize=300)
        stop_event = threading.Event()
        self._frame_queue = frame_queue
        self._stop_event = stop_event
        self._recording = True
        # monotonic: wall clock steps at boot (no RTC battery), which could make
        # this elapsed check negative or enormous.
        self._recording_start = time.monotonic()

        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            args=(filepath, frame_queue, stop_event),
            daemon=True
        )
        self._writer_thread.start()
        self.logger.info(f"Recording started: {filepath}")
        return True

    def poll(self) -> None:
        """Enforce the duration limit even when no frames are arriving.

        The auto-stop used to live ONLY in feed_frame(), so when the camera
        stalled — or the run loop's stale-frame path skipped feeding — the
        recording latched on forever: the writer never saw the stop event and
        every later start_recording() was refused, killing video capture for the
        rest of the sentry run, precisely during the event it exists to record.
        """
        with self._lock:
            if not self._recording or self._recording_start is None:
                return
            expired = (time.monotonic() - self._recording_start
                       >= self.config.recording_duration_seconds)
        if expired:
            self.stop_recording()

    def feed_frame(self, frame: np.ndarray) -> None:
        """Feed a frame to the active recording. Auto-stops after duration limit."""
        self.poll()
        with self._lock:
            if not self._recording:
                return
            frame_queue = self._frame_queue
        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass  # Drop frame rather than block the camera thread

    def stop_recording(self) -> None:
        """Signal the writer thread to finish and stop recording."""
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            self._stop_event.set()
        self.logger.info("Recording stop signalled")

    def _writer_loop(self, filepath: Path, frame_queue: "queue.Queue",
                     stop_event: threading.Event) -> None:
        """Background thread: drains frame queue and writes to video file.

        The queue and stop event are parameters, not instance attributes, so
        this thread is bound to exactly one recording for its whole life.
        """
        writer = None
        frames_written = 0
        try:
            fourcc = cv2.VideoWriter_fourcc(*self.config.recording_codec)

            while not stop_event.is_set() or not frame_queue.empty():
                try:
                    frame = frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                # Lazy-init writer on first frame (need frame dimensions)
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(filepath), fourcc,
                        self.config.recording_fps, (w, h)
                    )
                    if not writer.isOpened():
                        self.logger.error(f"Failed to open VideoWriter for {filepath}")
                        break

                writer.write(frame)
                frames_written += 1

        except Exception as e:
            self.logger.error(f"Recording writer error: {e}")
        finally:
            if writer is not None:
                writer.release()
            self.logger.info(
                f"Recording saved: {filepath} ({frames_written} frames, "
                f"{frames_written / max(self.config.recording_fps, 1):.1f}s)"
            )
            self._cleanup_old_recordings()
            if frames_written and self.on_saved:
                try:
                    self.on_saved(filepath, frames_written)
                except Exception as e:
                    self.logger.error(f"Clip follow-up failed: {e}")

    def _cleanup_old_recordings(self) -> None:
        """Delete oldest .avi files beyond max_files limit."""
        try:
            recordings = sorted(
                self.recording_dir.glob('*.avi'),
                key=lambda p: p.stat().st_mtime
            )
            excess = len(recordings) - self.config.recording_max_files
            if excess > 0:
                for old_file in recordings[:excess]:
                    old_file.unlink()
                    self.logger.info(f"Deleted old recording: {old_file.name}")
        except Exception as e:
            self.logger.error(f"Recording cleanup error: {e}")

    def release(self) -> None:
        """Force-stop recording and wait for writer thread to finish."""
        self.stop_recording()
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=10)
            # Only forget the thread if it actually finished — clearing the
            # reference on a still-running writer orphans it along with its open
            # VideoWriter handle.
            if self._writer_thread.is_alive():
                self.logger.error(
                    "Recording writer did not exit within 10s — clip may be truncated"
                )
            else:
                self._writer_thread = None


# ============================================================================
# AI Threat Analyzer
# ============================================================================

@dataclass
class ThreatAssessment:
    """Result of threat analysis"""
    threat_level: int  # 1-10 scale
    description: str
    reasoning: str
    deterrent_message: str = ''  # Spoken aloud near the vehicle as a warning
    error: Optional[str] = None


class ThreatAnalyzer:
    """AI-powered threat classification using Claude vision.

    Model is set via sentry_config.yaml threat_analysis.model
    (default claude-sonnet-5-6). Must support vision + structured outputs.
    """

    # Structured output schema — the API guarantees the response is valid
    # JSON matching this shape, so no text-recovery parsing is needed.
    OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "activity_level": {
                "type": "integer",
                "enum": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "description": "Activity/concern rating"
            },
            "description": {
                "type": "string",
                "description": "What is observed, max 15 words"
            },
            "reasoning": {
                "type": "string",
                "description": "1-2 sentence explanation"
            },
            "deterrent_message": {
                "type": "string",
                "description": ("2-3 sentence spoken notice specific to the observed "
                                "action/object; empty in diagnostic mode")
            }
        },
        "required": ["activity_level", "description", "reasoning", "deterrent_message"],
        "additionalProperties": False
    }

    REFUSAL_FALLBACK_MODELS = ("claude-sonnet-5-5", "claude-sonnet-5-6",
                               "claude-opus-5", "claude-opus-5-5", "claude-opus-5-6")

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self.client = None

        self._initialize()

    def _initialize(self):
        if not ANTHROPIC_AVAILABLE:
            self.logger.warning("Anthropic library not available - threat analysis disabled")
            return

        if not self.config.anthropic_api_key:
            self.logger.warning("Anthropic API key not configured - threat analysis disabled")
            return

        try:
            # Explicit short timeout + single retry. The SDK default is a 600s
            # timeout with 2 retries, so ONE vision call in a weak-signal spot
            # (parked in a garage) could block the detection thread for ~30
            # minutes: no detection, no recording, no deterrent, and no alert —
            # the car sat unguarded for the whole window.
            self.client = anthropic.Anthropic(
                api_key=self.config.anthropic_api_key,
                timeout=THREAT_ANALYSIS_TIMEOUT_S,
                max_retries=1,
            )
            self.logger.info("Claude threat analyzer initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize Anthropic client: {e}")
            self.client = None

    def _encode_image_base64(self, image_path: Path) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def analyze_threat(self, snapshot_path: Path, engine: str = '') -> ThreatAssessment:
        """Analyze a snapshot for threat level using Claude vision.

        engine is a line of vehicle data ("Engine: off"), or empty if unknown.
        """
        if self.client is None or not self.config.threat_analysis_enabled:
            return ThreatAssessment(
                threat_level=5,
                description="Unknown - threat analysis disabled",
                reasoning="Threat analysis not configured",
                error="Anthropic not available"
            )

        try:
            base64_image = self._encode_image_base64(snapshot_path)

            system_msg = (
                "You are a vehicle monitoring assistant helping a car owner review interior camera footage. "
                "The owner has set up an automated dashcam system in their personal vehicle to notify them "
                "of activity while it is parked. You describe what the camera sees so the owner can review it remotely."
            )

            if self.config.threat_analysis_diagnostic_mode:
                prompt = (
                    "This image is from the owner's parked vehicle interior camera. "
                    "Describe what you see — is anyone present, what are they doing, anything noteworthy? "
                    "Keep the reasoning to 2-3 sentences. Set activity_level to 0, description to "
                    "'Diagnostic Test - Analysis Working', and deterrent_message to an empty string."
                )
            else:
                perspective = self.config.threat_analysis_camera_perspective.strip()
                perspective_block = f"Camera placement: {perspective}\n\n" if perspective else ""
                engine_block = f"Reading from the vehicle itself, not the image: {engine}\n\n" if engine else ""
                prompt = (
                    "This image is from the interior camera of a privately owned parked vehicle. "
                    "The owner wants to know what is happening inside their car while it is parked.\n\n"
                    f"{perspective_block}"
                    f"{engine_block}"
                    "Look closely at the person's posture and hands, and at any objects or tools they "
                    "are holding or reaching for — e.g. a screwdriver, pry bar, cutting tool, wires, "
                    "the ignition/steering column, or open storage compartments. Rate the activity "
                    "level from 1 to 10 by how unusual or concerning it is to the owner:\n"
                    "1-2: Normal or expected — empty interior, or the owner/a known person acting routinely.\n"
                    "3-4: Unfamiliar person present but idle or just seated; not touching anything.\n"
                    "5-6: Person is searching, opening compartments, or handling items that aren't theirs.\n"
                    "7-8: Person is actively going through the vehicle or handling a tool near the controls.\n"
                    "9-10: Person is attempting to start, hotwire, force, or damage the vehicle, or holds a "
                    "tool at the ignition, steering column, or a window.\n\n"
                    "Then write a short spoken notice (2-3 sentences, under 40 words, second person "
                    "\"you\") to play through the car's speakers. Make it SPECIFIC to what you actually "
                    "see — name the item in their hands or the exact action in progress instead of a "
                    "generic warning. Escalate with the level:\n"
                    "- Low (1-3): Polite — the vehicle is monitored and the owner has been notified.\n"
                    "- Medium (4-6): Firm — reference what they are doing; it is being recorded and "
                    "reported to the owner.\n"
                    "- High (7-10): A direct command to stop the specific action and exit now; their "
                    "face and biometric data have been logged and the owner has been alerted.\n\n"
                    "Example (high, screwdriver at the steering column): \"Put down the screwdriver and "
                    "step out of the vehicle now. Your face and biometrics have been logged, and the "
                    "owner has been alerted.\"\n"
                    "Base everything only on what is actually visible — do not invent objects or actions. "
                    "Do not reference any AI system by name."
                )

            self.logger.info("Analyzing threat with Claude vision...")

            output_config = {"format": {"type": "json_schema", "schema": self.OUTPUT_SCHEMA}}
            if self.config.threat_analysis_effort:
                output_config["effort"] = self.config.threat_analysis_effort
            options = {}
            if self.config.threat_analysis_model.startswith(self.REFUSAL_FALLBACK_MODELS):
                # A photo of someone holding a tool can trip a safety filter. Have
                # the API retry on another model instead of losing the assessment.
                options = {
                    "extra_headers": {"anthropic-beta": "server-side-fallback-2026-07-01"},
                    "extra_body": {"fallbacks": "default"},
                }

            response = self.client.messages.create(
                model=self.config.threat_analysis_model,
                max_tokens=4000,  # includes thinking; the answer itself is ~200
                system=system_msg,
                output_config=output_config,
                **options,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": base64_image,
                                }
                            },
                            {"type": "text", "text": prompt},
                        ]
                    }
                ],
            )

            # Safety classifiers can decline; fall back to the static WAV
            # deterrent path exactly like any other analysis failure.
            if response.stop_reason == "refusal":
                self.logger.warning("Claude declined to analyze the snapshot (refusal)")
                return ThreatAssessment(
                    threat_level=5,
                    description="Analysis unavailable",
                    reasoning="Model declined to analyze this image",
                    error="Refusal"
                )

            result_text = "".join(
                b.text for b in response.content if b.type == "text"
            ).strip()
            # Only a normal finish guarantees the JSON is complete and matches the
            # schema; max_tokens and schema_enforcement_failed can both cut it off.
            if response.stop_reason != "end_turn" or not result_text:
                self.logger.warning(
                    f"No usable assessment — stop_reason={response.stop_reason!r}"
                )
                return ThreatAssessment(
                    threat_level=5,
                    description="Analysis unavailable",
                    reasoning=f"Model did not respond (stop_reason={response.stop_reason})",
                    error="Incomplete response"
                )

            result = json.loads(result_text)

            assessment = ThreatAssessment(
                threat_level=int(result['activity_level']),
                description=result['description'],
                reasoning=result['reasoning'],
                deterrent_message=result.get('deterrent_message', '')
            )

            self.logger.info(f"Threat analysis complete: Level {assessment.threat_level}/10 - {assessment.description}")
            return assessment

        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse Claude response as JSON: {e}")
            return ThreatAssessment(
                threat_level=5,
                description="Analysis error",
                reasoning="Failed to parse AI response",
                error=str(e)
            )
        except Exception as e:
            self.logger.error(f"Threat analysis failed: {e}")
            return ThreatAssessment(
                threat_level=5,
                description="Analysis unavailable",
                reasoning="Error during analysis",
                error=str(e)
            )


# ============================================================================
# Camera Watchdog
# ============================================================================

class CameraWatchdog:
    """Monitors camera health and handles recovery"""

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self.last_frame_time: Optional[float] = None
        self.consecutive_failures: int = 0
        self.camera: Optional[cv2.VideoCapture] = None
        self.is_healthy: bool = False
        self._lock = threading.Lock()
        self.gamma = self.GAMMA_NORMAL
        self._next_light_check = 0.0

    # The camera exposes for the bright windows, which leaves whoever is sitting
    # in front of them nearly black. Raising its gamma lifts the shadows without
    # blowing out the glass or slowing the frame rate, as a longer exposure does.
    GAMMA_NORMAL = 100
    GAMMA_MAX = 300
    TARGET_LUMA = 90.0
    LIGHT_CHECK_S = 0.5

    def _original_luma(self, luma):
        """What a brightness would be with the gamma left at normal."""
        return 255.0 * (np.asarray(luma, dtype=np.float64) / 255.0) ** (self.gamma / 100.0)

    def adapt_to_light(self, frame: np.ndarray):
        """Brighten a dark cabin, by as much as it needs. Call from the thread
        that reads the camera."""
        now = time.monotonic()
        if self.config.brightness_mode != 'adaptive' or now < self._next_light_check:
            return
        self._next_light_check = now + self.LIGHT_CHECK_S
        seen = float(np.median(cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)))
        original = min(max(float(self._original_luma(seen)), 1.0), 254.0)
        wanted = 100.0 * np.log(original / 255.0) / np.log(self.TARGET_LUMA / 255.0)
        wanted = min(max(wanted, self.GAMMA_NORMAL), self.GAMMA_MAX)
        # Whole steps, and only for a real change, so it doesn't hunt
        if abs(wanted - self.gamma) < 40:
            return
        gamma = int(round(wanted / 50.0) * 50)
        with self._lock:
            if self.camera is None or not self.camera.set(cv2.CAP_PROP_GAMMA, gamma):
                return
            self.gamma = gamma
        self.logger.info(f"Camera gamma {gamma} (scene brightness {original:.0f})")

    def undo_gamma(self, gray: np.ndarray) -> np.ndarray:
        if self.gamma == self.GAMMA_NORMAL:
            return gray
        return cv2.LUT(gray, np.round(self._original_luma(np.arange(256))).astype(np.uint8))

    def initialize_camera(self) -> Optional[cv2.VideoCapture]:
        retry_delay = self.config.watchdog_retry_delay

        for attempt in range(self.config.watchdog_max_retries):
            try:
                self.logger.info(f"Camera init attempt {attempt + 1}/{self.config.watchdog_max_retries}")

                camera = cv2.VideoCapture(self.config.camera_index)
                if not camera.isOpened():
                    raise RuntimeError(f"Failed to open camera at index {self.config.camera_index}")

                # Uncompressed video is limited to 10fps at 720p over USB
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution[0])
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution[1])
                camera.set(cv2.CAP_PROP_FPS, self.config.fps)
                camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                camera.set(cv2.CAP_PROP_GAMMA, self.GAMMA_NORMAL)  # the camera remembers the last one
                self.gamma = self.GAMMA_NORMAL

                ret, _ = camera.read()
                if not ret:
                    camera.release()
                    raise RuntimeError("Camera opened but failed to read frame")

                actual_w = camera.get(cv2.CAP_PROP_FRAME_WIDTH)
                actual_h = camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
                actual_fps = camera.get(cv2.CAP_PROP_FPS)
                self.logger.info(f"Camera initialized: {actual_w}x{actual_h} @ {actual_fps}fps")

                with self._lock:
                    self.camera = camera
                    self.is_healthy = True
                    self.consecutive_failures = 0
                    self.last_frame_time = time.monotonic()

                return camera

            except Exception as e:
                self.logger.error(f"Camera init failed: {e}")
                if attempt < self.config.watchdog_max_retries - 1:
                    self.logger.info(f"Retrying in {retry_delay:.1f}s...")
                    time.sleep(retry_delay)
                    retry_delay *= self.config.watchdog_backoff_multiplier

        self.logger.error("Camera initialization failed after all retries")
        return None

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        # The blocking read MUST happen outside the lock. camera.read() has no
        # timeout — V4L2's VIDIOC_DQBUF can stall indefinitely on a USB bus
        # reset while the fd stays valid — and attempt_recovery()/check_health()
        # need this same lock. Holding it across the read deadlocked recovery
        # permanently: the sentry never recovered, activate() never returned,
        # VIVIAN never resumed wake-word listening, and systemd never restarted
        # (the process was alive). That was a power-cycle-only failure.
        with self._lock:
            if self.camera is None or not self.is_healthy:
                return False, None
            camera = self.camera

        ret, frame = camera.read()

        with self._lock:
            # Recovery may have released/replaced the camera while we were
            # blocked in read() — discard results from the stale handle.
            if camera is not self.camera:
                return False, None

            if ret:
                self.last_frame_time = time.monotonic()
                self.consecutive_failures = 0
                return True, frame
            else:
                self.consecutive_failures += 1
                self.logger.warning(f"Frame read failed ({self.consecutive_failures} consecutive)")
                if self.consecutive_failures >= 3:
                    self.is_healthy = False
                return False, None

    def check_health(self) -> bool:
        with self._lock:
            if not self.is_healthy or self.last_frame_time is None:
                return False
            elapsed = time.monotonic() - self.last_frame_time
            if elapsed > self.config.watchdog_timeout:
                self.logger.warning(f"Camera timeout: {elapsed:.1f}s since last frame")
                self.is_healthy = False
                return False
            return True

    def attempt_recovery(self) -> bool:
        self.logger.info("Attempting camera recovery...")
        with self._lock:
            if self.camera is not None:
                try:
                    self.camera.release()
                except Exception:
                    pass
                self.camera = None
            self.is_healthy = False

        time.sleep(self.config.watchdog_retry_delay)
        return self.initialize_camera() is not None

    def release(self):
        with self._lock:
            if self.camera is not None:
                try:
                    self.camera.release()
                except Exception:
                    pass
                self.camera = None
            self.is_healthy = False


# ============================================================================
# Tamper Detection
# ============================================================================

class TamperDetector:
    """Detects camera obstruction via sustained low pixel variance.

    Low variance catches both dark covers (tape, hand) and bright covers
    (white cloth, paper) since both produce near-uniform images.  Real
    nighttime scenes still have sensor noise (variance 10-50+), so a
    threshold of 5.0 is well below normal.  The 5-second sustained
    duration prevents false positives from momentary occlusions.
    """

    def __init__(self, config: SentryConfig, logger: LogManager):
        self.config = config
        self.logger = logger
        self._low_variance_start: Optional[float] = None

    def check_frame(self, frame: np.ndarray) -> bool:
        """Return True if obstruction is confirmed (sustained low variance)."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = float(np.var(gray))

        if variance < self.config.tamper_obstruction_variance_threshold:
            now = time.monotonic()
            if self._low_variance_start is None:
                self._low_variance_start = now
                self.logger.warning(
                    f"Tamper: low variance detected ({variance:.2f}), starting timer"
                )
            elif now - self._low_variance_start >= self.config.tamper_obstruction_consecutive_seconds:
                self.logger.warning(
                    f"Tamper: sustained low variance ({variance:.2f}) for "
                    f"{now - self._low_variance_start:.1f}s - obstruction confirmed"
                )
                return True
        else:
            if self._low_variance_start is not None:
                self.logger.info("Tamper: variance recovered, resetting timer")
            self._low_variance_start = None

        return False

    def reset(self):
        """Clear timer state (e.g. after camera recovery)."""
        self._low_variance_start = None


# ============================================================================
# Movement (GPS)
# ============================================================================

GPS_SHARED_FILE = "/tmp/vivian_gps.json"


class MovementMonitor:
    """Knows where the car is, and whether it has left where it was parked."""

    MIN_SATS = 5           # fewer than this and the position wanders on its own
    MAX_AGE_S = 10
    SPEED_CONFIRM_S = 5
    SPEED_MIN_DISTANCE_M = 30
    DISTANCE_CONFIRM_S = 10

    def __init__(self, config: SentryConfig):
        self.config = config
        self.reset()

    def reset(self):
        self._first_fixes: List[Tuple[float, float]] = []
        self._parked: Optional[Tuple[float, float]] = None
        self._fast_since: Optional[float] = None
        self._far_since: Optional[float] = None
        self._last: Optional[Tuple[float, float]] = None
        self.speed_mph = 0.0

    def _read(self) -> Optional[Dict]:
        try:
            with open(GPS_SHARED_FILE) as f:
                gps = json.load(f)
            if (gps.get('has_fix') and gps['lat'] is not None and gps['lon'] is not None
                    and abs(time.time() - gps.get('timestamp', 0)) < self.MAX_AGE_S):
                return gps
        except (OSError, ValueError, KeyError):
            pass
        return None

    @staticmethod
    def _distance_m(a, b) -> float:
        dy = (a[0] - b[0]) * 111195
        dx = (a[1] - b[1]) * 111195 * math.cos(math.radians(a[0]))
        return math.hypot(dx, dy)

    def update(self) -> bool:
        """Call about once a second. True while the car is clearly moving away."""
        gps = self._read()
        if gps is None:
            return False
        here = (gps['lat'], gps['lon'])
        self._last = here
        if gps.get('sats_used', 0) < self.MIN_SATS:
            return False
        self.speed_mph = gps.get('speed_mph') or 0.0

        if self._parked is None:
            self._first_fixes.append(here)
            if len(self._first_fixes) >= 10:
                mid = len(self._first_fixes) // 2
                self._parked = (sorted(p[0] for p in self._first_fixes)[mid],
                                sorted(p[1] for p in self._first_fixes)[mid])
            return False

        # Both tests must hold for several seconds: one wild GPS fix isn't theft
        now = time.monotonic()
        away = self._distance_m(here, self._parked)
        fast = (self.speed_mph >= self.config.movement_speed_mph
                and away >= self.SPEED_MIN_DISTANCE_M)
        self._fast_since = (self._fast_since or now) if fast else None
        far = away >= self.config.movement_distance_m
        self._far_since = (self._far_since or now) if far else None
        return bool((fast and now - self._fast_since >= self.SPEED_CONFIRM_S)
                    or (far and now - self._far_since >= self.DISTANCE_CONFIRM_S))

    def describe(self) -> str:
        """Where the car is, with a map link. Empty if it was never known."""
        gps = self._read()
        spot = (gps['lat'], gps['lon']) if gps else self._last
        if spot is None:
            return ""
        label = "Location" if gps else "Last known location"
        return f"{label}: https://maps.google.com/?q={spot[0]:.5f},{spot[1]:.5f}"


# ============================================================================
# Engine (VITALS)
# ============================================================================

VITALS_SHARED_FILE = "/tmp/vivian_vitals.json"


class EngineMonitor:
    """Engine state from the VITALS Hub. Silent when there isn't one."""

    MAX_AGE_S = 5
    CONFIRM_S = 2          # a single stray spark reading isn't a start

    def __init__(self):
        self.reset()

    def reset(self):
        self._seen_off = False
        self._running_since: Optional[float] = None
        self.started_at: Optional[float] = None  # monotonic; started while armed

    @staticmethod
    def _read() -> Optional[Dict]:
        """Live engine data, or None without a connected Hub reporting real readings.

        A connected Hub that sends nothing has gone to sleep, which it only does
        with the engine off. It wakes by itself when the engine cranks.
        """
        try:
            path = Path(VITALS_SHARED_FILE)
            if time.time() - path.stat().st_mtime > EngineMonitor.MAX_AGE_S:
                return None
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if not state.get('connected') or not state.get('status'):
            return None
        live = state.get('live') or {'running': False}
        return None if live.get('sim') else live

    def update(self):
        """Call about once a second to notice the engine starting or stopping."""
        live = self._read()
        if live is None:
            self._running_since = None
            return
        if not live.get('running'):
            self.reset()
            self._seen_off = True
            return
        now = time.monotonic()
        self._running_since = self._running_since or now
        # An engine that was already running when armed isn't a start
        if self._seen_off and self.started_at is None and now - self._running_since >= self.CONFIRM_S:
            self.started_at = now

    def describe(self) -> str:
        live = self._read()
        if live is None:
            return ""
        if not live.get('running'):
            return "Engine: off"
        rpm = live.get('rpm')
        return "Engine: RUNNING" + (f" at {rpm:.0f} rpm" if rpm is not None else "")


# ============================================================================
# Main Sentry System
# ============================================================================

class SentryHooks:
    """What the host does with sentry events. The defaults do nothing."""

    def armed(self):
        """The camera works and the car is being watched."""

    def say(self, key: str, text: str):
        """Play a short line without blocking."""

    def deterrent(self, assessment: ThreatAssessment):
        """Warn the intruder aloud without blocking."""

    def welcome(self, names: List[str]):
        """Greet a recognized person. May block."""

    def status(self, event: str, assessment: Optional[ThreatAssessment] = None):
        """Publish the latest event for the displays."""


@dataclass
class Incident:
    """One intruder event, from the first alert until its cooldown runs out."""
    until: float
    last_check: float
    persons: int
    level: int = 0
    analyzing: bool = False
    extra_person_frames: int = 0
    clips_sent: int = 0
    clips_allowed: int = 0
    repeat: int = 0            # how many incidents in a row this person has caused
    recheck_s: float = 45.0


class VehicleSentry:
    """Main sentry system orchestrator.

    Nothing slow runs on the detection loop. The camera has its own thread,
    which also feeds the recorder; AI analysis, alerts, speech and clip
    compression each run elsewhere. So a bad connection can never stop the
    sentry from watching or recording.
    """

    CAMERA_GIVE_UP_S = 180.0      # hand control back rather than retry forever
    MAX_FRAME_ERRORS = 20
    LOOK_AFTER_SEEN_S = 10.0      # keep checking this long after last seeing someone
    ENGINE_GRACE_S = 20.0         # time to recognize the owner before reporting a start
    INTRUDER_MEMORY_S = 600.0     # a stranger seen this recently is behind the start
    CLIP_MAX_BYTES = 9_000_000    # Discord refuses more than 10MB

    def __init__(self, config: SentryConfig, outbox: AlertOutbox,
                 hooks: Optional[SentryHooks] = None):
        self.config = config
        self.outbox = outbox
        self.hooks = hooks or SentryHooks()

        # Initialize components
        self.logger = LogManager(self.config)
        self.logger.info("Initializing Vehicle Sentry System Mk3...")

        self.motion_detector = MotionDetector(self.config, self.logger)
        self.person_detector = PersonDetector(self.config, self.logger)
        self.snapshot_manager = SnapshotManager(self.config, self.logger)
        self.watchdog = CameraWatchdog(self.config, self.logger)
        self.threat_analyzer = ThreatAnalyzer(self.config, self.logger)
        self.tamper_detector = TamperDetector(self.config, self.logger)
        self.movement = MovementMonitor(self.config)
        self.engine = EngineMonitor()

        self.video_recorder: Optional[VideoRecorder] = None
        if self.config.recording_enabled:
            self.video_recorder = VideoRecorder(self.config, self.logger, self._clip_saved)

        # Face recognizer (may fail gracefully)
        self.face_recognizer: Optional[FaceRecognizer] = None
        self._init_face_recognizer()

        self.last_cleanup = time.monotonic()
        self._stop = threading.Event()
        self._frame_lock = threading.Lock()
        self.reset_for_run()

    def _init_face_recognizer(self):
        try:
            self.face_recognizer = FaceRecognizer(self.config, self.logger)
            if self.face_recognizer.app is None:
                self.logger.warning("Face recognition unavailable - will alert on all persons")
                self.face_recognizer = None
        except Exception as e:
            self.logger.error(f"Face recognizer init failed: {e}")
            self.face_recognizer = None

    def reset_for_run(self):
        """Clear everything from the last run; the loaded models are kept."""
        # A new event, not clear(): threads left over from the last run must
        # still see theirs set.
        self._stop = threading.Event()
        self.end_reason = 'stopped'  # stopped | known | camera_failed | camera_lost | crashed
        self.detected_known: List[str] = []
        self.paused_until = 0.0
        self._look_until = 0.0
        self.incident: Optional[Incident] = None
        self.frame_count = 0
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._last_frame_at = time.monotonic()
        self._confirmed_no_face_frames = 0
        self._announced_person = False
        self._last_tamper_alert: Optional[float] = None
        self.person_detector.reset_confirmation()
        self.person_detector.tracked_persons.clear()
        if self.face_recognizer:
            self.face_recognizer.reset_voting()
        self.motion_detector.reset()
        self.tamper_detector.reset()
        self.movement.reset()
        self.engine.reset()
        self._last_intruder_at: Optional[float] = None
        self._engine_alert_level = 0  # highest alert sent for the current engine start

    def stop(self):
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def latest_frame(self) -> Tuple[Optional[np.ndarray], int]:
        with self._frame_lock:
            return self._latest_frame, self._frame_id

    # ------------------------------------------------------------------
    # Image preparation
    # ------------------------------------------------------------------

    def adjust_brightness(self, frame: np.ndarray) -> np.ndarray:
        if self.config.brightness_mode == 'off':
            return frame
        elif self.config.brightness_mode == 'manual':
            return cv2.convertScaleAbs(frame, alpha=self.config.manual_brightness, beta=0)
        elif self.config.brightness_mode == 'adaptive':
            # CLAHE only helps badly-exposed scenes (night, glare). Skip it
            # when the frame is already well exposed — it's one of the most
            # expensive per-frame steps at 720p.
            small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            mean_luma = float(small.mean())
            if 60.0 <= mean_luma <= 190.0:
                return frame
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)
            enhanced_lab = cv2.merge([l_enhanced, a, b])
            return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return frame

    def _upright(self, frame: np.ndarray) -> np.ndarray:
        return cv2.rotate(frame, cv2.ROTATE_180) if self.config.rotate_180 else frame

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _alert(self, title: str, text: str, level: Optional[int] = None, **attachments):
        facts = "\n".join(filter(None, [self.engine.describe(), self.movement.describe()]))
        self.outbox.send(title, text, level, location=facts, **attachments)

    def _record(self, trigger: str):
        if self.video_recorder is not None:
            self.video_recorder.start_recording(trigger)

    def _incident_active(self) -> bool:
        return self.incident is not None and time.monotonic() < self.incident.until

    def _handle_intruder(self, frame: np.ndarray, persons: int, face_seen: bool):
        """Someone who isn't recognized: record, alert, then assess."""
        self.logger.warning(f"ALERT: unrecognized person(s): {persons} (face seen: {face_seen})")
        now = time.monotonic()
        # Someone who simply stays is the same event: space the full alerts out
        # (90s, 4.5min, then every 13.5min by default) and send fewer clips
        previous = self.incident
        repeat = min(previous.repeat + 1, 2) if previous and now - previous.until < 60 else 0
        self.incident = incident = Incident(
            until=now + self.config.unknown_cooldown_seconds * 3 ** repeat, last_check=now,
            persons=persons, repeat=repeat, recheck_s=self.config.recheck_seconds * 2 ** repeat,
            clips_allowed=min(self.config.recording_upload_clips, 1 if repeat else 99))
        self._last_intruder_at = now
        self._record('unknown' if face_seen else 'no_face')
        if face_seen:
            self.hooks.say("unknown_person", "Unknown person detected. Running threat analysis.")
        else:
            self.hooks.say("person_no_face", "Person detected. Unable to identify. Running threat analysis.")
        self._announced_person = False

        snapshot = self.snapshot_manager.save_snapshot(frame, persons)
        who = "Someone" if persons == 1 else f"{persons} people"
        # The first alert goes out now. Email, the slower channel, waits for the
        # assessment so each incident is one message there, not two.
        first_channel = 'discord' if 'discord' in self.outbox.channels else None
        self._alert(f"{who} in the {VEHICLE}",
                    "Not recognized. Recording now, assessment to follow.",
                    image=snapshot, only=first_channel)
        self._assess(incident, snapshot, first=True)

    def _follow_up(self, frame: np.ndarray, persons: int, moving: bool):
        """Someone is still there during an incident: keep recording, and alert
        again only if it gets worse."""
        incident = self.incident
        self._last_intruder_at = time.monotonic()
        if moving:  # hours of someone sitting still would push out the first clips
            self._record('ongoing')

        incident.extra_person_frames = (
            incident.extra_person_frames + 1 if persons > incident.persons else 0)
        if incident.extra_person_frames >= 3:
            incident.persons = persons
            incident.extra_person_frames = 0
            snapshot = self.snapshot_manager.save_snapshot(frame, persons)
            self._alert(f"Now {persons} people in the {VEHICLE}", "Another person has appeared.",
                        image=snapshot)

        now = time.monotonic()
        if not incident.analyzing and now - incident.last_check >= incident.recheck_s:
            incident.last_check = now
            self._assess(incident, self.snapshot_manager.save_snapshot(frame, persons), first=False)

    def _assess(self, incident: Incident, snapshot: Path, first: bool):
        """Have Claude judge a snapshot, off the detection loop."""
        incident.analyzing = True
        run = self._stop

        def work():
            try:
                threat = self.threat_analyzer.analyze_threat(snapshot, self.engine.describe())
                self._assessed(incident, snapshot, threat, first, run)
            except Exception as e:
                self.logger.error(f"Threat assessment failed: {e}")
            finally:
                incident.analyzing = False
        threading.Thread(target=work, name="sentry-assess", daemon=True).start()

    def _assessed(self, incident: Incident, snapshot: Path, threat: ThreatAssessment,
                  first: bool, run: threading.Event):
        if self.engine.started_at is not None:
            threat.threat_level = 10  # whatever the photo shows, they started the car
        level = threat.threat_level
        if threat.error:
            if not first:
                return
            if 'email' in self.outbox.channels:
                self._alert(f"Unrecognized person in the {VEHICLE}",
                            "The AI assessment wasn't available. Photo attached.",
                            image=snapshot, only='email')
        elif first:
            incident.level = level
            self._alert(threat.description, threat.reasoning, level, image=snapshot, only='email')
            self._alert(f"Threat level {level}/10 ({severity(level)})",
                        f"**{threat.description}**\n{threat.reasoning}", level, only='discord')
        elif level >= incident.level + 2 or (level >= 7 > incident.level):
            self.logger.warning(f"Threat rose from {incident.level} to {level}")
            incident.level = level
            self._alert(f"Getting worse: threat level {level}/10",
                        f"{threat.description}\n{threat.reasoning}", level, image=snapshot)
        else:
            return
        self.hooks.status("unknown_person", None if threat.error else threat)
        if not run.is_set():  # the owner may have been recognized meanwhile
            self.hooks.deterrent(threat)

    def _handle_known(self, names: List[str], confidence: float, frame: np.ndarray):
        self.logger.info(f"KNOWN PERSON(S): {', '.join(names)} (confidence: {confidence:.2f})")
        for name in names:
            self.snapshot_manager.save_snapshot(frame, len(names), is_known=True, person_name=name)
        self.hooks.status(f"known: {', '.join(names)}")
        if self.config.known_person_stops:
            self.detected_known = names
            self.end_reason = 'known'
            self.stop()  # before speaking, so no deterrent follows the welcome
        else:
            self.paused_until = time.monotonic() + self.config.known_person_cooldown
            self.logger.info(f"Sentry paused for {self.config.known_person_cooldown}s")
        self.hooks.welcome(names)

    def _check_engine(self):
        """Report the engine being started while armed (needs a VITALS Hub)."""
        self.engine.update()
        started = self.engine.started_at
        if started is None:
            self._engine_alert_level = 0
            return
        now = time.monotonic()
        stranger = (self._last_intruder_at is not None
                    and now - self._last_intruder_at < self.INTRUDER_MEMORY_S)
        if stranger:
            level, title = 10, f"STRANGER STARTED THE {VEHICLE.upper()}"
            text = "The engine was started with an unrecognized person in the car."
        elif now - started >= self.ENGINE_GRACE_S:
            level, title = 8, f"The {VEHICLE} was started"
            text = "Sentry is on and nobody has been recognized."
        else:
            return
        if level <= self._engine_alert_level or self.stopped:
            return
        self._engine_alert_level = level
        self.logger.warning(f"ALERT: engine started while armed (level {level})")
        self._record('engine')
        frame, _ = self.latest_frame()
        snapshot = None
        if frame is not None:
            snapshot = self.snapshot_manager.save_snapshot(self._upright(frame), 0)
        self._alert(title, text, level, image=snapshot)
        assessment = ThreatAssessment(level, "Engine started while armed", text,
                                      "Shut the engine off and get out of the vehicle now. You are "
                                      "being recorded, and the owner has been alerted.")
        self.hooks.status("engine_started", assessment)
        self.hooks.deterrent(assessment)
        if self.incident is not None:
            self.incident.level = max(self.incident.level, level)

    def _tamper_cooldown_active(self) -> bool:
        return (self._last_tamper_alert is not None
                and time.monotonic() - self._last_tamper_alert < self.config.tamper_cooldown_seconds)

    def _handle_tamper(self, title: str, text: str, snapshot: Optional[Path] = None):
        self.logger.warning(f"TAMPER ALERT: {title}")
        self._last_tamper_alert = time.monotonic()
        self._alert(title, text, 10, image=snapshot)
        self.hooks.status("tamper", ThreatAssessment(10, title, text))
        self.hooks.say("tamper_detected", "Potential tampering detected. Treating as unknown threat.")

    # ------------------------------------------------------------------
    # Clips
    # ------------------------------------------------------------------

    def _clip_saved(self, path: Path, frames: int):
        """Runs on the recorder's writer thread once a clip is complete."""
        incident = self.incident
        if incident is not None:
            if incident.clips_sent >= incident.clips_allowed:
                return
            incident.clips_sent += 1
        elif self.config.recording_upload_clips <= 0:
            return
        if 'discord' in self.outbox.channels:
            threading.Thread(target=self._send_clip, args=(path, frames), daemon=True).start()

    def _send_clip(self, path: Path, frames: int):
        """Compress a clip small enough to post, and send it off the car."""
        small = path.with_suffix('.mp4')
        try:
            subprocess.run(
                ['nice', '-n', '15', 'ffmpeg', '-v', 'error', '-y', '-i', str(path),
                 '-vf', 'scale=960:-2', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '28',
                 '-maxrate', '1500k', '-bufsize', '3000k', '-pix_fmt', 'yuv420p', '-threads', '2',
                 '-movflags', '+faststart', '-fs', str(self.CLIP_MAX_BYTES), str(small)],
                check=True, timeout=180, stdin=subprocess.DEVNULL, capture_output=True)
        except (OSError, subprocess.SubprocessError) as e:
            self.logger.error(f"Could not compress {path.name}: {type(e).__name__}")
            small.unlink(missing_ok=True)
            return
        seconds = frames / max(self.config.recording_fps, 1)
        self._alert("Video clip", f"{seconds:.0f} seconds. The full-quality copy is on the car.",
                    video=small, only='discord')

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> None:
        """
        Process a single frame through the detection pipeline.

        Confirmation and face voting run in PARALLEL:
        - Every frame with a person feeds both the confirmation buffer AND face voting
        - Action is taken only when BOTH confirmation is met AND voting resolves
        """
        # Frame-skip check FIRST — brightness/rotation are not free, and
        # running them on frames we then discard defeats the skip setting.
        self.frame_count += 1
        if self.frame_count % self.config.process_every_n_frames != 0:
            return
        if time.monotonic() < self.paused_until:
            return

        frame = self._upright(self.adjust_brightness(frame))

        # Motion only decides whether to START looking. Once someone has been seen,
        # keep looking: a person sitting still is still there.
        now = time.monotonic()
        moving = self.motion_detector.detect(frame)
        if not moving and now >= self._look_until:
            return

        # Person detection (YOLO + ByteTrack)
        detections, annotated_frame = self.person_detector.detect(frame)
        confirmed = self.person_detector.confirm_detection(detections)
        if not detections:
            if self.face_recognizer:
                self.face_recognizer.age_votes([])
            if not any(self.person_detector.confirmation_buffer):
                self._announced_person = False
            return

        self._look_until = now + self.LOOK_AFTER_SEEN_S

        # Feed face voting buffer IN PARALLEL with confirmation
        face_result = None
        if self.face_recognizer is not None:
            face_result = self.face_recognizer.identify_all_persons(frame, detections)
            votes = {tid: len(buf) for tid, buf in self.face_recognizer.track_voting.items()}
            self.logger.info(
                f"[frame {self.frame_count}] {len(detections)}p | "
                f"{'confirmed' if confirmed else 'confirming'} | votes {votes}")

        if not confirmed:
            self._confirmed_no_face_frames = 0
            return
        if not self._announced_person and not self._incident_active():
            self._announced_person = True
            self.hooks.say("person_detected", "Person detected. Running facial recognition.")

        persons = len(detections)
        known = face_result['known_names'] if face_result else []
        unrecognized = face_seen = False

        if self.face_recognizer is None:
            unrecognized = True  # can't tell, so treat everyone as unknown
        elif face_result is not None:
            self._confirmed_no_face_frames = 0
            unrecognized = bool(face_result['unknown_track_ids'])
            face_seen = any(not r.get('timed_out') and not r['identified']
                            for r in face_result['all_results'].values())
            self.logger.info(f"RESULT: known={known}, unknown={face_result['unknown_track_ids']}")
            self.logger.log_detection(
                persons, float(np.mean([d['confidence'] for d in detections])),
                ','.join(known) or 'Unknown',
                float(np.mean([r['confidence'] for r in face_result['all_results'].values()])),
                list(face_result['all_results']))
        elif self.face_recognizer.track_voting:
            self._confirmed_no_face_frames = 0
        else:
            # Confirmed, but no face has been visible at all
            self._confirmed_no_face_frames += 1
            if self._confirmed_no_face_frames >= self.config.face_voting_timeout_frames:
                self._confirmed_no_face_frames = 0
                unrecognized = True

        # A stranger beside the owner still gets an alert, before standing down
        if self._incident_active():
            if not known:
                self._follow_up(annotated_frame, persons, moving)
        elif unrecognized:
            self._handle_intruder(annotated_frame, max(1, persons - len(known)), face_seen)
        if known:
            confidence = float(np.mean([r['confidence'] for r in face_result['all_results'].values()
                                        if r['identified']]))
            self._handle_known(known, confidence, annotated_frame)

    def periodic_maintenance(self, force: bool = False):
        """Hourly cleanup. Pass force=True at startup: the hourly gate meant a
        sentry run shorter than an hour never cleaned up at all, so disk use
        only ever grew on typical arm/disarm cycles."""
        now = time.monotonic()
        if force or now - self.last_cleanup > 3600:
            self.last_cleanup = now
            self.snapshot_manager.cleanup_old_snapshots()
            self.person_detector.cleanup_old_tracks()

    # ------------------------------------------------------------------
    # Threads and main loop
    # ------------------------------------------------------------------

    def _camera_loop(self, run: threading.Event):
        """Reads the camera continuously and feeds the recorder, whatever the
        detection loop is busy with."""
        interval = 1.0 / max(self.config.recording_fps, 1.0)
        next_recorded = 0.0
        while not run.is_set():
            try:
                ret, frame = self.watchdog.read_frame()
                if not ret or frame is None or frame.size == 0:
                    run.wait(0.01)
                    continue
                now = time.monotonic()
                with self._frame_lock:
                    self._latest_frame = frame
                    self._frame_id += 1
                    self._last_frame_at = now
                self.watchdog.adapt_to_light(frame)
                # Throttled to the recording rate, or clips play in slow motion
                if self.video_recorder is not None and self.video_recorder.is_recording \
                        and now >= next_recorded:
                    next_recorded = max(next_recorded + interval, now)
                    self.video_recorder.feed_frame(self._upright(frame).copy())
            except Exception as e:
                self.logger.error(f"Camera thread error: {e}")
                run.wait(0.1)

    def _monitor_loop(self, run: threading.Event):
        """Once a second: is the camera still alive, and is the car still here?"""
        moving = False
        next_update = 0.0
        while not run.wait(1.0):
            try:
                if self.video_recorder is not None:
                    self.video_recorder.poll()

                dark_for = time.monotonic() - self._last_frame_at
                if dark_for > self.config.camera_lost_alert_seconds and not self._tamper_cooldown_active():
                    self._handle_tamper("Camera lost", f"No picture for {dark_for:.0f} seconds while "
                                                       "armed. It may have been unplugged.")

                self._check_engine()

                if self.config.movement_enabled and self.movement.update():
                    now = time.monotonic()
                    speed = f"About {self.movement.speed_mph:.0f} mph."
                    if not moving:
                        moving = True
                        self.logger.warning("ALERT: the car is moving while armed")
                        self._record('moving')
                        self._alert(f"The {VEHICLE} is moving", f"It has left where it was parked. {speed}", 10)
                        self.hooks.status("moving", ThreatAssessment(10, "Car is moving", speed))
                        next_update = now + self.config.movement_update_seconds
                    elif now >= next_update:
                        next_update = now + self.config.movement_update_seconds
                        self._alert("Still moving", speed, 10, only=(
                            'discord' if 'discord' in self.outbox.channels else None))
            except Exception as e:
                self.logger.error(f"Monitor error: {e}")

    def run(self):
        """Watch until stopped. self.end_reason says why it ended."""
        run = self._stop
        self.logger.info("Starting Vehicle Sentry System Mk3 (with AI Threat Analysis)...")

        # Reclaim disk before arming, not an hour in — most runs are shorter
        # than the hourly maintenance gate, so cleanup never used to happen.
        try:
            self.periodic_maintenance(force=True)
        except Exception as e:
            self.logger.error(f"Startup maintenance failed: {e}")

        if self.watchdog.initialize_camera() is None:
            self.end_reason = 'camera_failed'
            return

        threads = []
        try:
            try:
                # Keep only the newest frame, so read_frame() is never stale
                self.watchdog.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            self.logger.info("Camera warming up (2 seconds)...")
            warmup_end = time.monotonic() + 2.0
            warmup_frames = 0
            while time.monotonic() < warmup_end and not run.is_set():
                ok, frame = self.watchdog.read_frame()
                warmup_frames += ok
                if ok:
                    self.watchdog.adapt_to_light(frame)
                time.sleep(0.05)
            if run.is_set():
                return
            if not warmup_frames:
                self.end_reason = 'camera_failed'
                return

            self._last_frame_at = time.monotonic()
            self.motion_detector.start_time = time.monotonic()
            for target in (self._camera_loop, self._monitor_loop):
                threads.append(threading.Thread(target=target, args=(run,), daemon=True))
                threads[-1].start()
            self.logger.info("Sentry system active. Monitoring for persons...")
            self.hooks.armed()
            self._watch(run)
        finally:
            run.set()
            for thread in threads:
                thread.join(timeout=2)
            if self.video_recorder is not None:
                self.video_recorder.release()
            self.watchdog.release()
            self.logger.info(f"Sentry system stopped ({self.end_reason})")

    def _watch(self, run: threading.Event):
        seen_id = -1
        last_recovery = 0.0
        errors = 0
        while not run.is_set():
            frame, frame_id = self.latest_frame()

            if frame is None or frame_id == seen_id:
                now = time.monotonic()
                dark_for = now - self._last_frame_at
                if dark_for > self.CAMERA_GIVE_UP_S:
                    # This runs inside VIVIAN's wake callback. Retrying forever
                    # left her deaf until the power was cut.
                    self.logger.error(f"No camera for {dark_for:.0f}s - giving up")
                    self.end_reason = 'camera_lost'
                    return
                if now - max(self._last_frame_at, last_recovery) > self.config.watchdog_timeout:
                    self.logger.warning("Loss of camera feed detected")
                    if self.watchdog.attempt_recovery():
                        self.motion_detector.reset()
                        self.tamper_detector.reset()
                    last_recovery = time.monotonic()
                else:
                    run.wait(0.01)
                continue
            seen_id = frame_id

            try:
                self._check_obstruction(frame)
                self.process_frame(frame)
                self.periodic_maintenance()
                errors = 0
            except Exception as e:
                # One bad frame must not quietly end the watch
                errors += 1
                self.logger.error(f"Frame error {errors}: {e}\n{traceback.format_exc()}")
                if errors >= self.MAX_FRAME_ERRORS:
                    self.end_reason = 'crashed'
                    return
                run.wait(0.1)

    def _check_obstruction(self, frame: np.ndarray):
        if self.frame_count % self.config.tamper_obstruction_check_interval != 0:
            return
        # Judged at the original brightness: brightened noise would hide a covered lens
        gray = self.watchdog.undo_gamma(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if self.tamper_detector.check_frame(gray):
            self.tamper_detector.reset()
            if not self._tamper_cooldown_active():
                self._record('tamper')
                snapshot = self.snapshot_manager.save_snapshot(self._upright(frame), 0)
                self._handle_tamper("Camera covered", "The picture has gone blank while armed. "
                                                      "Something may be over the lens.", snapshot)


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VIVIAN Sentry System")
    parser.add_argument('--snapshot', action='store_true',
                        help='Capture a single frame as sentry_snapshot.jpg and exit')
    args = parser.parse_args()

    config = SentryConfig.from_yaml(CONFIG_FILE)

    if args.snapshot:
        cap = cv2.VideoCapture(config.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.resolution[1])
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("Error: failed to capture frame")
            sys.exit(1)
        if config.rotate_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        out_path = Path(__file__).parent / 'sentry_snapshot.jpg'
        cv2.imwrite(str(out_path), frame)
        print(f"Snapshot saved to {out_path}")
        sys.exit(0)

    with open(CONFIG_FILE) as f:
        outbox = AlertOutbox(Path(__file__).parent / 'outbox', yaml.safe_load(f) or {})
    sentry = VehicleSentry(config, outbox)
    try:
        sentry.run()
    except KeyboardInterrupt:
        pass
