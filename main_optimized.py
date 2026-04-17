"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                    EYE MOTION READER - OPTIMIZED v2.0                         ║
║                     Enhanced Accuracy & Stability                             ║
╚═══════════════════════════════════════════════════════════════════════════════╝

OPTIMIZATIONS IMPLEMENTED:
1. Improved Blink Detection     - Adaptive thresholds + state machine
2. Stabilized Gaze Tracking     - Kalman filter implementation
3. Reduced Noise/Jitter         - Multiple filtering techniques
4. Enhanced Calibration         - Per-user adaptive calibration

Run: python main_optimized.py
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import time
import os
from datetime import datetime
from collections import deque
from dataclasses import dataclass
from enum import Enum
import urllib.request
import ssl
import shutil

MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

def download_model():
    if not os.path.exists(MODEL_PATH):
        print(f"   📥 Downloading face landmarker model...")
        context = ssl._create_unverified_context()
        with urllib.request.urlopen(MODEL_URL, context=context) as response, open(MODEL_PATH, 'wb') as out_file:
            shutil.copyfileobj(response, out_file)
        print(f"   ✅ Model downloaded")


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION 1: ADAPTIVE BLINK DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
"""
PROBLEM: Fixed EAR thresholds don't work for all users.
         Some have naturally smaller eyes, others wear glasses.

SOLUTION: 
1. ADAPTIVE THRESHOLD: Learn user's open-eye EAR during calibration
   - Threshold = learned_baseline * 0.75 (75% of open eye)
   
2. STATE MACHINE: Track blink phases for better accuracy
   - OPEN → CLOSING → CLOSED → OPENING → OPEN
   - Requires complete cycle for valid blink

3. DOUBLE-BLINK FILTER: Require brief eye-open between blinks
   - Prevents long eye-closure from counting as multiple blinks
"""

class BlinkState(Enum):
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    OPENING = "OPENING"


@dataclass
class BlinkStats:
    """Tracks blink statistics for adaptive thresholds."""
    ear_samples: list
    baseline_ear: float = 0.0
    threshold: float = 0.21
    calibrated: bool = False


class OptimizedBlinkDetector:
    """
    Enhanced blink detection with adaptive thresholds and state machine.
    """
    
    def __init__(self, 
                 baseline_ratio=0.75,      # Threshold = baseline * this
                 min_closed_frames=2,      # Minimum frames in CLOSED state
                 max_closed_frames=15,     # Maximum frames (prevents false positives)
                 reopen_frames=3):         # Frames needed to confirm reopening
        
        self.baseline_ratio = baseline_ratio
        self.min_closed_frames = min_closed_frames
        self.max_closed_frames = max_closed_frames
        self.reopen_frames = reopen_frames
        
        # Adaptive threshold learning
        self.stats = BlinkStats(ear_samples=[])
        self.calibration_frames = 60  # ~2 seconds at 30fps
        
        # State machine
        self.state = BlinkState.OPEN
        self.closed_frame_count = 0
        self.open_frame_count = 0
        
        # Results
        self.blink_count = 0
        self.last_blink_time = 0
    
    def calibrate(self, ear):
        """
        Learn user's baseline EAR during calibration.
        
        WHY ADAPTIVE:
        - User A might have baseline EAR of 0.35 (large eyes)
        - User B might have baseline EAR of 0.22 (smaller eyes)
        - Fixed threshold of 0.21 would fail for User B
        """
        self.stats.ear_samples.append(ear)
        
        if len(self.stats.ear_samples) >= self.calibration_frames:
            # Use 90th percentile to ignore blinks during calibration
            self.stats.baseline_ear = np.percentile(self.stats.ear_samples, 90)
            
            # Set adaptive threshold
            self.stats.threshold = self.stats.baseline_ear * self.baseline_ratio
            self.stats.calibrated = True
            
            return True
        return False
    
    def detect(self, ear):
        """
        Detect blink using state machine.
        
        STATE TRANSITIONS:
        OPEN → CLOSING:    EAR drops below threshold
        CLOSING → CLOSED:  EAR stays below for min_closed_frames
        CLOSED → OPENING:  EAR rises above threshold
        OPENING → OPEN:    EAR stays above for reopen_frames
        
        BLINK COUNTED:     When transitioning CLOSED → OPENING
        """
        if not self.stats.calibrated:
            return False, ear, self.state.value
        
        threshold = self.stats.threshold
        blink_detected = False
        
        # State machine logic
        if self.state == BlinkState.OPEN:
            if ear < threshold:
                self.state = BlinkState.CLOSING
                self.closed_frame_count = 1
        
        elif self.state == BlinkState.CLOSING:
            if ear < threshold:
                self.closed_frame_count += 1
                if self.closed_frame_count >= self.min_closed_frames:
                    self.state = BlinkState.CLOSED
            else:
                # False alarm - eye didn't fully close
                self.state = BlinkState.OPEN
                self.closed_frame_count = 0
        
        elif self.state == BlinkState.CLOSED:
            if ear < threshold:
                self.closed_frame_count += 1
                # Timeout - not a real blink (maybe user looking down)
                if self.closed_frame_count > self.max_closed_frames:
                    self.state = BlinkState.OPEN
                    self.closed_frame_count = 0
            else:
                # Eye is reopening - count the blink!
                self.state = BlinkState.OPENING
                self.open_frame_count = 1
                blink_detected = True
                self.blink_count += 1
                self.last_blink_time = time.time()
        
        elif self.state == BlinkState.OPENING:
            if ear >= threshold:
                self.open_frame_count += 1
                if self.open_frame_count >= self.reopen_frames:
                    self.state = BlinkState.OPEN
                    self.closed_frame_count = 0
            else:
                # Eye closing again - reset
                self.state = BlinkState.CLOSED
                self.open_frame_count = 0
        
        return blink_detected, ear, self.state.value


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION 2: KALMAN FILTER FOR GAZE STABILIZATION
# ═══════════════════════════════════════════════════════════════════════════════
"""
PROBLEM: Raw gaze values are noisy due to:
         - Landmark detection inaccuracy
         - Camera noise
         - Micro-saccades (tiny involuntary eye movements)

SOLUTION: KALMAN FILTER
         - Predicts next gaze position based on velocity
         - Fuses prediction with measurement
         - Automatically adapts to noise levels

COMPARED TO SIMPLE FILTERS:
┌──────────────────────┬────────────────┬───────────────┬──────────────┐
│ Filter               │ Latency        │ Noise Removal │ Adaptability │
├──────────────────────┼────────────────┼───────────────┼──────────────┤
│ Moving Average       │ High (N/2)     │ Good          │ None         │
│ EMA                  │ Medium         │ Medium        │ Fixed α      │
│ Kalman Filter ✓      │ Low            │ Excellent     │ Auto-adapts  │
└──────────────────────┴────────────────┴───────────────┴──────────────┘
"""


class KalmanFilter1D:
    """
    1D Kalman Filter for gaze stabilization.
    
    KALMAN FILTER EXPLAINED:
    1. PREDICT: Estimate next state based on previous state + velocity
    2. UPDATE:  Correct prediction using actual measurement
    3. ADAPT:   Kalman gain balances trust between prediction and measurement
    """
    
    def __init__(self, 
                 process_noise=0.01,      # How much state can change per frame
                 measurement_noise=0.1):  # How noisy our measurements are
        
        # State: [position, velocity]
        self.state = np.array([0.0, 0.0])
        
        # State transition matrix (position changes by velocity each frame)
        self.F = np.array([[1, 1],
                           [0, 1]])
        
        # Measurement matrix (we only measure position)
        self.H = np.array([[1, 0]])
        
        # Process noise covariance
        self.Q = np.array([[process_noise, 0],
                           [0, process_noise * 0.1]])
        
        # Measurement noise covariance
        self.R = np.array([[measurement_noise]])
        
        # State covariance (uncertainty)
        self.P = np.eye(2)
    
    def predict(self):
        """Predict next state."""
        # State prediction
        self.state = self.F @ self.state
        # Covariance prediction
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.state[0]
    
    def update(self, measurement):
        """Update state with measurement."""
        # Innovation (measurement residual)
        y = measurement - (self.H @ self.state)[0]
        
        # Innovation covariance
        S = (self.H @ self.P @ self.H.T)[0, 0] + self.R[0, 0]
        
        # Kalman gain
        K = (self.P @ self.H.T) / S
        
        # State update
        self.state = self.state + K.flatten() * y
        
        # Covariance update
        I = np.eye(2)
        self.P = (I - K @ self.H) @ self.P
        
        return self.state[0]
    
    def filter(self, measurement):
        """Run full predict-update cycle."""
        self.predict()
        return self.update(measurement)


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION 3: MULTI-STAGE NOISE REDUCTION
# ═══════════════════════════════════════════════════════════════════════════════
"""
NOISE REDUCTION PIPELINE:
1. OUTLIER REJECTION:  Discard values outside 3 standard deviations
2. MEDIAN FILTER:      Remove spike noise (preserves edges)
3. KALMAN FILTER:      Predict & smooth with velocity model
4. DEAD ZONE:          Ignore micro-movements below threshold

Each stage handles different types of noise:
┌─────────────────┬────────────────────────────────────────────┐
│ Noise Type      │ Handled By                                 │
├─────────────────┼────────────────────────────────────────────┤
│ Spikes          │ Outlier rejection + Median filter          │
│ High-frequency  │ Kalman filter (low-pass effect)            │
│ Drift           │ Dead zone + periodic recalibration         │
│ Jitter          │ Kalman velocity model                      │
└─────────────────┴────────────────────────────────────────────┘
"""


class NoiseReducer:
    """Multi-stage noise reduction for gaze signals."""
    
    def __init__(self, 
                 window_size=5,           # Median filter window
                 outlier_threshold=3.0,   # Standard deviations for outlier
                 dead_zone=0.02):         # Ignore movements smaller than this
        
        self.window_size = window_size
        self.outlier_threshold = outlier_threshold
        self.dead_zone = dead_zone
        
        # Buffers
        self.history = deque(maxlen=window_size)
        self.kalman = KalmanFilter1D(process_noise=0.005, measurement_noise=0.05)
        
        # Statistics for outlier detection
        self.running_mean = 0.0
        self.running_std = 0.1
        self.alpha = 0.1  # For running statistics update
    
    def is_outlier(self, value):
        """Check if value is statistical outlier."""
        if self.running_std < 0.001:
            return False
        z_score = abs(value - self.running_mean) / self.running_std
        return z_score > self.outlier_threshold
    
    def update_statistics(self, value):
        """Update running mean and std."""
        self.running_mean = self.alpha * value + (1 - self.alpha) * self.running_mean
        deviation = abs(value - self.running_mean)
        self.running_std = self.alpha * deviation + (1 - self.alpha) * self.running_std
    
    def apply_dead_zone(self, value, reference):
        """Ignore small movements (dead zone)."""
        if abs(value - reference) < self.dead_zone:
            return reference
        return value
    
    def filter(self, raw_value):
        """
        Apply full noise reduction pipeline.
        
        PIPELINE:
        Raw → Outlier Check → History → Median → Kalman → Dead Zone → Output
        """
        # Stage 1: Outlier rejection
        if self.is_outlier(raw_value):
            raw_value = self.running_mean  # Replace with mean
        
        # Update statistics
        self.update_statistics(raw_value)
        
        # Stage 2: Add to history for median filter
        self.history.append(raw_value)
        
        # Stage 3: Median filter (removes spikes)
        if len(self.history) >= 3:
            median_value = np.median(list(self.history))
        else:
            median_value = raw_value
        
        # Stage 4: Kalman filter
        kalman_value = self.kalman.filter(median_value)
        
        # Stage 5: Dead zone
        final_value = self.apply_dead_zone(kalman_value, self.running_mean)
        
        return final_value


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZATION 4: ENHANCED USER CALIBRATION
# ═══════════════════════════════════════════════════════════════════════════════
"""
CALIBRATION IMPROVEMENTS:
1. MULTI-POINT CALIBRATION:  Learn up/center/down positions
2. RANGE NORMALIZATION:      Map user's range to consistent scale
3. SENSITIVITY ADJUSTMENT:   Auto-tune thresholds per user
4. DRIFT CORRECTION:         Periodic micro-recalibration

CALIBRATION FLOW:
┌─────────────────────────────────────────────────────────────────┐
│ Phase 1: Look CENTER (30 frames)  → Learn baseline             │
│ Phase 2: Look UP (30 frames)      → Learn up extent            │
│ Phase 3: Look DOWN (30 frames)    → Learn down extent          │
│ Phase 4: Calculate normalized thresholds                        │
└─────────────────────────────────────────────────────────────────┘
"""


class CalibrationPhase(Enum):
    NOT_STARTED = "NOT_STARTED"
    LOOK_CENTER = "LOOK_CENTER"
    LOOK_UP = "LOOK_UP"
    LOOK_DOWN = "LOOK_DOWN"
    COMPLETE = "COMPLETE"


class EnhancedCalibrator:
    """
    Multi-point calibration system for personalized tracking.
    """
    
    def __init__(self, samples_per_phase=30):
        self.samples_per_phase = samples_per_phase
        self.phase = CalibrationPhase.NOT_STARTED
        
        # Collected samples
        self.center_samples = []
        self.up_samples = []
        self.down_samples = []
        
        # Calibration results
        self.center_baseline = 0.0
        self.up_extent = 0.0
        self.down_extent = 0.0
        self.gaze_range = 0.0
        
        # Computed thresholds
        self.up_threshold = -0.08
        self.down_threshold = 0.08
        
        # Drift correction
        self.drift_samples = deque(maxlen=300)  # 10 seconds of center data
        self.last_drift_correction = 0
    
    def start(self):
        """Begin calibration sequence."""
        self.phase = CalibrationPhase.LOOK_CENTER
        self.center_samples = []
        self.up_samples = []
        self.down_samples = []
    
    def add_sample(self, gaze_y):
        """Add calibration sample for current phase."""
        if self.phase == CalibrationPhase.LOOK_CENTER:
            self.center_samples.append(gaze_y)
            if len(self.center_samples) >= self.samples_per_phase:
                self.center_baseline = np.median(self.center_samples)
                self.phase = CalibrationPhase.LOOK_UP
                return "LOOK_UP"
        
        elif self.phase == CalibrationPhase.LOOK_UP:
            self.up_samples.append(gaze_y)
            if len(self.up_samples) >= self.samples_per_phase:
                self.up_extent = np.percentile(self.up_samples, 10)  # Use 10th percentile
                self.phase = CalibrationPhase.LOOK_DOWN
                return "LOOK_DOWN"
        
        elif self.phase == CalibrationPhase.LOOK_DOWN:
            self.down_samples.append(gaze_y)
            if len(self.down_samples) >= self.samples_per_phase:
                self.down_extent = np.percentile(self.down_samples, 90)  # Use 90th percentile
                self._compute_thresholds()
                self.phase = CalibrationPhase.COMPLETE
                return "COMPLETE"
        
        return None
    
    def _compute_thresholds(self):
        """
        Compute personalized thresholds from calibration data.
        
        LOGIC:
        - Center to Up range = center_baseline - up_extent
        - Center to Down range = down_extent - center_baseline
        - Threshold = 40% of respective range
        """
        up_range = self.center_baseline - self.up_extent
        down_range = self.down_extent - self.center_baseline
        self.gaze_range = up_range + down_range
        
        # Set thresholds at 40% of each direction's range
        self.up_threshold = self.center_baseline - (up_range * 0.4)
        self.down_threshold = self.center_baseline + (down_range * 0.4)
    
    def normalize_gaze(self, raw_gaze):
        """
        Normalize gaze value to consistent scale.
        
        Maps user's personal range to [-1, 1] scale.
        """
        if self.phase != CalibrationPhase.COMPLETE:
            return raw_gaze
        
        # Offset by baseline
        centered = raw_gaze - self.center_baseline
        
        # Normalize by range
        if self.gaze_range > 0:
            normalized = centered / (self.gaze_range / 2)
            return np.clip(normalized, -1.0, 1.0)
        return centered
    
    def correct_drift(self, gaze_y):
        """
        Correct for baseline drift over time.
        
        When user is looking at center for extended period,
        use that data to micro-adjust the baseline.
        """
        # Only track samples near center
        if abs(gaze_y - self.center_baseline) < 0.05:
            self.drift_samples.append(gaze_y)
        
        # Apply drift correction every 300 samples
        if len(self.drift_samples) >= 300:
            current_time = time.time()
            if current_time - self.last_drift_correction > 10:
                new_baseline = np.median(list(self.drift_samples))
                drift = new_baseline - self.center_baseline
                
                # Only correct if drift is significant but not too large
                if 0.01 < abs(drift) < 0.05:
                    self.center_baseline += drift * 0.5  # Partial correction
                    self.up_threshold += drift * 0.5
                    self.down_threshold += drift * 0.5
                
                self.last_drift_correction = current_time
                self.drift_samples.clear()
    
    @property
    def is_complete(self):
        return self.phase == CalibrationPhase.COMPLETE
    
    def get_progress(self):
        """Get calibration progress percentage."""
        if self.phase == CalibrationPhase.LOOK_CENTER:
            return len(self.center_samples) / self.samples_per_phase * 33
        elif self.phase == CalibrationPhase.LOOK_UP:
            return 33 + len(self.up_samples) / self.samples_per_phase * 33
        elif self.phase == CalibrationPhase.LOOK_DOWN:
            return 66 + len(self.down_samples) / self.samples_per_phase * 34
        elif self.phase == CalibrationPhase.COMPLETE:
            return 100
        return 0


# ═══════════════════════════════════════════════════════════════════════════════
# OPTIMIZED GAZE TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class OptimizedGazeTracker:
    """
    Fully optimized gaze tracking with all improvements.
    """
    
    def __init__(self):
        self.calibrator = EnhancedCalibrator()
        self.noise_reducer = NoiseReducer()
        
        # Previous state for change detection
        self.prev_direction = "CENTER"
        self.direction_frames = 0
        self.min_direction_frames = 3  # Require sustained gaze for action
    
    def calculate_raw_gaze(self, landmarks, width, height):
        """Calculate raw normalized gaze from landmarks."""
        # Landmark indices
        LEFT_IRIS = [474, 475, 476, 477]
        RIGHT_IRIS = [469, 470, 471, 472]
        
        def get_pt(idx):
            return np.array([landmarks[idx].x * width, landmarks[idx].y * height])
        
        # Iris centers
        left_iris = np.mean([get_pt(i) for i in LEFT_IRIS], axis=0)
        right_iris = np.mean([get_pt(i) for i in RIGHT_IRIS], axis=0)
        
        # Eye centers (stable reference)
        left_center = (get_pt(263) + get_pt(362)) / 2
        right_center = (get_pt(133) + get_pt(33)) / 2
        
        # Eye widths for normalization
        left_width = np.linalg.norm(get_pt(263) - get_pt(362))
        right_width = np.linalg.norm(get_pt(133) - get_pt(33))
        
        if left_width == 0 or right_width == 0:
            return 0.0
            
        # Normalized relative gaze
        left_gaze = (left_iris[1] - left_center[1]) / left_width
        right_gaze = (right_iris[1] - right_center[1]) / right_width
        
        return (left_gaze + right_gaze) / 2
    
    def track(self, landmarks, width, height):
        """
        Track gaze with full optimization pipeline.
        
        Returns:
            tuple: (direction, raw_gaze, filtered_gaze, normalized_gaze)
        """
        # Get raw gaze
        raw_gaze = self.calculate_raw_gaze(landmarks, width, height)
        
        # Apply noise reduction
        filtered_gaze = self.noise_reducer.filter(raw_gaze)
        
        # Apply calibration normalization
        normalized_gaze = self.calibrator.normalize_gaze(filtered_gaze)
        
        # Apply drift correction
        self.calibrator.correct_drift(filtered_gaze)
        
        # Determine direction with hysteresis
        if not self.calibrator.is_complete:
            direction = "CALIBRATING"
        elif filtered_gaze < self.calibrator.up_threshold:
            direction = "UP"
        elif filtered_gaze > self.calibrator.down_threshold:
            direction = "DOWN"
        else:
            direction = "CENTER"
        
        # Require sustained direction (reduces false triggers)
        if direction == self.prev_direction:
            self.direction_frames += 1
        else:
            self.direction_frames = 1
            self.prev_direction = direction
        
        # Only report direction if sustained
        if self.direction_frames < self.min_direction_frames:
            direction = "CENTER"
        
        return direction, raw_gaze, filtered_gaze, normalized_gaze


# ═══════════════════════════════════════════════════════════════════════════════
# LANDMARK UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def calculate_ear(landmarks, width, height):
    """Calculate average EAR for both eyes."""
    LEFT_EYE = {'P1': 362, 'P2': 385, 'P3': 387, 'P4': 263, 'P5': 373, 'P6': 380}
    RIGHT_EYE = {'P1': 33, 'P2': 160, 'P3': 158, 'P4': 133, 'P5': 153, 'P6': 144}
    
    def get_pt(idx):
        return np.array([landmarks[idx].x * width, landmarks[idx].y * height])
    
    def eye_ear(pts):
        v1 = np.linalg.norm(get_pt(pts['P2']) - get_pt(pts['P6']))
        v2 = np.linalg.norm(get_pt(pts['P3']) - get_pt(pts['P5']))
        h = np.linalg.norm(get_pt(pts['P1']) - get_pt(pts['P4']))
        return (v1 + v2) / (2.0 * h) if h > 0 else 0
    
    return (eye_ear(LEFT_EYE) + eye_ear(RIGHT_EYE)) / 2


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM CONTROLLER
# ═══════════════════════════════════════════════════════════════════════════════

class SystemController:
    """System actions with cooldowns."""
    
    def __init__(self):
        self.scroll_cooldown = 0.1
        self.screenshot_cooldown = 2.0
        self.scroll_amount = 4
        self.screenshot_dir = "screenshots"
        
        self.last_scroll = 0
        self.last_screenshot = 0
        self.stats = {'scroll_up': 0, 'scroll_down': 0, 'screenshots': 0}
        
        os.makedirs(self.screenshot_dir, exist_ok=True)
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
    
    def scroll_up(self):
        if time.time() - self.last_scroll >= self.scroll_cooldown:
            pyautogui.scroll(self.scroll_amount)
            self.last_scroll = time.time()
            self.stats['scroll_up'] += 1
            return True
        return False
    
    def scroll_down(self):
        if time.time() - self.last_scroll >= self.scroll_cooldown:
            pyautogui.scroll(-self.scroll_amount)
            self.last_scroll = time.time()
            self.stats['scroll_down'] += 1
            return True
        return False
    
    def screenshot(self):
        if time.time() - self.last_screenshot >= self.screenshot_cooldown:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.screenshot_dir, f"screenshot_{ts}.png")
            pyautogui.screenshot(path)
            self.last_screenshot = time.time()
            self.stats['screenshots'] += 1
            return path
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def draw_optimized_hud(frame, state):
    """Draw enhanced HUD with optimization metrics."""
    h, w = frame.shape[:2]
    
    # Panel
    cv2.rectangle(frame, (10, 10), (350, 220), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (350, 220), (80, 80, 80), 1)
    
    # Title
    cv2.putText(frame, "Eye Motion Reader v2.0 (Optimized)", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # Calibration
    if not state.get('calibrated', False):
        phase = state.get('cal_phase', 'CALIBRATING')
        progress = state.get('cal_progress', 0)
        cv2.putText(frame, f"Calibration: {phase}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.rectangle(frame, (20, 70), (330, 85), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 70), (20 + int(310 * progress / 100), 85), (0, 255, 255), -1)
        cv2.putText(frame, f"{progress:.0f}%", (160, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    else:
        # Action
        action = state.get('action', 'IDLE')
        colors = {'IDLE': (100, 100, 100), 'SCROLL_UP': (0, 255, 255),
                  'SCROLL_DOWN': (255, 0, 255), 'SCREENSHOT': (0, 0, 255)}
        cv2.putText(frame, f"Action: {action}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors.get(action, (255, 255, 255)), 2)
    
    # Metrics
    cv2.putText(frame, f"Raw Gaze: {state.get('raw_gaze', 0):+.4f}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(frame, f"Filtered: {state.get('filtered_gaze', 0):+.4f}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, f"Normalized: {state.get('normalized_gaze', 0):+.4f}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Blink
    cv2.putText(frame, f"EAR: {state.get('ear', 0):.3f} | State: {state.get('blink_state', 'OPEN')}", 
                (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    
    # Stats
    stats = state.get('stats', {})
    cv2.putText(frame, f"↑{stats.get('scroll_up', 0)} ↓{stats.get('scroll_down', 0)} 📸{stats.get('screenshots', 0)}", 
                (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Instructions
    cv2.rectangle(frame, (0, h - 25), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, "Q: Quit | C: Recalibrate | P: Pause",
                (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("╔" + "═" * 58 + "╗")
    print("║       EYE MOTION READER v2.0 - OPTIMIZED EDITION        ║")
    print("╚" + "═" * 58 + "╝")
    
    # Initialize Tasks API
    download_model()
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    gaze_tracker = OptimizedGazeTracker()
    blink_detector = OptimizedBlinkDetector()
    system = SystemController()
    
    paused = False
    
    print("\n📋 CALIBRATION SEQUENCE:")
    print("   1. Look at CENTER of screen")
    print("   2. Look UP when prompted")
    print("   3. Look DOWN when prompted")
    print("\n   Press Q to quit, C to recalibrate, P to pause\n")
    
    gaze_tracker.calibrator.start()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        state = {'calibrated': gaze_tracker.calibrator.is_complete,
                 'cal_phase': gaze_tracker.calibrator.phase.value,
                 'cal_progress': gaze_tracker.calibrator.get_progress(),
                 'action': 'IDLE', 'stats': system.stats}
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        results = detector.detect(mp_image)
        
        if results.face_landmarks and len(results.face_landmarks) > 0:
            landmarks = results.face_landmarks[0]
            
            # Calculate EAR
            ear = calculate_ear(landmarks, w, h)
            state['ear'] = ear
            
            # Calibration phase
            if not gaze_tracker.calibrator.is_complete:
                raw_gaze = gaze_tracker.calculate_raw_gaze(landmarks, w, h)
                next_phase = gaze_tracker.calibrator.add_sample(raw_gaze)
                if next_phase:
                    print(f"   ✓ {next_phase}")
                
                # Also calibrate blink detector
                if not blink_detector.stats.calibrated:
                    blink_detector.calibrate(ear)
            
            elif not paused:
                # Track gaze
                direction, raw, filtered, normalized = gaze_tracker.track(landmarks, w, h)
                state['raw_gaze'] = raw
                state['filtered_gaze'] = filtered
                state['normalized_gaze'] = normalized
                
                # Actions
                if direction == "UP" and system.scroll_up():
                    state['action'] = 'SCROLL_UP'
                elif direction == "DOWN" and system.scroll_down():
                    state['action'] = 'SCROLL_DOWN'
                
                # Blink detection
                blink, _, blink_state = blink_detector.detect(ear)
                state['blink_state'] = blink_state
                if blink:
                    path = system.screenshot()
                    if path:
                        state['action'] = 'SCREENSHOT'
                        print(f"📸 {path}")
            else:
                state['action'] = 'PAUSED'
        
        draw_optimized_hud(frame, state)
        cv2.imshow('Eye Motion Reader v2.0', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            gaze_tracker = OptimizedGazeTracker()
            blink_detector = OptimizedBlinkDetector()
            gaze_tracker.calibrator.start()
            print("🔄 Recalibrating...")
        elif key == ord('p'):
            paused = not paused
            print(f"{'⏸️ Paused' if paused else '▶️ Resumed'}")
    
    print(f"\n📊 Final Stats: {system.stats}")
    cap.release()
    cv2.destroyAllWindows()
    # detector handles cleanup automatically


if __name__ == "__main__":
    main()
