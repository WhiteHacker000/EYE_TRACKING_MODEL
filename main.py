"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                           EYE MOTION READER                                   ║
║                     Hands-Free Screen Control System                          ║
║                     (MediaPipe Tasks API Version)                             ║
╚═══════════════════════════════════════════════════════════════════════════════╝

Usage:
    python main.py

Controls:
    Q - Quit application
    C - Recalibrate gaze baseline
    P - Pause/Resume control
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import time
import os
import urllib.request
from datetime import datetime
from collections import deque


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

class Config:
    """Central configuration for all parameters."""
    
    # Camera settings
    CAMERA_INDEX = 0
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    
    # Gaze detection thresholds
    GAZE_UP_THRESHOLD = -0.08
    GAZE_DOWN_THRESHOLD = 0.08
    GAZE_SMOOTHING_ALPHA = 0.35
    
    # Blink detection
    EAR_THRESHOLD = 0.21
    BLINK_CONSEC_FRAMES = 2
    
    # System control
    SCROLL_AMOUNT = 5
    SCROLL_COOLDOWN = 0.08
    SCREENSHOT_COOLDOWN = 2.0
    SCREENSHOT_DIR = "screenshots"
    
    # Calibration
    CALIBRATION_FRAMES = 30
    
    # Model path
    MODEL_PATH = "face_landmarker.task"
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


# ═══════════════════════════════════════════════════════════════════════════════
# LANDMARK INDICES
# ═══════════════════════════════════════════════════════════════════════════════

class Landmarks:
    """MediaPipe Face Mesh landmark indices."""
    
    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]
    
    LEFT_EYE_INNER = 263
    LEFT_EYE_OUTER = 362
    RIGHT_EYE_INNER = 133
    RIGHT_EYE_OUTER = 33
    
    LEFT_EYE_EAR = {'P1': 362, 'P2': 385, 'P3': 387, 'P4': 263, 'P5': 373, 'P6': 380}
    RIGHT_EYE_EAR = {'P1': 33, 'P2': 160, 'P3': 158, 'P4': 133, 'P5': 153, 'P6': 144}


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def download_model():
    """Download the face landmarker model if not present."""
    if not os.path.exists(Config.MODEL_PATH):
        print(f"   📥 Downloading face landmarker model...")
        urllib.request.urlretrieve(Config.MODEL_URL, Config.MODEL_PATH)
        print(f"   ✅ Model downloaded")


def landmark_to_pixels(landmark, width, height):
    """Convert normalized landmark to pixel coordinates."""
    return np.array([landmark.x * width, landmark.y * height])


def euclidean_distance(p1, p2):
    """Calculate Euclidean distance between two points."""
    return np.linalg.norm(p1 - p2)


# ═══════════════════════════════════════════════════════════════════════════════
# WEBCAM CAPTURE
# ═══════════════════════════════════════════════════════════════════════════════

class WebcamCapture:
    """Handles webcam initialization and frame capture."""
    
    def __init__(self, camera_index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        if not self.cap.isOpened():
            raise RuntimeError("Cannot access webcam")
    
    def read(self):
        """Read and return mirrored frame."""
        ret, frame = self.cap.read()
        if ret:
            return cv2.flip(frame, 1)
        return None
    
    def release(self):
        """Release webcam resources."""
        self.cap.release()


# ═══════════════════════════════════════════════════════════════════════════════
# FACE DETECTOR (Using Tasks API)
# ═══════════════════════════════════════════════════════════════════════════════

class FaceDetector:
    """Detects face and extracts landmarks using MediaPipe Tasks API."""
    
    def __init__(self):
        download_model()
        
        base_options = python.BaseOptions(model_asset_path=Config.MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
    
    def detect(self, frame):
        """
        Detect face landmarks in frame.
        
        Returns:
            landmarks list or None if no face detected
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        results = self.detector.detect(mp_image)
        
        if results.face_landmarks and len(results.face_landmarks) > 0:
            return results.face_landmarks[0]
        return None
    
    def close(self):
        """Release resources."""
        pass  # Tasks API handles cleanup automatically


# ═══════════════════════════════════════════════════════════════════════════════
# EYE LANDMARK EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

class EyeLandmarkExtractor:
    """Extracts and processes eye-specific landmarks."""
    
    @staticmethod
    def get_iris_center(landmarks, iris_indices, width, height):
        """Calculate iris center from 4 cardinal landmarks."""
        points = [landmark_to_pixels(landmarks[i], width, height) 
                  for i in iris_indices]
        return np.mean(points, axis=0)
    
    @staticmethod
    def get_eye_center(landmarks, inner_idx, outer_idx, width, height):
        """Calculate eye socket center from corner landmarks."""
        inner = landmark_to_pixels(landmarks[inner_idx], width, height)
        outer = landmark_to_pixels(landmarks[outer_idx], width, height)
        return (inner + outer) / 2
    
    @staticmethod
    def get_eye_width(landmarks, inner_idx, outer_idx, width, height):
        """Calculate eye width for normalization."""
        inner = landmark_to_pixels(landmarks[inner_idx], width, height)
        outer = landmark_to_pixels(landmarks[outer_idx], width, height)
        return euclidean_distance(inner, outer)


# ═══════════════════════════════════════════════════════════════════════════════
# BLINK DETECTOR
# ═══════════════════════════════════════════════════════════════════════════════

class BlinkDetector:
    """Detects blinks using Eye Aspect Ratio algorithm."""
    
    def __init__(self, threshold=0.21, consec_frames=2):
        self.threshold = threshold
        self.consec_frames = consec_frames
        self.frame_counter = 0
        self.blink_count = 0
    
    def calculate_ear(self, landmarks, eye_points, width, height):
        """Calculate Eye Aspect Ratio for one eye."""
        def pt(key):
            return landmark_to_pixels(landmarks[eye_points[key]], width, height)
        
        v1 = euclidean_distance(pt('P2'), pt('P6'))
        v2 = euclidean_distance(pt('P3'), pt('P5'))
        h = euclidean_distance(pt('P1'), pt('P4'))
        
        if h == 0:
            return 0.0
        return (v1 + v2) / (2.0 * h)
    
    def detect(self, landmarks, width, height):
        """Detect if a blink occurred."""
        left_ear = self.calculate_ear(landmarks, Landmarks.LEFT_EYE_EAR, width, height)
        right_ear = self.calculate_ear(landmarks, Landmarks.RIGHT_EYE_EAR, width, height)
        avg_ear = (left_ear + right_ear) / 2
        
        blink_detected = False
        
        if avg_ear < self.threshold:
            self.frame_counter += 1
            if self.frame_counter >= self.consec_frames:
                blink_detected = True
                self.blink_count += 1
                self.frame_counter = 0
        else:
            self.frame_counter = 0
        
        return blink_detected, avg_ear


# ═══════════════════════════════════════════════════════════════════════════════
# GAZE TRACKER
# ═══════════════════════════════════════════════════════════════════════════════

class GazeTracker:
    """Tracks vertical gaze direction with head stabilization."""
    
    def __init__(self, up_threshold=-0.08, down_threshold=0.08, alpha=0.35):
        self.up_threshold = up_threshold
        self.down_threshold = down_threshold
        self.alpha = alpha
        
        self.smoothed_gaze = 0.0
        self.baseline = 0.0
        self.calibrated = False
        self.calibration_samples = []
    
    def calculate_normalized_gaze(self, landmarks, width, height):
        """Calculate head-stabilized normalized gaze position."""
        extractor = EyeLandmarkExtractor
        
        # Left eye
        left_iris = extractor.get_iris_center(landmarks, Landmarks.LEFT_IRIS, width, height)
        left_center = extractor.get_eye_center(landmarks, Landmarks.LEFT_EYE_INNER, 
                                                Landmarks.LEFT_EYE_OUTER, width, height)
        left_width = extractor.get_eye_width(landmarks, Landmarks.LEFT_EYE_INNER,
                                              Landmarks.LEFT_EYE_OUTER, width, height)
        
        # Right eye
        right_iris = extractor.get_iris_center(landmarks, Landmarks.RIGHT_IRIS, width, height)
        right_center = extractor.get_eye_center(landmarks, Landmarks.RIGHT_EYE_INNER,
                                                 Landmarks.RIGHT_EYE_OUTER, width, height)
        right_width = extractor.get_eye_width(landmarks, Landmarks.RIGHT_EYE_INNER,
                                               Landmarks.RIGHT_EYE_OUTER, width, height)
        
        if left_width == 0 or right_width == 0:
            return 0.0
        
        left_gaze_y = (left_iris[1] - left_center[1]) / left_width
        right_gaze_y = (right_iris[1] - right_center[1]) / right_width
        
        return (left_gaze_y + right_gaze_y) / 2
    
    def calibrate(self, gaze_y, num_samples=30):
        """Calibrate baseline gaze position."""
        self.calibration_samples.append(gaze_y)
        if len(self.calibration_samples) >= num_samples:
            self.baseline = np.mean(self.calibration_samples)
            self.calibrated = True
            return True
        return False
    
    def reset_calibration(self):
        """Reset calibration to recalibrate."""
        self.calibrated = False
        self.calibration_samples = []
        self.baseline = 0.0
    
    def track(self, landmarks, width, height):
        """Track gaze direction."""
        raw_gaze = self.calculate_normalized_gaze(landmarks, width, height)
        
        if self.calibrated:
            raw_gaze -= self.baseline
        
        self.smoothed_gaze = self.alpha * raw_gaze + (1 - self.alpha) * self.smoothed_gaze
        
        if self.smoothed_gaze < self.up_threshold:
            direction = "UP"
        elif self.smoothed_gaze > self.down_threshold:
            direction = "DOWN"
        else:
            direction = "CENTER"
        
        return direction, raw_gaze, self.smoothed_gaze


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM CONTROLLER
# ═══════════════════════════════════════════════════════════════════════════════

class SystemController:
    """Controls system actions with cooldown timers."""
    
    def __init__(self, scroll_cooldown=0.08, screenshot_cooldown=2.0,
                 scroll_amount=5, screenshot_dir="screenshots"):
        self.scroll_cooldown = scroll_cooldown
        self.screenshot_cooldown = screenshot_cooldown
        self.scroll_amount = scroll_amount
        self.screenshot_dir = screenshot_dir
        
        self.last_scroll_time = 0
        self.last_screenshot_time = 0
        
        self.scroll_up_count = 0
        self.scroll_down_count = 0
        self.screenshot_count = 0
        
        os.makedirs(screenshot_dir, exist_ok=True)
        
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
    
    def scroll_up(self):
        """Scroll screen up with cooldown."""
        now = time.time()
        if now - self.last_scroll_time >= self.scroll_cooldown:
            pyautogui.scroll(self.scroll_amount)
            self.last_scroll_time = now
            self.scroll_up_count += 1
            return True
        return False
    
    def scroll_down(self):
        """Scroll screen down with cooldown."""
        now = time.time()
        if now - self.last_scroll_time >= self.scroll_cooldown:
            pyautogui.scroll(-self.scroll_amount)
            self.last_scroll_time = now
            self.scroll_down_count += 1
            return True
        return False
    
    def take_screenshot(self):
        """Capture screenshot with cooldown."""
        now = time.time()
        if now - self.last_screenshot_time >= self.screenshot_cooldown:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = os.path.join(self.screenshot_dir, f"screenshot_{timestamp}.png")
            pyautogui.screenshot(filepath)
            self.last_screenshot_time = now
            self.screenshot_count += 1
            return filepath
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# HUD RENDERER
# ═══════════════════════════════════════════════════════════════════════════════

class HUDRenderer:
    """Renders heads-up display overlay."""
    
    @staticmethod
    def draw(frame, state):
        """Draw complete HUD overlay."""
        h, w = frame.shape[:2]
        
        cv2.rectangle(frame, (10, 10), (300, 180), (20, 20, 20), -1)
        cv2.rectangle(frame, (10, 10), (300, 180), (80, 80, 80), 1)
        
        cv2.putText(frame, "Eye Motion Reader", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        action = state.get('action', 'IDLE')
        colors = {
            'IDLE': (100, 100, 100),
            'SCROLL_UP': (0, 255, 255),
            'SCROLL_DOWN': (255, 0, 255),
            'SCREENSHOT': (0, 0, 255),
            'PAUSED': (0, 165, 255),
            'CALIBRATING': (255, 255, 0)
        }
        color = colors.get(action, (255, 255, 255))
        cv2.putText(frame, f"Action: {action}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        
        cv2.putText(frame, f"Gaze Y: {state.get('gaze_y', 0):+.3f}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        cv2.putText(frame, f"EAR: {state.get('ear', 0):.3f}", (160, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        
        cv2.putText(frame, f"Scroll Up: {state.get('scroll_up', 0)}", (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(frame, f"Scroll Down: {state.get('scroll_down', 0)}", (20, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        cv2.putText(frame, f"Screenshots: {state.get('screenshots', 0)}", (20, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1)
        
        cal_text = "Calibrated" if state.get('calibrated') else "Calibrating..."
        cal_color = (0, 255, 0) if state.get('calibrated') else (0, 255, 255)
        cv2.putText(frame, cal_text, (170, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, cal_color, 1)
        
        if state.get('screenshot_flash'):
            cv2.rectangle(frame, (0, 0), (w, h), (255, 255, 255), 15)
        
        cv2.rectangle(frame, (0, h - 30), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, "Q: Quit | C: Recalibrate | P: Pause",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════════════════════

class EyeMotionReader:
    """Main application orchestrating all modules."""
    
    def __init__(self):
        print("╔" + "═" * 58 + "╗")
        print("║" + " " * 15 + "EYE MOTION READER v1.0.0" + " " * 18 + "║")
        print("╚" + "═" * 58 + "╝")
        
        print("\n🔧 Initializing modules...")
        self.webcam = WebcamCapture(Config.CAMERA_INDEX, 
                                     Config.CAMERA_WIDTH, 
                                     Config.CAMERA_HEIGHT)
        print("   ✅ Webcam")
        
        self.face_detector = FaceDetector()
        print("   ✅ Face Detection (MediaPipe Tasks)")
        
        self.blink_detector = BlinkDetector(Config.EAR_THRESHOLD,
                                             Config.BLINK_CONSEC_FRAMES)
        print("   ✅ Blink Detection (EAR)")
        
        self.gaze_tracker = GazeTracker(Config.GAZE_UP_THRESHOLD,
                                         Config.GAZE_DOWN_THRESHOLD,
                                         Config.GAZE_SMOOTHING_ALPHA)
        print("   ✅ Gaze Tracking")
        
        self.system_controller = SystemController(Config.SCROLL_COOLDOWN,
                                                   Config.SCREENSHOT_COOLDOWN,
                                                   Config.SCROLL_AMOUNT,
                                                   Config.SCREENSHOT_DIR)
        print("   ✅ System Controls")
        
        self.paused = False
        self.running = True
        
        print("\n📋 CONTROLS:")
        print("   👁️ Look UP    → Scroll Up")
        print("   👁️ Look DOWN  → Scroll Down")
        print("   😉 BLINK      → Screenshot")
        print("\n   Press 'C' to recalibrate")
        print("   Press 'P' to pause/resume")
        print("   Press 'Q' to quit\n")
    
    def run(self):
        """Main application loop."""
        print("⏳ Calibrating... Look straight at the screen.\n")
        
        while self.running:
            frame = self.webcam.read()
            if frame is None:
                break
            
            h, w = frame.shape[:2]
            state = {
                'action': 'IDLE',
                'gaze_y': 0.0,
                'ear': 0.0,
                'calibrated': self.gaze_tracker.calibrated,
                'scroll_up': self.system_controller.scroll_up_count,
                'scroll_down': self.system_controller.scroll_down_count,
                'screenshots': self.system_controller.screenshot_count,
                'screenshot_flash': False
            }
            
            landmarks = self.face_detector.detect(frame)
            
            if landmarks:
                if not self.gaze_tracker.calibrated:
                    raw_gaze = self.gaze_tracker.calculate_normalized_gaze(landmarks, w, h)
                    if self.gaze_tracker.calibrate(raw_gaze, Config.CALIBRATION_FRAMES):
                        print("✅ Calibration complete!")
                    state['action'] = 'CALIBRATING'
                
                elif not self.paused:
                    direction, raw, smoothed = self.gaze_tracker.track(landmarks, w, h)
                    state['gaze_y'] = smoothed
                    
                    if direction == "UP":
                        if self.system_controller.scroll_up():
                            state['action'] = 'SCROLL_UP'
                    elif direction == "DOWN":
                        if self.system_controller.scroll_down():
                            state['action'] = 'SCROLL_DOWN'
                    
                    blink, ear = self.blink_detector.detect(landmarks, w, h)
                    state['ear'] = ear
                    
                    if blink:
                        path = self.system_controller.take_screenshot()
                        if path:
                            state['action'] = 'SCREENSHOT'
                            state['screenshot_flash'] = True
                            print(f"📸 Screenshot: {path}")
                else:
                    state['action'] = 'PAUSED'
                
                state['scroll_up'] = self.system_controller.scroll_up_count
                state['scroll_down'] = self.system_controller.scroll_down_count
                state['screenshots'] = self.system_controller.screenshot_count
            
            else:
                cv2.putText(frame, "No face detected", (w//2 - 100, h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            HUDRenderer.draw(frame, state)
            
            cv2.imshow('Eye Motion Reader', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False
            elif key == ord('c'):
                self.gaze_tracker.reset_calibration()
                print("🔄 Recalibrating... Look straight at the screen.")
            elif key == ord('p'):
                self.paused = not self.paused
                print(f"{'⏸️ Paused' if self.paused else '▶️ Resumed'}")
        
        self.cleanup()
    
    def cleanup(self):
        """Release all resources."""
        print("\n" + "═" * 60)
        print("📊 SESSION STATISTICS")
        print("═" * 60)
        print(f"   Scroll Up Actions:   {self.system_controller.scroll_up_count}")
        print(f"   Scroll Down Actions: {self.system_controller.scroll_down_count}")
        print(f"   Screenshots Taken:   {self.system_controller.screenshot_count}")
        print("═" * 60)
        
        self.webcam.release()
        self.face_detector.close()
        cv2.destroyAllWindows()
        
        print("\n✅ Eye Motion Reader closed. Goodbye!\n")


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        app = EyeMotionReader()
        app.run()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise
