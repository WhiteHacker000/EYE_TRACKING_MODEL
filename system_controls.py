"""
System Control Integration Module
==================================
Integrates eye gestures with system actions using PyAutoGUI.
- Scroll up/down based on gaze direction
- Screenshot capture on blink
- Cooldown timers to prevent repeated triggers

Run: python system_controls.py
Press 'q' to quit.

SAFETY FEATURES:
- PyAutoGUI failsafe disabled (no corner abort)
- Cooldown timers prevent spam
- Pause between actions for stability
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import os
from collections import deque
from datetime import datetime


# ============================================================================
# PYAUTOGUI SAFETY CONFIGURATION
# ============================================================================

# Disable failsafe (moving mouse to corner won't abort)
# This is intentional for eye control since we can't use mouse
pyautogui.FAILSAFE = False

# Add small pause between PyAutoGUI calls (prevents system overload)
pyautogui.PAUSE = 0.01

# Get screen dimensions
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()


# ============================================================================
# COOLDOWN TIMER CLASS
# ============================================================================

class CooldownTimer:
    """
    Manages cooldown periods for actions to prevent repeated triggers.
    
    Why cooldowns are essential:
    1. Prevents scroll spam (multiple scrolls per second)
    2. Prevents duplicate screenshots from single blink
    3. Reduces system load
    4. Improves user experience (controlled, predictable behavior)
    """
    
    def __init__(self, cooldown_seconds):
        """
        Initialize cooldown timer.
        
        Args:
            cooldown_seconds: Minimum time between action triggers
        """
        self.cooldown = cooldown_seconds
        self.last_trigger_time = 0
    
    def can_trigger(self):
        """Check if cooldown period has elapsed."""
        current_time = time.time()
        return (current_time - self.last_trigger_time) >= self.cooldown
    
    def trigger(self):
        """Mark action as triggered, starting new cooldown period."""
        self.last_trigger_time = time.time()
    
    def remaining(self):
        """Get remaining cooldown time in seconds."""
        elapsed = time.time() - self.last_trigger_time
        remaining = self.cooldown - elapsed
        return max(0, remaining)


# ============================================================================
# SYSTEM ACTIONS
# ============================================================================

class SystemController:
    """
    Controls system actions (scroll, screenshot) with safety measures.
    """
    
    def __init__(self,
                 scroll_cooldown=0.1,      # 100ms between scrolls
                 screenshot_cooldown=2.0,  # 2 seconds between screenshots
                 scroll_amount=3,          # Lines to scroll per trigger
                 screenshot_dir="screenshots"):
        """
        Initialize system controller.
        
        COOLDOWN RECOMMENDATIONS:
        -------------------------
        Scroll: 0.05-0.2s (fast response needed for smooth scrolling)
        Screenshot: 1.0-3.0s (blinks can happen quickly, prevent duplicates)
        
        Args:
            scroll_cooldown: Seconds between scroll actions
            screenshot_cooldown: Seconds between screenshots
            scroll_amount: Number of scroll "clicks" per action
            screenshot_dir: Directory to save screenshots
        """
        # Cooldown timers
        self.scroll_up_timer = CooldownTimer(scroll_cooldown)
        self.scroll_down_timer = CooldownTimer(scroll_cooldown)
        self.screenshot_timer = CooldownTimer(screenshot_cooldown)
        
        # Configuration
        self.scroll_amount = scroll_amount
        self.screenshot_dir = screenshot_dir
        
        # Statistics
        self.scroll_up_count = 0
        self.scroll_down_count = 0
        self.screenshot_count = 0
        
        # Create screenshot directory
        if not os.path.exists(screenshot_dir):
            os.makedirs(screenshot_dir)
            print(f"📁 Created screenshot directory: {screenshot_dir}")
    
    def scroll_up(self):
        """
        Scroll screen upward (content moves down).
        
        PyAutoGUI scroll:
        - Positive value = scroll up (content moves down)
        - Negative value = scroll down (content moves up)
        """
        if self.scroll_up_timer.can_trigger():
            pyautogui.scroll(self.scroll_amount)
            self.scroll_up_timer.trigger()
            self.scroll_up_count += 1
            return True
        return False
    
    def scroll_down(self):
        """Scroll screen downward (content moves up)."""
        if self.scroll_down_timer.can_trigger():
            pyautogui.scroll(-self.scroll_amount)
            self.scroll_down_timer.trigger()
            self.scroll_down_count += 1
            return True
        return False
    
    def take_screenshot(self):
        """
        Capture and save screenshot.
        
        Returns:
            str: Path to saved screenshot, or None if cooldown active
        """
        if self.screenshot_timer.can_trigger():
            # Generate unique filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.png"
            filepath = os.path.join(self.screenshot_dir, filename)
            
            # Capture screenshot
            screenshot = pyautogui.screenshot()
            screenshot.save(filepath)
            
            self.screenshot_timer.trigger()
            self.screenshot_count += 1
            
            print(f"📸 Screenshot saved: {filepath}")
            return filepath
        return None
    
    def get_stats(self):
        """Get action statistics."""
        return {
            'scroll_up': self.scroll_up_count,
            'scroll_down': self.scroll_down_count,
            'screenshots': self.screenshot_count
        }


# ============================================================================
# LANDMARK INDICES
# ============================================================================

LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE_INNER, LEFT_EYE_OUTER = 263, 362
RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 133, 33

# EAR landmarks for blink detection
RIGHT_EYE_EAR = {'P1': 33, 'P2': 160, 'P3': 158, 'P4': 133, 'P5': 153, 'P6': 144}
LEFT_EYE_EAR = {'P1': 362, 'P2': 385, 'P3': 387, 'P4': 263, 'P5': 373, 'P6': 380}


# ============================================================================
# DETECTION FUNCTIONS
# ============================================================================

def get_pixel(landmark, w, h):
    """Convert normalized landmark to pixels."""
    return np.array([landmark.x * w, landmark.y * h])


def calculate_ear(landmarks, eye_points, w, h):
    """Calculate Eye Aspect Ratio for blink detection."""
    def pt(key):
        return get_pixel(landmarks[eye_points[key]], w, h)
    
    vertical_1 = np.linalg.norm(pt('P2') - pt('P6'))
    vertical_2 = np.linalg.norm(pt('P3') - pt('P5'))
    horizontal = np.linalg.norm(pt('P1') - pt('P4'))
    
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def calculate_gaze_y(landmarks, w, h):
    """Calculate normalized vertical gaze position."""
    # Iris centers
    left_iris = np.mean([get_pixel(landmarks[i], w, h) for i in LEFT_IRIS], axis=0)
    right_iris = np.mean([get_pixel(landmarks[i], w, h) for i in RIGHT_IRIS], axis=0)
    
    # Eye centers (reference)
    left_center = (get_pixel(landmarks[LEFT_EYE_INNER], w, h) + 
                   get_pixel(landmarks[LEFT_EYE_OUTER], w, h)) / 2
    right_center = (get_pixel(landmarks[RIGHT_EYE_INNER], w, h) + 
                    get_pixel(landmarks[RIGHT_EYE_OUTER], w, h)) / 2
    
    # Eye widths for normalization
    left_width = np.linalg.norm(get_pixel(landmarks[LEFT_EYE_INNER], w, h) - 
                                 get_pixel(landmarks[LEFT_EYE_OUTER], w, h))
    right_width = np.linalg.norm(get_pixel(landmarks[RIGHT_EYE_INNER], w, h) - 
                                  get_pixel(landmarks[RIGHT_EYE_OUTER], w, h))
    
    if left_width == 0 or right_width == 0:
        return 0.0
        
    # Normalized relative gaze
    left_gaze_y = (left_iris[1] - left_center[1]) / left_width
    right_gaze_y = (right_iris[1] - right_center[1]) / right_width
    
    return (left_gaze_y + right_gaze_y) / 2


# ============================================================================
# INTEGRATED EYE CONTROLLER
# ============================================================================

class EyeController:
    """
    Complete eye control system integrating gaze and blink detection.
    """
    
    def __init__(self):
        # System controller
        self.system = SystemController(
            scroll_cooldown=0.08,      # Fast scrolling
            screenshot_cooldown=2.0,   # Prevent accidental duplicates
            scroll_amount=5
        )
        
        # Gaze detection
        self.gaze_history = deque(maxlen=5)
        self.gaze_threshold_up = -0.08
        self.gaze_threshold_down = 0.08
        self.ema_alpha = 0.4
        self.smoothed_gaze = 0.0
        
        # Blink detection
        self.ear_threshold = 0.20
        self.blink_frames = 0
        self.blink_consec_frames = 2
        
        # State
        self.current_action = "IDLE"
        self.last_action_time = 0
    
    def process(self, landmarks, w, h):
        """
        Process landmarks and trigger appropriate system actions.
        
        Returns:
            dict: Current state and action information
        """
        result = {
            'action': 'IDLE',
            'gaze_y': 0.0,
            'ear': 0.0,
            'scroll_triggered': False,
            'screenshot_triggered': False
        }
        
        # === GAZE DETECTION ===
        raw_gaze = calculate_gaze_y(landmarks, w, h)
        self.smoothed_gaze = self.ema_alpha * raw_gaze + (1 - self.ema_alpha) * self.smoothed_gaze
        result['gaze_y'] = self.smoothed_gaze
        
        # Gaze direction and scrolling
        if self.smoothed_gaze < self.gaze_threshold_up:
            if self.system.scroll_up():
                result['action'] = 'SCROLL_UP'
                result['scroll_triggered'] = True
        elif self.smoothed_gaze > self.gaze_threshold_down:
            if self.system.scroll_down():
                result['action'] = 'SCROLL_DOWN'
                result['scroll_triggered'] = True
        
        # === BLINK DETECTION ===
        left_ear = calculate_ear(landmarks, LEFT_EYE_EAR, w, h)
        right_ear = calculate_ear(landmarks, RIGHT_EYE_EAR, w, h)
        avg_ear = (left_ear + right_ear) / 2
        result['ear'] = avg_ear
        
        if avg_ear < self.ear_threshold:
            self.blink_frames += 1
            if self.blink_frames >= self.blink_consec_frames:
                filepath = self.system.take_screenshot()
                if filepath:
                    result['action'] = 'SCREENSHOT'
                    result['screenshot_triggered'] = True
                    result['screenshot_path'] = filepath
                self.blink_frames = 0
        else:
            self.blink_frames = 0
        
        self.current_action = result['action']
        return result


# ============================================================================
# VISUALIZATION
# ============================================================================

def draw_hud(frame, result, controller):
    """Draw heads-up display with status information."""
    h, w = frame.shape[:2]
    
    # Status panel
    cv2.rectangle(frame, (10, 10), (320, 200), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (320, 200), (100, 100, 100), 1)
    
    # Action indicator
    action_colors = {
        'IDLE': (100, 100, 100),
        'SCROLL_UP': (0, 255, 255),
        'SCROLL_DOWN': (255, 0, 255),
        'SCREENSHOT': (0, 0, 255)
    }
    action = result['action']
    color = action_colors.get(action, (255, 255, 255))
    
    cv2.putText(frame, f"Action: {action}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # Metrics
    cv2.putText(frame, f"Gaze Y: {result['gaze_y']:+.3f}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"EAR: {result['ear']:.3f}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Statistics
    stats = controller.system.get_stats()
    cv2.putText(frame, f"Scrolls Up: {stats['scroll_up']}", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(frame, f"Scrolls Down: {stats['scroll_down']}", (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    cv2.putText(frame, f"Screenshots: {stats['screenshots']}", (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)
    
    # Flash on screenshot
    if result.get('screenshot_triggered'):
        cv2.rectangle(frame, (0, 0), (w, h), (255, 255, 255), 15)
    
    # Instructions
    cv2.putText(frame, "Look UP to scroll up | Look DOWN to scroll down | BLINK for screenshot",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    print("=" * 60)
    print("Eye Motion Reader - System Control Integration")
    print("=" * 60)
    print("\n🎮 CONTROLS:")
    print("   👁️ Look UP    → Scroll Up")
    print("   👁️ Look DOWN  → Scroll Down")
    print("   😉 BLINK      → Screenshot")
    print("\n   Press 'q' to quit\n")
    
    # Initialize MediaPipe
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    # Initialize controller
    controller = EyeController()
    
    print("✅ System ready!")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            result = controller.process(landmarks, w, h)
            draw_hud(frame, result, controller)
        else:
            cv2.putText(frame, "No face detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Eye Motion Reader - System Controls', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Print final stats
    stats = controller.system.get_stats()
    print(f"\n📊 Session Statistics:")
    print(f"   Scrolls Up:   {stats['scroll_up']}")
    print(f"   Scrolls Down: {stats['scroll_down']}")
    print(f"   Screenshots:  {stats['screenshots']}")
    
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
