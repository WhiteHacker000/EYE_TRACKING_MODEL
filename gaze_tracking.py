"""
Eye Motion Detection Module - Gaze Direction Tracking
======================================================
This module tracks vertical eye movement (gaze direction) while
compensating for head movement using stabilization techniques.

Run: python gaze_tracking.py
Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque


# ============================================================================
# LANDMARK INDICES
# ============================================================================

# Iris landmarks for gaze tracking
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Eye corners for reference frame (stable points)
LEFT_EYE_INNER = 263
LEFT_EYE_OUTER = 362
RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33

# Head reference points for stabilization
NOSE_TIP = 1
FOREHEAD = 10
CHIN = 152


# ============================================================================
# COORDINATE EXTRACTION
# ============================================================================

def get_landmark_pixels(landmark, width, height):
    """Convert normalized landmark to pixel coordinates."""
    return np.array([landmark.x * width, landmark.y * height])


def calculate_iris_center(landmarks, iris_indices, width, height):
    """
    Calculate the center point of an iris from its 4 cardinal landmarks.
    
    The iris center is calculated as the mean of 4 points:
    - Right point, Top point, Left point, Bottom point
    
    Returns:
        numpy array: [x, y] center coordinates in pixels
    """
    points = [get_landmark_pixels(landmarks[i], width, height) for i in iris_indices]
    return np.mean(points, axis=0)


def calculate_eye_center(landmarks, inner_idx, outer_idx, width, height):
    """
    Calculate the geometric center of an eye socket.
    
    Uses inner and outer corners as stable reference points.
    This center remains constant regardless of where the iris is looking.
    
    Returns:
        numpy array: [x, y] eye socket center in pixels
    """
    inner = get_landmark_pixels(landmarks[inner_idx], width, height)
    outer = get_landmark_pixels(landmarks[outer_idx], width, height)
    return (inner + outer) / 2


# ============================================================================
# HEAD STABILIZATION
# ============================================================================
"""
PROBLEM: When the user moves their head up/down, the iris position 
changes in screen coordinates even though gaze direction is the same.

SOLUTION: Use RELATIVE iris position within the eye socket, not absolute
screen position. This normalizes for head movement.

TECHNIQUE: Calculate iris position relative to eye corners:
    - Eye socket center = midpoint of inner/outer corners
    - Relative gaze = iris_center - eye_socket_center
    - Normalized = relative_gaze / eye_width (for scale invariance)
"""


def calculate_normalized_gaze(landmarks, width, height):
    """
    Calculate head-stabilized gaze position.
    
    This function computes where the iris is looking RELATIVE to the eye,
    not absolute screen position. This eliminates head movement artifacts.
    
    Returns:
        tuple: (gaze_x, gaze_y) normalized values
               gaze_y < 0: looking up
               gaze_y > 0: looking down
               gaze_x < 0: looking left  
               gaze_x > 0: looking right
    """
    # Left eye calculations
    left_iris = calculate_iris_center(landmarks, LEFT_IRIS, width, height)
    left_eye_center = calculate_eye_center(landmarks, LEFT_EYE_INNER, LEFT_EYE_OUTER, width, height)
    left_inner = get_landmark_pixels(landmarks[LEFT_EYE_INNER], width, height)
    left_outer = get_landmark_pixels(landmarks[LEFT_EYE_OUTER], width, height)
    left_eye_width = np.linalg.norm(left_inner - left_outer)
    
    # Right eye calculations
    right_iris = calculate_iris_center(landmarks, RIGHT_IRIS, width, height)
    right_eye_center = calculate_eye_center(landmarks, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, width, height)
    right_inner = get_landmark_pixels(landmarks[RIGHT_EYE_INNER], width, height)
    right_outer = get_landmark_pixels(landmarks[RIGHT_EYE_OUTER], width, height)
    right_eye_width = np.linalg.norm(right_inner - right_outer)
    
    if left_eye_width == 0 or right_eye_width == 0:
        return 0.0, 0.0
        
    # Calculate relative gaze for each eye
    left_relative = (left_iris - left_eye_center) / left_eye_width
    right_relative = (right_iris - right_eye_center) / right_eye_width
    
    # Average both eyes for stability
    avg_gaze = (left_relative + right_relative) / 2
    
    return avg_gaze[0], avg_gaze[1]  # (gaze_x, gaze_y)


# ============================================================================
# SMOOTHING TECHNIQUES
# ============================================================================
"""
SMOOTHING EXPLAINED:

1. MOVING AVERAGE (Simple)
   - Average last N frames
   - Pros: Simple, effective for steady gaze
   - Cons: Introduces latency of N/2 frames

2. EXPONENTIAL MOVING AVERAGE (EMA)
   - New = α * current + (1-α) * previous
   - α (alpha) controls smoothing: 
     - High α (0.8): Responsive but noisy
     - Low α (0.2): Smooth but laggy
   - Pros: Less memory, tunable responsiveness

3. KALMAN FILTER (Advanced)
   - Predicts next position based on velocity
   - Adapts to noise and sudden changes
   - Pros: Best accuracy, handles motion
   - Cons: More complex implementation
"""


class GazeTracker:
    """
    Tracks vertical eye gaze with smoothing and motion detection.
    """
    
    def __init__(self, 
                 ema_alpha=0.3,           # Smoothing factor (0-1)
                 up_threshold=-0.12,      # Normalized gaze for "looking up"
                 down_threshold=0.12,     # Normalized gaze for "looking down"
                 history_size=10):        # Frames for analysis
        """
        Initialize gaze tracker.
        
        THRESHOLD EXPLANATION:
        ----------------------
        - Normalized gaze typically ranges from -0.3 to +0.3
        - Values around 0 = looking straight ahead
        - Threshold of ±0.12 = ~40% of max range (comfortable movement)
        - Too small threshold = false positives
        - Too large threshold = hard to trigger
        
        Args:
            ema_alpha: Smoothing factor (higher = more responsive)
            up_threshold: Gaze y-value below this = looking up
            down_threshold: Gaze y-value above this = looking down
            history_size: Number of frames for trend analysis
        """
        self.ema_alpha = ema_alpha
        self.up_threshold = up_threshold
        self.down_threshold = down_threshold
        
        # State
        self.smoothed_gaze_y = 0.0
        self.gaze_history = deque(maxlen=history_size)
        self.direction = "CENTER"
        
        # Calibration baseline
        self.baseline_y = 0.0
        self.calibrated = False
        self.calibration_samples = []
    
    def calibrate(self, gaze_y, num_samples=30):
        """
        Calibrate baseline gaze position.
        
        User should look straight ahead during calibration.
        This establishes the "neutral" gaze position.
        """
        self.calibration_samples.append(gaze_y)
        
        if len(self.calibration_samples) >= num_samples:
            self.baseline_y = np.mean(self.calibration_samples)
            self.calibrated = True
            return True
        return False
    
    def apply_ema(self, new_value):
        """
        Apply Exponential Moving Average smoothing.
        
        Formula: smoothed = α * new + (1-α) * previous
        
        Why EMA?
        - Reduces jitter from landmark detection noise
        - Preserves responsiveness better than simple average
        - Minimal memory footprint (only stores previous value)
        """
        self.smoothed_gaze_y = (self.ema_alpha * new_value + 
                                (1 - self.ema_alpha) * self.smoothed_gaze_y)
        return self.smoothed_gaze_y
    
    def detect_motion(self, landmarks, width, height):
        """
        Detect vertical eye motion direction.
        
        Returns:
            tuple: (direction, gaze_y, smoothed_y)
                   direction: "UP", "DOWN", or "CENTER"
        """
        # Get normalized gaze
        gaze_x, gaze_y = calculate_normalized_gaze(landmarks, width, height)
        
        # Apply calibration offset
        if self.calibrated:
            gaze_y -= self.baseline_y
        
        # Apply smoothing
        smoothed = self.apply_ema(gaze_y)
        
        # Store in history
        self.gaze_history.append(smoothed)
        
        # Determine direction
        if smoothed < self.up_threshold:
            self.direction = "UP"
        elif smoothed > self.down_threshold:
            self.direction = "DOWN"
        else:
            self.direction = "CENTER"
        
        return self.direction, gaze_y, smoothed
    
    def get_trend(self):
        """
        Analyze gaze trend over history window.
        
        Returns velocity (rate of change) of gaze.
        Positive = moving down, Negative = moving up
        """
        if len(self.gaze_history) < 3:
            return 0.0
        
        history = list(self.gaze_history)
        return history[-1] - history[0]  # Simple velocity


# ============================================================================
# VISUALIZATION
# ============================================================================

def draw_gaze_visualization(frame, direction, raw_y, smoothed_y, tracker):
    """Draw gaze tracking overlay."""
    h, w = frame.shape[:2]
    
    # Background panel
    cv2.rectangle(frame, (10, 10), (350, 180), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (350, 180), (255, 255, 255), 1)
    
    # Direction indicator with color
    colors = {
        "UP": (0, 255, 255),     # Yellow
        "DOWN": (255, 0, 255),   # Magenta
        "CENTER": (0, 255, 0)    # Green
    }
    color = colors.get(direction, (255, 255, 255))
    
    cv2.putText(frame, f"Direction: {direction}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # Gaze values
    cv2.putText(frame, f"Raw Gaze Y: {raw_y:+.3f}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"Smoothed Y: {smoothed_y:+.3f}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Threshold visualization
    cv2.putText(frame, f"Up threshold: {tracker.up_threshold}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(frame, f"Down threshold: {tracker.down_threshold}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    # Calibration status
    cal_text = "✓ Calibrated" if tracker.calibrated else "⊙ Calibrating..."
    cal_color = (0, 255, 0) if tracker.calibrated else (0, 255, 255)
    cv2.putText(frame, cal_text, (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, cal_color, 1)
    
    # Vertical gaze meter (right side)
    meter_x = w - 60
    meter_top = 50
    meter_bottom = h - 50
    meter_height = meter_bottom - meter_top
    
    # Draw meter background
    cv2.rectangle(frame, (meter_x, meter_top), (meter_x + 40, meter_bottom), (50, 50, 50), -1)
    
    # Draw threshold lines
    up_line = int(meter_top + meter_height * (0.5 + tracker.up_threshold))
    down_line = int(meter_top + meter_height * (0.5 + tracker.down_threshold))
    cv2.line(frame, (meter_x, up_line), (meter_x + 40, up_line), (0, 255, 255), 2)
    cv2.line(frame, (meter_x, down_line), (meter_x + 40, down_line), (255, 0, 255), 2)
    
    # Draw current gaze position
    gaze_pos = int(meter_top + meter_height * (0.5 + smoothed_y))
    gaze_pos = max(meter_top, min(meter_bottom, gaze_pos))
    cv2.circle(frame, (meter_x + 20, gaze_pos), 8, color, -1)
    
    # Labels
    cv2.putText(frame, "UP", (meter_x + 5, meter_top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    cv2.putText(frame, "DOWN", (meter_x - 5, meter_bottom + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)


def draw_gaze_arrows(frame, direction, width, height):
    """Draw directional arrows on frame."""
    center_x = width // 2
    
    if direction == "UP":
        # Draw up arrow
        cv2.arrowedLine(frame, (center_x, 200), (center_x, 80), 
                        (0, 255, 255), 5, tipLength=0.3)
    elif direction == "DOWN":
        # Draw down arrow
        cv2.arrowedLine(frame, (center_x, height - 200), (center_x, height - 80), 
                        (255, 0, 255), 5, tipLength=0.3)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    print("=" * 50)
    print("Eye Motion Detection - Gaze Tracking")
    print("=" * 50)
    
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
    
    # Initialize gaze tracker
    tracker = GazeTracker(
        ema_alpha=0.3,           # Moderate smoothing
        up_threshold=-0.10,      # Adjust for sensitivity
        down_threshold=0.10,
        history_size=10
    )
    
    print("✅ Gaze tracker initialized")
    print("\n📋 CALIBRATION:")
    print("   Look straight ahead for 1 second...")
    print("   Press 'q' to quit\n")
    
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
            
            # Calibration phase
            if not tracker.calibrated:
                _, raw_y = calculate_normalized_gaze(landmarks, w, h)
                if tracker.calibrate(raw_y):
                    print(f"✅ Calibration complete! Baseline: {tracker.baseline_y:.3f}")
            
            # Motion detection
            direction, raw_y, smoothed = tracker.detect_motion(landmarks, w, h)
            
            # Visualization
            draw_gaze_visualization(frame, direction, raw_y, smoothed, tracker)
            draw_gaze_arrows(frame, direction, w, h)
            
        else:
            cv2.putText(frame, "No face detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Eye Motion Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
