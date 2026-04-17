"""
Blink Detection Module - Eye Aspect Ratio (EAR)
================================================
This module implements blink detection using the Eye Aspect Ratio algorithm.
It includes frame-counter logic to prevent false positives.

Run: python blink_detection.py
Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque


# ============================================================================
# MATHEMATICAL EXPLANATION: Eye Aspect Ratio (EAR)
# ============================================================================
"""
EYE ASPECT RATIO (EAR) - Soukupová & Čech, 2016

The EAR measures how "open" an eye is by computing the ratio of 
vertical eye landmarks to horizontal eye landmarks.

FORMULA:
                    ||P2 - P6|| + ||P3 - P5||
            EAR = ─────────────────────────────
                        2 * ||P1 - P4||

Where:
    P1 = Outer corner (lateral canthus)
    P2 = Upper outer eyelid
    P3 = Upper inner eyelid  
    P4 = Inner corner (medial canthus)
    P5 = Lower inner eyelid
    P6 = Lower outer eyelid

Visual representation:
                P2    P3
                 ●────●
                /      \
    P1 ●───────         ───────● P4
                \      /
                 ●────●
                P6    P5

INTERPRETATION:
    - Open eye:   EAR ≈ 0.25 - 0.35
    - Closed eye: EAR ≈ 0.05 - 0.15
    - Blink:      EAR drops below threshold for 1-3 frames

WHY EAR WORKS:
    - Horizontal distance (P1-P4) stays constant during blink
    - Vertical distances (P2-P6, P3-P5) decrease dramatically
    - Ratio normalizes for different face sizes/distances
"""


# ============================================================================
# LANDMARK INDICES FOR EAR CALCULATION
# ============================================================================

# Right eye landmarks (6 key points for EAR)
RIGHT_EYE_EAR_POINTS = {
    'P1': 33,   # Outer corner
    'P2': 160,  # Upper outer
    'P3': 158,  # Upper inner
    'P4': 133,  # Inner corner
    'P5': 153,  # Lower inner
    'P6': 144,  # Lower outer
}

# Left eye landmarks (6 key points for EAR)
LEFT_EYE_EAR_POINTS = {
    'P1': 362,  # Outer corner
    'P2': 385,  # Upper outer
    'P3': 387,  # Upper inner
    'P4': 263,  # Inner corner
    'P5': 373,  # Lower inner
    'P6': 380,  # Lower outer
}


# ============================================================================
# EAR CALCULATION FUNCTIONS
# ============================================================================

def euclidean_distance(point1, point2):
    """
    Calculate Euclidean distance between two 2D points.
    
    Args:
        point1: numpy array [x, y]
        point2: numpy array [x, y]
        
    Returns:
        float: Distance between points
    """
    return np.linalg.norm(point1 - point2)


def calculate_ear(landmarks, eye_points, frame_width, frame_height):
    """
    Calculate Eye Aspect Ratio for one eye.
    
    Args:
        landmarks: MediaPipe face landmarks
        eye_points: Dictionary with P1-P6 landmark indices
        frame_width: Video frame width
        frame_height: Video frame height
        
    Returns:
        float: EAR value (typically 0.0 - 0.4)
    """
    # Extract coordinates and convert to numpy arrays
    def get_point(key):
        idx = eye_points[key]
        lm = landmarks[idx]
        return np.array([lm.x * frame_width, lm.y * frame_height])
    
    P1 = get_point('P1')  # Outer corner
    P2 = get_point('P2')  # Upper outer
    P3 = get_point('P3')  # Upper inner
    P4 = get_point('P4')  # Inner corner
    P5 = get_point('P5')  # Lower inner
    P6 = get_point('P6')  # Lower outer
    
    # Calculate vertical distances
    vertical_1 = euclidean_distance(P2, P6)  # Upper-lower outer
    vertical_2 = euclidean_distance(P3, P5)  # Upper-lower inner
    
    # Calculate horizontal distance
    horizontal = euclidean_distance(P1, P4)  # Corner to corner
    
    # Avoid division by zero
    if horizontal == 0:
        return 0.0
    
    # Calculate EAR
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    
    return ear


def calculate_average_ear(landmarks, frame_width, frame_height):
    """
    Calculate average EAR for both eyes.
    
    Using average helps handle cases where one eye might be
    partially occluded or have slightly different measurements.
    
    Returns:
        float: Average EAR of both eyes
    """
    right_ear = calculate_ear(landmarks, RIGHT_EYE_EAR_POINTS, frame_width, frame_height)
    left_ear = calculate_ear(landmarks, LEFT_EYE_EAR_POINTS, frame_width, frame_height)
    
    return (right_ear + left_ear) / 2.0


# ============================================================================
# BLINK DETECTION CLASS (with false positive prevention)
# ============================================================================

class BlinkDetector:
    """
    Robust blink detector using EAR with temporal filtering.
    
    FALSE POSITIVE PREVENTION:
    1. Frame Counter: Requires EAR to be below threshold for 
       consecutive frames (prevents noise spikes)
    2. Cooldown Period: Prevents multiple detections from single blink
    3. EAR History: Smooths values using moving average
    """
    
    def __init__(self, 
                 ear_threshold=0.21,      # EAR below this = eye closing
                 consec_frames=2,         # Frames below threshold to confirm blink
                 cooldown_frames=10,      # Frames to wait after blink detection
                 history_size=5):         # Frames for moving average
        """
        Initialize blink detector.
        
        Args:
            ear_threshold: EAR value below which eye is considered closing
            consec_frames: Minimum consecutive frames below threshold for blink
            cooldown_frames: Frames to skip after detecting a blink
            history_size: Number of frames for EAR smoothing
        """
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.cooldown_frames = cooldown_frames
        
        # State variables
        self.frame_counter = 0      # Counts frames below threshold
        self.blink_count = 0        # Total blinks detected
        self.cooldown_counter = 0   # Countdown after blink
        
        # EAR history for smoothing (moving average filter)
        self.ear_history = deque(maxlen=history_size)
    
    def get_smoothed_ear(self, current_ear):
        """
        Apply moving average to reduce noise.
        
        Args:
            current_ear: Raw EAR value
            
        Returns:
            float: Smoothed EAR value
        """
        self.ear_history.append(current_ear)
        return np.mean(self.ear_history)
    
    def detect(self, landmarks, frame_width, frame_height):
        """
        Detect if a blink occurred in the current frame.
        
        Args:
            landmarks: MediaPipe face landmarks
            frame_width: Video frame width
            frame_height: Video frame height
            
        Returns:
            tuple: (blink_detected: bool, current_ear: float, state: str)
        """
        # Calculate EAR
        raw_ear = calculate_average_ear(landmarks, frame_width, frame_height)
        smoothed_ear = self.get_smoothed_ear(raw_ear)
        
        blink_detected = False
        state = "OPEN"
        
        # Check if in cooldown period
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            state = "COOLDOWN"
            return (False, smoothed_ear, state)
        
        # Check if eye is closing (EAR below threshold)
        if smoothed_ear < self.ear_threshold:
            self.frame_counter += 1
            state = "CLOSING"
            
            # Check if enough consecutive frames for confirmed blink
            if self.frame_counter >= self.consec_frames:
                blink_detected = True
                self.blink_count += 1
                self.frame_counter = 0
                self.cooldown_counter = self.cooldown_frames
                state = "BLINK!"
        else:
            # Eye is open - reset counter
            self.frame_counter = 0
            state = "OPEN"
        
        return (blink_detected, smoothed_ear, state)


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def draw_ear_visualization(frame, ear, state, blink_count):
    """Draw EAR value and blink status on frame."""
    # Background rectangle
    cv2.rectangle(frame, (10, 10), (300, 120), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (300, 120), (255, 255, 255), 1)
    
    # EAR value with color coding
    if ear < 0.21:
        ear_color = (0, 0, 255)  # Red when closing
    else:
        ear_color = (0, 255, 0)  # Green when open
    
    cv2.putText(frame, f"EAR: {ear:.3f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2)
    
    # State indicator
    state_colors = {
        "OPEN": (0, 255, 0),
        "CLOSING": (0, 255, 255),
        "BLINK!": (0, 0, 255),
        "COOLDOWN": (255, 165, 0)
    }
    cv2.putText(frame, f"State: {state}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_colors.get(state, (255,255,255)), 2)
    
    # Blink counter
    cv2.putText(frame, f"Blinks: {blink_count}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # EAR bar visualization
    bar_width = int((ear / 0.4) * 200)  # Scale EAR to bar width
    bar_width = max(0, min(bar_width, 200))  # Clamp to 0-200
    cv2.rectangle(frame, (320, 30), (520, 50), (100, 100, 100), -1)
    cv2.rectangle(frame, (320, 30), (320 + bar_width, 50), ear_color, -1)
    cv2.putText(frame, "EAR", (530, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)


def draw_eye_points(frame, landmarks, eye_points, frame_width, frame_height, color):
    """Draw the 6 EAR landmark points on an eye."""
    for key, idx in eye_points.items():
        lm = landmarks[idx]
        x = int(lm.x * frame_width)
        y = int(lm.y * frame_height)
        cv2.circle(frame, (x, y), 3, color, -1)
        cv2.putText(frame, key, (x + 5, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    print("=" * 50)
    print("Blink Detection - Eye Aspect Ratio (EAR)")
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
    
    # Initialize blink detector
    blink_detector = BlinkDetector(
        ear_threshold=0.21,      # Adjust based on your eyes
        consec_frames=2,         # 2 frames = ~66ms at 30fps
        cooldown_frames=10,      # Prevent double-counting
        history_size=5           # Smooth over 5 frames
    )
    
    print("✅ Blink detector initialized")
    print("   EAR Threshold: 0.21")
    print("   Required frames: 2")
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
            
            # Detect blink
            blink, ear, state = blink_detector.detect(landmarks, w, h)
            
            # Draw visualization
            draw_ear_visualization(frame, ear, state, blink_detector.blink_count)
            draw_eye_points(frame, landmarks, RIGHT_EYE_EAR_POINTS, w, h, (0, 255, 0))
            draw_eye_points(frame, landmarks, LEFT_EYE_EAR_POINTS, w, h, (0, 255, 0))
            
            # Flash screen on blink
            if blink:
                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
                print(f"👁️ BLINK detected! Total: {blink_detector.blink_count}")
        else:
            cv2.putText(frame, "No face detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Blink Detection - EAR', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    print(f"\n✅ Session ended. Total blinks: {blink_detector.blink_count}")
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
