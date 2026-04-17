"""
Eye Tracking Module - Landmark Extraction
==========================================
This module extracts and visualizes eye landmarks from MediaPipe Face Mesh.
It provides the foundation for gaze tracking and blink detection.

Run: python eye_tracking_module.py
Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np


# ============================================================================
# EYE LANDMARK INDICES - MediaPipe Face Mesh
# ============================================================================
"""
MediaPipe Face Mesh provides 478 landmarks. The eye-related landmarks are:

WHY THESE SPECIFIC LANDMARKS?
-----------------------------
1. Eye Contour Points: Define the visible boundary of each eye
   - Used for: Blink detection (measuring eye openness)
   - Chosen because: They trace the eyelid edges precisely

2. Iris Landmarks: Center and 4 cardinal points of each iris
   - Used for: Gaze direction tracking
   - Chosen because: Iris position relative to eye corners indicates gaze

3. Eye Corner Points: Inner (medial) and outer (lateral) corners
   - Used for: Reference frame for iris position
   - Chosen because: They remain stable regardless of gaze direction

LANDMARK INDEX MAP:
-------------------
"""

# Right Eye (from viewer's perspective - actually person's left eye)
RIGHT_EYE_CONTOUR = [
    33,   # Outer corner (lateral canthus)
    7,    # Lower outer
    163,  # Lower middle-outer  
    144,  # Lower middle
    145,  # Lower middle
    153,  # Lower middle-inner
    154,  # Lower inner
    155,  # Lower inner corner
    133,  # Inner corner (medial canthus)
    173,  # Upper inner
    157,  # Upper inner
    158,  # Upper middle
    159,  # Upper middle (top of eye)
    160,  # Upper middle
    161,  # Upper outer
    246   # Upper outer corner
]

# Left Eye (from viewer's perspective - actually person's right eye)
LEFT_EYE_CONTOUR = [
    362,  # Outer corner (lateral canthus)
    382,  # Lower outer
    381,  # Lower middle-outer
    380,  # Lower middle
    374,  # Lower middle
    373,  # Lower middle-inner
    390,  # Lower inner
    249,  # Lower inner corner
    263,  # Inner corner (medial canthus)
    466,  # Upper inner
    388,  # Upper inner
    387,  # Upper middle
    386,  # Upper middle (top of eye)
    385,  # Upper middle
    384,  # Upper outer
    398   # Upper outer corner
]

# Iris Landmarks (only available when refine_landmarks=True)
# These are the 10 additional landmarks (468-477) added for iris tracking
RIGHT_IRIS = [
    469,  # Right iris - right point
    470,  # Right iris - top point
    471,  # Right iris - left point
    472,  # Right iris - bottom point
    # Center is calculated as average of these 4
]

LEFT_IRIS = [
    474,  # Left iris - right point
    475,  # Left iris - top point
    476,  # Left iris - left point
    477,  # Left iris - bottom point
    # Center is calculated as average of these 4
]

# Key reference points for gaze calculation
RIGHT_EYE_INNER_CORNER = 133
RIGHT_EYE_OUTER_CORNER = 33
LEFT_EYE_INNER_CORNER = 263
LEFT_EYE_OUTER_CORNER = 362

# Vertical reference points for blink detection
RIGHT_EYE_TOP = 159      # Top of right eye
RIGHT_EYE_BOTTOM = 145   # Bottom of right eye
LEFT_EYE_TOP = 386       # Top of left eye
LEFT_EYE_BOTTOM = 374    # Bottom of left eye


# ============================================================================
# COORDINATE CONVERSION FUNCTIONS
# ============================================================================

def landmark_to_pixel(landmark, frame_width, frame_height):
    """
    Convert normalized MediaPipe landmark to pixel coordinates.
    
    MediaPipe returns normalized coordinates (0.0 to 1.0).
    We need pixel coordinates for drawing and calculations.
    
    Args:
        landmark: MediaPipe landmark with x, y, z attributes
        frame_width: Width of the video frame in pixels
        frame_height: Height of the video frame in pixels
        
    Returns:
        tuple: (x_pixel, y_pixel) as integers
    """
    x_pixel = int(landmark.x * frame_width)
    y_pixel = int(landmark.y * frame_height)
    return (x_pixel, y_pixel)


def get_landmarks_pixels(landmarks, indices, frame_width, frame_height):
    """
    Convert multiple landmarks to pixel coordinates.
    
    Args:
        landmarks: List of MediaPipe landmarks
        indices: List of landmark indices to convert
        frame_width: Frame width in pixels
        frame_height: Frame height in pixels
        
    Returns:
        list: List of (x, y) pixel coordinate tuples
    """
    return [landmark_to_pixel(landmarks[i], frame_width, frame_height) 
            for i in indices]


def calculate_iris_center(landmarks, iris_indices, frame_width, frame_height):
    """
    Calculate the center of an iris from its 4 cardinal landmarks.
    
    Args:
        landmarks: List of MediaPipe landmarks
        iris_indices: List of 4 iris landmark indices
        frame_width: Frame width in pixels
        frame_height: Frame height in pixels
        
    Returns:
        tuple: (center_x, center_y) in pixels
    """
    iris_points = get_landmarks_pixels(landmarks, iris_indices, frame_width, frame_height)
    center_x = int(np.mean([p[0] for p in iris_points]))
    center_y = int(np.mean([p[1] for p in iris_points]))
    return (center_x, center_y)


# ============================================================================
# DRAWING FUNCTIONS
# ============================================================================

def draw_eye_contour(frame, landmarks, eye_indices, frame_width, frame_height, color=(0, 255, 0)):
    """
    Draw the contour of an eye.
    
    Args:
        frame: Image to draw on
        landmarks: MediaPipe landmarks
        eye_indices: List of eye contour landmark indices
        frame_width, frame_height: Frame dimensions
        color: BGR color tuple
    """
    points = get_landmarks_pixels(landmarks, eye_indices, frame_width, frame_height)
    points = np.array(points, dtype=np.int32)
    cv2.polylines(frame, [points], isClosed=True, color=color, thickness=1)
    
    # Draw individual landmark points
    for i, point in enumerate(points):
        cv2.circle(frame, tuple(point), 2, (255, 255, 0), -1)


def draw_iris(frame, landmarks, iris_indices, frame_width, frame_height, color=(0, 255, 255)):
    """
    Draw iris landmarks and center.
    
    Args:
        frame: Image to draw on
        landmarks: MediaPipe landmarks
        iris_indices: List of iris landmark indices
        frame_width, frame_height: Frame dimensions
        color: BGR color tuple
    """
    # Draw iris points
    iris_points = get_landmarks_pixels(landmarks, iris_indices, frame_width, frame_height)
    for point in iris_points:
        cv2.circle(frame, point, 2, color, -1)
    
    # Draw iris center
    center = calculate_iris_center(landmarks, iris_indices, frame_width, frame_height)
    cv2.circle(frame, center, 4, (0, 0, 255), -1)  # Red dot for center
    
    return center


def draw_eye_corners(frame, landmarks, inner_idx, outer_idx, frame_width, frame_height):
    """
    Draw eye corner reference points.
    """
    inner = landmark_to_pixel(landmarks[inner_idx], frame_width, frame_height)
    outer = landmark_to_pixel(landmarks[outer_idx], frame_width, frame_height)
    
    cv2.circle(frame, inner, 3, (255, 0, 255), -1)  # Magenta for inner
    cv2.circle(frame, outer, 3, (255, 0, 255), -1)  # Magenta for outer
    cv2.line(frame, inner, outer, (255, 0, 255), 1)  # Reference line


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    print("=" * 50)
    print("Eye Tracking Module - Landmark Extraction")
    print("=" * 50)
    
    # Initialize MediaPipe
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,  # REQUIRED for iris landmarks
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access webcam")
        return
    
    print("✅ Camera initialized")
    print("   Press 'q' to quit\n")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Process frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # === Draw Right Eye ===
            draw_eye_contour(frame, landmarks, RIGHT_EYE_CONTOUR, w, h, (0, 255, 0))
            draw_eye_corners(frame, landmarks, RIGHT_EYE_INNER_CORNER, RIGHT_EYE_OUTER_CORNER, w, h)
            right_iris_center = draw_iris(frame, landmarks, RIGHT_IRIS, w, h)
            
            # === Draw Left Eye ===
            draw_eye_contour(frame, landmarks, LEFT_EYE_CONTOUR, w, h, (0, 255, 0))
            draw_eye_corners(frame, landmarks, LEFT_EYE_INNER_CORNER, LEFT_EYE_OUTER_CORNER, w, h)
            left_iris_center = draw_iris(frame, landmarks, LEFT_IRIS, w, h)
            
            # Display iris positions
            cv2.putText(frame, f"R Iris: {right_iris_center}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"L Iris: {left_iris_center}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Legend
        cv2.putText(frame, "Green: Eye contour | Cyan: Iris | Red: Iris center", 
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, "Magenta: Eye corners (reference line)", 
                    (10, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        cv2.imshow('Eye Tracking Module', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
