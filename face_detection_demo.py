"""
Face Detection Demo using MediaPipe Face Mesh
==============================================
This module demonstrates real-time facial landmark detection using 
Google's MediaPipe library with OpenCV for video capture.

Run: python face_detection_demo.py
Press 'q' to quit.
"""

import cv2
import mediapipe as mp
import numpy as np


# ============================================================================
# MODULE 1: MediaPipe Initialization
# ============================================================================

def initialize_face_mesh(max_faces=1, detection_confidence=0.5, tracking_confidence=0.5):
    """
    Initialize MediaPipe Face Mesh detector.
    
    Args:
        max_faces: Maximum number of faces to detect
        detection_confidence: Minimum confidence for face detection (0-1)
        tracking_confidence: Minimum confidence for landmark tracking (0-1)
        
    Returns:
        tuple: (face_mesh object, drawing utilities, drawing styles)
    """
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=max_faces,
        refine_landmarks=True,  # Enables iris landmarks (468 → 478 points)
        min_detection_confidence=detection_confidence,
        min_tracking_confidence=tracking_confidence
    )
    
    return face_mesh, mp_drawing, mp_drawing_styles, mp_face_mesh


# ============================================================================
# MODULE 2: Video Capture
# ============================================================================

def initialize_camera(camera_index=0):
    """
    Initialize webcam capture.
    
    Args:
        camera_index: Camera device index (0 for default webcam)
        
    Returns:
        cv2.VideoCapture object or None if failed
    """
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print("❌ Error: Could not access webcam")
        return None
    
    # Set camera resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("✅ Camera initialized successfully")
    return cap


# ============================================================================
# MODULE 3: Face Processing
# ============================================================================

def process_frame(frame, face_mesh):
    """
    Process a single frame to detect facial landmarks.
    
    Args:
        frame: BGR image from OpenCV
        face_mesh: MediaPipe FaceMesh object
        
    Returns:
        tuple: (RGB frame, detection results)
    """
    # Convert BGR (OpenCV default) to RGB (MediaPipe requirement)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame - this is where the ML magic happens
    results = face_mesh.process(rgb_frame)
    
    return rgb_frame, results


def draw_landmarks(frame, results, mp_drawing, mp_drawing_styles, mp_face_mesh):
    """
    Draw facial landmarks on the frame.
    
    Args:
        frame: BGR image to draw on
        results: MediaPipe detection results
        mp_drawing: MediaPipe drawing utilities
        mp_drawing_styles: MediaPipe drawing styles
        mp_face_mesh: MediaPipe face mesh module
        
    Returns:
        frame: Annotated BGR image
    """
    if not results.multi_face_landmarks:
        return frame
    
    for face_landmarks in results.multi_face_landmarks:
        # Draw the face mesh tesselation (triangular connections)
        mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
        )
        
        # Draw face contours (outline of face, eyes, lips, eyebrows)
        mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        
        # Draw iris landmarks (if refine_landmarks=True)
        mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp_face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style()
        )
    
    return frame


def draw_bounding_box(frame, results):
    """
    Draw a bounding box around detected faces.
    
    Args:
        frame: BGR image to draw on
        results: MediaPipe detection results
        
    Returns:
        frame: Annotated BGR image
    """
    if not results.multi_face_landmarks:
        return frame
    
    h, w, _ = frame.shape
    
    for face_landmarks in results.multi_face_landmarks:
        # Get all landmark coordinates
        x_coords = [landmark.x for landmark in face_landmarks.landmark]
        y_coords = [landmark.y for landmark in face_landmarks.landmark]
        
        # Calculate bounding box
        x_min = int(min(x_coords) * w)
        x_max = int(max(x_coords) * w)
        y_min = int(min(y_coords) * h)
        y_max = int(max(y_coords) * h)
        
        # Add padding
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        # Draw rectangle
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(frame, "Face Detected", (x_min, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    return frame


# ============================================================================
# MODULE 4: Main Application Loop
# ============================================================================

def main():
    """Main application entry point."""
    print("=" * 50)
    print("Face Detection Demo - MediaPipe Face Mesh")
    print("=" * 50)
    
    # Initialize components
    face_mesh, mp_drawing, mp_drawing_styles, mp_face_mesh = initialize_face_mesh()
    cap = initialize_camera()
    
    if cap is None:
        return
    
    print("\n🎥 Starting video capture...")
    print("   Press 'q' to quit")
    print("   Press 'm' to toggle mesh/bounding box mode\n")
    
    show_mesh = True  # Toggle between mesh and bounding box
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to capture frame")
            break
        
        # Mirror the frame for natural interaction
        frame = cv2.flip(frame, 1)
        
        # Process frame
        rgb_frame, results = process_frame(frame, face_mesh)
        
        # Draw annotations based on mode
        if show_mesh:
            frame = draw_landmarks(frame, results, mp_drawing, mp_drawing_styles, mp_face_mesh)
            mode_text = "Mode: Full Mesh (478 landmarks)"
        else:
            frame = draw_bounding_box(frame, results)
            mode_text = "Mode: Bounding Box"
        
        # Display mode indicator
        cv2.putText(frame, mode_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'M' to toggle | 'Q' to quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Show the frame
        cv2.imshow('Face Detection Demo', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            show_mesh = not show_mesh
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()
    print("✅ Application closed successfully")


if __name__ == "__main__":
    main()
