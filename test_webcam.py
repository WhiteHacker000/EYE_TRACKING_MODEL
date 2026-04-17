"""
Simple Webcam Test Script
Run this to verify your webcam is working with OpenCV.
Press 'q' to quit.
"""

import cv2

def test_webcam():
    # Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("❌ ERROR: Cannot access webcam!")
        print("   Common causes:")
        print("   - Webcam is being used by another application")
        print("   - Webcam drivers not installed")
        print("   - Camera permissions not granted")
        return False
    
    print("✅ Webcam initialized successfully!")
    print("   Press 'q' to quit the test.")
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        
        if not ret:
            print("❌ ERROR: Failed to capture frame!")
            break
        
        # Add test overlay
        cv2.putText(frame, "Webcam Test - Press 'q' to quit", 
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (0, 255, 0), 2)
        
        # Display the frame
        cv2.imshow('Webcam Test', frame)
        
        # Check for 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Test completed successfully!")
    return True

if __name__ == "__main__":
    test_webcam()
