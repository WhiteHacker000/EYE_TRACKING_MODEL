"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                    EYE MOTION READER - GUI VERSION                            ║
║                     Clean Minimal Control Panel                               ║
╚═══════════════════════════════════════════════════════════════════════════════╝

Features:
- Live camera feed display
- Start/Stop control buttons
- Real-time action indicators
- Status bar with statistics

Run: python gui_app.py
"""

import tkinter as tk
from tkinter import ttk
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import os
import threading
from PIL import Image, ImageTk
from datetime import datetime
from collections import deque


# ═══════════════════════════════════════════════════════════════════════════════
# CORE TRACKING CLASSES (Compact versions)
# ═══════════════════════════════════════════════════════════════════════════════

class EyeTracker:
    """Compact eye tracking engine."""
    
    # Landmark indices
    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]
    LEFT_EYE_EAR = {'P1': 362, 'P2': 385, 'P3': 387, 'P4': 263, 'P5': 373, 'P6': 380}
    RIGHT_EYE_EAR = {'P1': 33, 'P2': 160, 'P3': 158, 'P4': 133, 'P5': 153, 'P6': 144}
    
    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        
        # Gaze tracking
        self.gaze_baseline = 0.0
        self.gaze_calibrated = False
        self.gaze_samples = []
        self.smoothed_gaze = 0.0
        self.alpha = 0.35
        self.up_threshold = -0.08
        self.down_threshold = 0.08
        
        # Blink detection
        self.ear_threshold = 0.21
        self.blink_frames = 0
        self.blink_consec = 2
        
        # Cooldowns
        self.last_scroll = 0
        self.last_screenshot = 0
        self.scroll_cooldown = 0.1
        self.screenshot_cooldown = 2.0
        
        # Stats
        self.scroll_up_count = 0
        self.scroll_down_count = 0
        self.screenshot_count = 0
        
        # Screenshot directory
        os.makedirs("screenshots", exist_ok=True)
        
        # PyAutoGUI config
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
    
    def _get_pt(self, landmarks, idx, w, h):
        return np.array([landmarks[idx].x * w, landmarks[idx].y * h])
    
    def _calculate_ear(self, landmarks, eye_pts, w, h):
        v1 = np.linalg.norm(self._get_pt(landmarks, eye_pts['P2'], w, h) - 
                            self._get_pt(landmarks, eye_pts['P6'], w, h))
        v2 = np.linalg.norm(self._get_pt(landmarks, eye_pts['P3'], w, h) - 
                            self._get_pt(landmarks, eye_pts['P5'], w, h))
        horiz = np.linalg.norm(self._get_pt(landmarks, eye_pts['P1'], w, h) - 
                               self._get_pt(landmarks, eye_pts['P4'], w, h))
        return (v1 + v2) / (2.0 * horiz) if horiz > 0 else 0
    
    def _calculate_gaze(self, landmarks, w, h):
        # Iris centers
        left_iris = np.mean([self._get_pt(landmarks, i, w, h) for i in self.LEFT_IRIS], axis=0)
        right_iris = np.mean([self._get_pt(landmarks, i, w, h) for i in self.RIGHT_IRIS], axis=0)
        
        # Eye centers
        left_center = (self._get_pt(landmarks, 263, w, h) + self._get_pt(landmarks, 362, w, h)) / 2
        right_center = (self._get_pt(landmarks, 133, w, h) + self._get_pt(landmarks, 33, w, h)) / 2
        
        # Eye widths
        left_w = np.linalg.norm(self._get_pt(landmarks, 263, w, h) - self._get_pt(landmarks, 362, w, h))
        right_w = np.linalg.norm(self._get_pt(landmarks, 133, w, h) - self._get_pt(landmarks, 33, w, h))
        
        if left_w == 0 or right_w == 0:
            return 0.0
            
        left_gaze = (left_iris[1] - left_center[1]) / left_w
        right_gaze = (right_iris[1] - right_center[1]) / right_w
        return (left_gaze + right_gaze) / 2
    
    def calibrate(self, gaze_y):
        self.gaze_samples.append(gaze_y)
        if len(self.gaze_samples) >= 30:
            self.gaze_baseline = np.median(self.gaze_samples)
            self.gaze_calibrated = True
            return True
        return False
    
    def reset_calibration(self):
        self.gaze_calibrated = False
        self.gaze_samples = []
    
    def process(self, frame, control_enabled=True):
        """Process frame and return state dict."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        state = {
            'face_detected': False,
            'calibrated': self.gaze_calibrated,
            'calibration_progress': len(self.gaze_samples) / 30 * 100,
            'gaze_y': 0.0,
            'ear': 0.0,
            'action': 'IDLE',
            'direction': 'CENTER',
            'scroll_up': self.scroll_up_count,
            'scroll_down': self.scroll_down_count,
            'screenshots': self.screenshot_count
        }
        
        if not results.multi_face_landmarks:
            return state
        
        landmarks = results.multi_face_landmarks[0].landmark
        state['face_detected'] = True
        
        # Calculate EAR
        left_ear = self._calculate_ear(landmarks, self.LEFT_EYE_EAR, w, h)
        right_ear = self._calculate_ear(landmarks, self.RIGHT_EYE_EAR, w, h)
        ear = (left_ear + right_ear) / 2
        state['ear'] = ear
        
        # Calculate gaze
        raw_gaze = self._calculate_gaze(landmarks, w, h)
        
        # Calibration
        if not self.gaze_calibrated:
            self.calibrate(raw_gaze)
            state['calibration_progress'] = len(self.gaze_samples) / 30 * 100
            return state
        
        # Apply baseline and smoothing
        adjusted_gaze = raw_gaze - self.gaze_baseline
        self.smoothed_gaze = self.alpha * adjusted_gaze + (1 - self.alpha) * self.smoothed_gaze
        state['gaze_y'] = self.smoothed_gaze
        
        # Determine direction
        if self.smoothed_gaze < self.up_threshold:
            state['direction'] = 'UP'
        elif self.smoothed_gaze > self.down_threshold:
            state['direction'] = 'DOWN'
        else:
            state['direction'] = 'CENTER'
        
        # Actions (only if control enabled)
        if control_enabled:
            now = time.time()
            
            # Scrolling
            if state['direction'] == 'UP' and now - self.last_scroll >= self.scroll_cooldown:
                pyautogui.scroll(5)
                self.last_scroll = now
                self.scroll_up_count += 1
                state['action'] = 'SCROLL_UP'
            elif state['direction'] == 'DOWN' and now - self.last_scroll >= self.scroll_cooldown:
                pyautogui.scroll(-5)
                self.last_scroll = now
                self.scroll_down_count += 1
                state['action'] = 'SCROLL_DOWN'
            
            # Blink detection
            if ear < self.ear_threshold:
                self.blink_frames += 1
                if self.blink_frames >= self.blink_consec and now - self.last_screenshot >= self.screenshot_cooldown:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    pyautogui.screenshot(f"screenshots/screenshot_{ts}.png")
                    self.last_screenshot = now
                    self.screenshot_count += 1
                    self.blink_frames = 0
                    state['action'] = 'SCREENSHOT'
            else:
                self.blink_frames = 0
        
        # Update stats
        state['scroll_up'] = self.scroll_up_count
        state['scroll_down'] = self.scroll_down_count
        state['screenshots'] = self.screenshot_count
        
        return state
    
    def close(self):
        self.face_mesh.close()


# ═══════════════════════════════════════════════════════════════════════════════
# GUI APPLICATION
# ═══════════════════════════════════════════════════════════════════════════════

class EyeMotionReaderGUI:
    """Clean, minimal GUI for Eye Motion Reader."""
    
    def __init__(self):
        # Main window
        self.root = tk.Tk()
        self.root.title("Eye Motion Reader")
        self.root.geometry("800x600")
        self.root.configure(bg='#1a1a2e')
        self.root.resizable(False, False)
        
        # State
        self.running = False
        self.control_enabled = False
        self.cap = None
        self.tracker = None
        self.update_job = None
        
        # Build UI
        self._create_widgets()
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
    
    def _create_widgets(self):
        """Create all UI widgets."""
        
        # ─────────────────────────────────────────────────────────────
        # HEADER
        # ─────────────────────────────────────────────────────────────
        header = tk.Frame(self.root, bg='#16213e', height=50)
        header.pack(fill='x')
        header.pack_propagate(False)
        
        title = tk.Label(header, text="👁️ Eye Motion Reader", 
                        font=('Helvetica', 16, 'bold'),
                        fg='#e94560', bg='#16213e')
        title.pack(side='left', padx=20, pady=10)
        
        # ─────────────────────────────────────────────────────────────
        # MAIN CONTENT AREA
        # ─────────────────────────────────────────────────────────────
        content = tk.Frame(self.root, bg='#1a1a2e')
        content.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Left: Camera Feed
        cam_frame = tk.Frame(content, bg='#0f0f23', bd=2, relief='groove')
        cam_frame.pack(side='left', fill='both', expand=True)
        
        self.camera_label = tk.Label(cam_frame, bg='#0f0f23',
                                     text="Camera Feed\n\nClick 'Start Camera' to begin",
                                     fg='#666', font=('Helvetica', 12))
        self.camera_label.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Right: Control Panel
        control_panel = tk.Frame(content, bg='#16213e', width=220)
        control_panel.pack(side='right', fill='y', padx=(10, 0))
        control_panel.pack_propagate(False)
        
        # ─────────────────────────────────────────────────────────────
        # CONTROL BUTTONS
        # ─────────────────────────────────────────────────────────────
        btn_frame = tk.Frame(control_panel, bg='#16213e')
        btn_frame.pack(fill='x', padx=10, pady=15)
        
        self.start_btn = tk.Button(btn_frame, text="▶ Start Camera",
                                   font=('Helvetica', 11, 'bold'),
                                   bg='#00d9ff', fg='#000',
                                   activebackground='#00b8d9',
                                   width=18, height=2,
                                   command=self._toggle_camera)
        self.start_btn.pack(pady=5)
        
        self.control_btn = tk.Button(btn_frame, text="🎮 Enable Control",
                                     font=('Helvetica', 11, 'bold'),
                                     bg='#4a4a6a', fg='#fff',
                                     activebackground='#5a5a7a',
                                     width=18, height=2, state='disabled',
                                     command=self._toggle_control)
        self.control_btn.pack(pady=5)
        
        self.recal_btn = tk.Button(btn_frame, text="🔄 Recalibrate",
                                   font=('Helvetica', 10),
                                   bg='#4a4a6a', fg='#fff',
                                   width=18, state='disabled',
                                   command=self._recalibrate)
        self.recal_btn.pack(pady=5)
        
        # ─────────────────────────────────────────────────────────────
        # STATUS SECTION
        # ─────────────────────────────────────────────────────────────
        sep1 = ttk.Separator(control_panel, orient='horizontal')
        sep1.pack(fill='x', padx=10, pady=10)
        
        status_label = tk.Label(control_panel, text="STATUS",
                               font=('Helvetica', 10, 'bold'),
                               fg='#888', bg='#16213e')
        status_label.pack()
        
        # Calibration progress
        self.cal_frame = tk.Frame(control_panel, bg='#16213e')
        self.cal_frame.pack(fill='x', padx=10, pady=5)
        
        tk.Label(self.cal_frame, text="Calibration:", fg='#aaa', bg='#16213e',
                 font=('Helvetica', 9)).pack(anchor='w')
        self.cal_progress = ttk.Progressbar(self.cal_frame, length=180, mode='determinate')
        self.cal_progress.pack(fill='x', pady=2)
        self.cal_status = tk.Label(self.cal_frame, text="Not started", fg='#888', 
                                   bg='#16213e', font=('Helvetica', 9))
        self.cal_status.pack(anchor='w')
        
        # ─────────────────────────────────────────────────────────────
        # ACTION INDICATOR
        # ─────────────────────────────────────────────────────────────
        sep2 = ttk.Separator(control_panel, orient='horizontal')
        sep2.pack(fill='x', padx=10, pady=10)
        
        action_label = tk.Label(control_panel, text="DETECTED ACTION",
                               font=('Helvetica', 10, 'bold'),
                               fg='#888', bg='#16213e')
        action_label.pack()
        
        self.action_display = tk.Label(control_panel, text="IDLE",
                                       font=('Helvetica', 18, 'bold'),
                                       fg='#555', bg='#0f0f23',
                                       width=12, height=2)
        self.action_display.pack(padx=10, pady=10)
        
        # Direction indicator
        self.direction_frame = tk.Frame(control_panel, bg='#16213e')
        self.direction_frame.pack(fill='x', padx=10)
        
        self.up_indicator = tk.Label(self.direction_frame, text="⬆ UP", 
                                     font=('Helvetica', 10), fg='#444', bg='#16213e')
        self.up_indicator.pack()
        self.center_indicator = tk.Label(self.direction_frame, text="● CENTER", 
                                         font=('Helvetica', 10), fg='#0f0', bg='#16213e')
        self.center_indicator.pack()
        self.down_indicator = tk.Label(self.direction_frame, text="⬇ DOWN", 
                                       font=('Helvetica', 10), fg='#444', bg='#16213e')
        self.down_indicator.pack()
        
        # ─────────────────────────────────────────────────────────────
        # STATISTICS
        # ─────────────────────────────────────────────────────────────
        sep3 = ttk.Separator(control_panel, orient='horizontal')
        sep3.pack(fill='x', padx=10, pady=10)
        
        stats_label = tk.Label(control_panel, text="STATISTICS",
                              font=('Helvetica', 10, 'bold'),
                              fg='#888', bg='#16213e')
        stats_label.pack()
        
        stats_frame = tk.Frame(control_panel, bg='#16213e')
        stats_frame.pack(fill='x', padx=10, pady=5)
        
        self.scroll_up_label = tk.Label(stats_frame, text="⬆ Scroll Up: 0",
                                        font=('Helvetica', 10), fg='#00d9ff', bg='#16213e')
        self.scroll_up_label.pack(anchor='w')
        
        self.scroll_down_label = tk.Label(stats_frame, text="⬇ Scroll Down: 0",
                                          font=('Helvetica', 10), fg='#ff00ff', bg='#16213e')
        self.scroll_down_label.pack(anchor='w')
        
        self.screenshot_label = tk.Label(stats_frame, text="📸 Screenshots: 0",
                                         font=('Helvetica', 10), fg='#ff6b6b', bg='#16213e')
        self.screenshot_label.pack(anchor='w')
        
        # ─────────────────────────────────────────────────────────────
        # FOOTER STATUS BAR
        # ─────────────────────────────────────────────────────────────
        footer = tk.Frame(self.root, bg='#0f0f23', height=30)
        footer.pack(fill='x', side='bottom')
        footer.pack_propagate(False)
        
        self.status_bar = tk.Label(footer, text="Ready. Click 'Start Camera' to begin.",
                                   font=('Helvetica', 9), fg='#888', bg='#0f0f23')
        self.status_bar.pack(side='left', padx=10, pady=5)
        
        self.fps_label = tk.Label(footer, text="FPS: --",
                                  font=('Helvetica', 9), fg='#666', bg='#0f0f23')
        self.fps_label.pack(side='right', padx=10, pady=5)
    
    def _toggle_camera(self):
        """Start or stop camera."""
        if not self.running:
            self._start_camera()
        else:
            self._stop_camera()
    
    def _start_camera(self):
        """Initialize and start camera feed."""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.status_bar.config(text="❌ Error: Cannot access camera")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.tracker = EyeTracker()
        self.running = True
        self.frame_count = 0
        self.fps_start = time.time()
        
        self.start_btn.config(text="⏹ Stop Camera", bg='#e94560')
        self.control_btn.config(state='normal')
        self.recal_btn.config(state='normal')
        self.status_bar.config(text="📷 Camera started. Look straight for calibration...")
        
        self._update_frame()
    
    def _stop_camera(self):
        """Stop camera feed."""
        self.running = False
        self.control_enabled = False
        
        if self.update_job:
            self.root.after_cancel(self.update_job)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        if self.tracker:
            self.tracker.close()
            self.tracker = None
        
        self.camera_label.config(image='', text="Camera Feed\n\nClick 'Start Camera' to begin")
        self.start_btn.config(text="▶ Start Camera", bg='#00d9ff')
        self.control_btn.config(text="🎮 Enable Control", bg='#4a4a6a', state='disabled')
        self.recal_btn.config(state='disabled')
        self.status_bar.config(text="Camera stopped.")
        self.action_display.config(text="IDLE", fg='#555')
    
    def _toggle_control(self):
        """Enable or disable eye control."""
        self.control_enabled = not self.control_enabled
        
        if self.control_enabled:
            self.control_btn.config(text="🛑 Disable Control", bg='#e94560')
            self.status_bar.config(text="✅ Eye control ENABLED")
        else:
            self.control_btn.config(text="🎮 Enable Control", bg='#00d9ff')
            self.status_bar.config(text="⏸ Eye control disabled")
    
    def _recalibrate(self):
        """Trigger recalibration."""
        if self.tracker:
            self.tracker.reset_calibration()
            self.cal_progress['value'] = 0
            self.cal_status.config(text="Recalibrating...")
            self.status_bar.config(text="🔄 Look straight ahead for calibration...")
    
    def _update_frame(self):
        """Update camera frame and process tracking."""
        if not self.running:
            return
        
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            
            # Process tracking
            state = self.tracker.process(frame, self.control_enabled)
            
            # Update calibration UI
            if not state['calibrated']:
                progress = state['calibration_progress']
                self.cal_progress['value'] = progress
                self.cal_status.config(text=f"Calibrating... {progress:.0f}%")
            else:
                self.cal_progress['value'] = 100
                self.cal_status.config(text="✓ Calibrated", fg='#0f0')
            
            # Update action display
            action = state['action']
            action_colors = {
                'IDLE': '#555',
                'SCROLL_UP': '#00d9ff',
                'SCROLL_DOWN': '#ff00ff',
                'SCREENSHOT': '#ff6b6b'
            }
            self.action_display.config(text=action.replace('_', ' '), 
                                       fg=action_colors.get(action, '#fff'))
            
            # Update direction indicators
            direction = state['direction']
            self.up_indicator.config(fg='#00d9ff' if direction == 'UP' else '#444')
            self.center_indicator.config(fg='#0f0' if direction == 'CENTER' else '#444')
            self.down_indicator.config(fg='#ff00ff' if direction == 'DOWN' else '#444')
            
            # Update statistics
            self.scroll_up_label.config(text=f"⬆ Scroll Up: {state['scroll_up']}")
            self.scroll_down_label.config(text=f"⬇ Scroll Down: {state['scroll_down']}")
            self.screenshot_label.config(text=f"📸 Screenshots: {state['screenshots']}")
            
            # Draw overlay on frame
            if not state['face_detected']:
                cv2.putText(frame, "No face detected", (200, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            # Convert to Tkinter image
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            img = img.resize((540, 400), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            self.camera_label.config(image=photo, text='')
            self.camera_label.image = photo
            
            # Update FPS
            self.frame_count += 1
            elapsed = time.time() - self.fps_start
            if elapsed > 1:
                fps = self.frame_count / elapsed
                self.fps_label.config(text=f"FPS: {fps:.1f}")
                self.frame_count = 0
                self.fps_start = time.time()
        
        # Schedule next update
        self.update_job = self.root.after(16, self._update_frame)  # ~60fps
    
    def _on_close(self):
        """Handle window close."""
        self._stop_camera()
        self.root.destroy()
    
    def run(self):
        """Start the application."""
        self.root.mainloop()


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("╔" + "═" * 50 + "╗")
    print("║     Eye Motion Reader - GUI Version             ║")
    print("╚" + "═" * 50 + "╝")
    
    try:
        app = EyeMotionReaderGUI()
        app.run()
    except Exception as e:
        print(f"Error: {e}")
        raise
