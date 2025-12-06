"""
Air Mouse - Control your PC with hand gestures

Features:
- Move cursor by moving your index finger
- Left click: Pinch thumb and index finger together
- Right click: Pinch thumb and middle finger together
- Scroll: Show peace sign (index + middle) and move up/down
- Drag: Hold pinch while moving

Usage:
1) Run: python air_mouse.py
2) Show your hand to the camera (palm facing camera works best)
3) Move your index finger to control the cursor
4) Pinch to click!

Controls:
- Press 'q' to quit
- Press 'p' to pause/resume tracking
- Press 's' to toggle smoothing
"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import threading
import tkinter as tk
from tkinter import ttk

# Disable pyautogui fail-safe (move mouse to corner to stop)
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0  # Remove delay between actions

# Screen dimensions
SCREEN_W, SCREEN_H = pyautogui.size()

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

class AirMouse:
    def __init__(self):
        self.cap = None
        self.hands = None
        self.running = False
        self.paused = False
        self.smoothing = True
        
        # === ADVANCED SMOOTHING SETTINGS ===
        # Kalman-like filter parameters
        self.smooth_factor = 0.4  # Base smoothing (higher = more responsive)
        self.prev_x, self.prev_y = SCREEN_W // 2, SCREEN_H // 2
        
        # Position history for weighted average
        self.position_history = []
        self.history_size = 8  # More history = smoother
        
        # Velocity tracking for acceleration
        self.velocity_x, self.velocity_y = 0, 0
        self.prev_raw_x, self.prev_raw_y = 0, 0
        self.velocity_smoothing = 0.3
        
        # Dead zone to prevent micro-jitters
        self.dead_zone = 3  # pixels - ignore movements smaller than this
        
        # Acceleration curve (like mouse acceleration)
        self.acceleration_enabled = True
        self.acceleration_factor = 1.5  # How much to accelerate fast movements
        self.acceleration_threshold = 50  # Speed threshold to start accelerating
        
        # Precision mode (slower, more accurate)
        self.precision_mode = False
        self.precision_factor = 0.3  # Slow down by this factor in precision mode
        
        # Click detection
        self.is_clicking = False
        self.is_right_clicking = False
        self.is_dragging = False
        self.click_cooldown = 0.35
        self.last_click_time = 0
        self.last_right_click_time = 0
        
        # Finger down tracking for click
        self.index_was_up = True
        self.middle_was_up = True
        
        # Gesture stability - require gesture to be held for a moment
        self.gesture_start_time = 0
        self.gesture_confirm_delay = 0.08  # 80ms to confirm gesture
        self.last_gesture = ""
        
        # Scroll detection
        self.is_scrolling = False
        self.scroll_start_y = 0
        self.scroll_sensitivity = 50
        
        # Tracking region (portion of camera frame to use)
        self.track_region = {
            'x_min': 0.15, 'x_max': 0.85,
            'y_min': 0.15, 'y_max': 0.85
        }
        
    def start(self):
        self.running = True
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        
        self.run_loop()
    
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        if self.hands:
            self.hands.close()
        cv2.destroyAllWindows()
    
    def get_finger_positions(self, hand_landmarks):
        """Extract key finger positions"""
        lm = hand_landmarks.landmark
        
        # Key landmarks
        positions = {
            'wrist': (lm[0].x, lm[0].y),
            'thumb_tip': (lm[4].x, lm[4].y),
            'index_tip': (lm[8].x, lm[8].y),
            'index_mcp': (lm[5].x, lm[5].y),
            'middle_tip': (lm[12].x, lm[12].y),
            'middle_mcp': (lm[9].x, lm[9].y),
            'ring_tip': (lm[16].x, lm[16].y),
            'pinky_tip': (lm[20].x, lm[20].y),
        }
        return positions
    
    def distance(self, p1, p2):
        """Calculate distance between two points"""
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def is_finger_up(self, hand_landmarks, finger_tip_id, finger_pip_id):
        """Check if a finger is extended"""
        lm = hand_landmarks.landmark
        return lm[finger_tip_id].y < lm[finger_pip_id].y
    
    def map_to_screen(self, x, y):
        """Map hand position to screen coordinates"""
        # Clamp to tracking region
        x = max(self.track_region['x_min'], min(self.track_region['x_max'], x))
        y = max(self.track_region['y_min'], min(self.track_region['y_max'], y))
        
        # Normalize to 0-1 within tracking region
        x_norm = (x - self.track_region['x_min']) / (self.track_region['x_max'] - self.track_region['x_min'])
        y_norm = (y - self.track_region['y_min']) / (self.track_region['y_max'] - self.track_region['y_min'])
        
        # Map to screen - NO flip since camera is already mirrored in capture
        screen_x = int(x_norm * SCREEN_W)
        screen_y = int(y_norm * SCREEN_H)
        
        return screen_x, screen_y
    
    def smooth_move(self, target_x, target_y):
        """Advanced smoothing with acceleration and dead zone - like real mouse/touchpad"""
        if not self.smoothing:
            self.prev_x, self.prev_y = target_x, target_y
            return int(target_x), int(target_y)
        
        # Calculate raw velocity (how fast hand is moving)
        raw_velocity_x = target_x - self.prev_raw_x
        raw_velocity_y = target_y - self.prev_raw_y
        self.prev_raw_x, self.prev_raw_y = target_x, target_y
        
        # Smooth the velocity
        self.velocity_x = self.velocity_x * (1 - self.velocity_smoothing) + raw_velocity_x * self.velocity_smoothing
        self.velocity_y = self.velocity_y * (1 - self.velocity_smoothing) + raw_velocity_y * self.velocity_smoothing
        
        # Calculate speed
        speed = np.sqrt(self.velocity_x**2 + self.velocity_y**2)
        
        # Dead zone - ignore tiny movements (prevents jitter)
        if speed < self.dead_zone:
            return int(self.prev_x), int(self.prev_y)
        
        # Add to weighted position history
        self.position_history.append((target_x, target_y, speed))
        if len(self.position_history) > self.history_size:
            self.position_history.pop(0)
        
        # Weighted average - recent positions and faster movements get more weight
        total_weight = 0
        weighted_x, weighted_y = 0, 0
        for i, (px, py, spd) in enumerate(self.position_history):
            # Weight increases for recent positions and faster movements
            recency_weight = (i + 1) / len(self.position_history)
            speed_weight = 1 + (spd / 100)  # Faster = more weight
            weight = recency_weight * speed_weight
            weighted_x += px * weight
            weighted_y += py * weight
            total_weight += weight
        
        if total_weight > 0:
            avg_x = weighted_x / total_weight
            avg_y = weighted_y / total_weight
        else:
            avg_x, avg_y = target_x, target_y
        
        # Apply acceleration curve (like mouse acceleration)
        if self.acceleration_enabled and speed > self.acceleration_threshold:
            # Accelerate fast movements
            accel = 1 + (speed - self.acceleration_threshold) / 100 * self.acceleration_factor
            accel = min(accel, 3.0)  # Cap acceleration
        else:
            accel = 1.0
        
        # Apply precision mode (slow down for accuracy)
        if self.precision_mode:
            accel *= self.precision_factor
        
        # Calculate movement delta with acceleration
        delta_x = (avg_x - self.prev_x) * self.smooth_factor * accel
        delta_y = (avg_y - self.prev_y) * self.smooth_factor * accel
        
        # Apply the smoothed movement
        new_x = self.prev_x + delta_x
        new_y = self.prev_y + delta_y
        
        # Clamp to screen bounds
        new_x = max(0, min(SCREEN_W - 1, new_x))
        new_y = max(0, min(SCREEN_H - 1, new_y))
        
        self.prev_x, self.prev_y = new_x, new_y
        return int(new_x), int(new_y)
    
    def process_gestures(self, hand_landmarks, frame):
        """Process hand gestures and control mouse"""
        positions = self.get_finger_positions(hand_landmarks)
        current_time = time.time()
        lm = hand_landmarks.landmark
        
        # Check which fingers are up with some tolerance
        # Using a slightly more robust check
        def is_finger_extended(tip_id, pip_id, threshold=0.02):
            return lm[tip_id].y < lm[pip_id].y - threshold
        
        index_up = is_finger_extended(8, 6)
        middle_up = is_finger_extended(12, 10)
        ring_up = is_finger_extended(16, 14)
        pinky_up = is_finger_extended(20, 18)
        
        # Count fingers up
        fingers_up = sum([index_up, middle_up, ring_up, pinky_up])
        
        # Determine current gesture
        if fingers_up >= 4:
            current_gesture = "palm"
        elif index_up and middle_up and not ring_up and not pinky_up:
            current_gesture = "peace"
        elif index_up and not middle_up and not ring_up and not pinky_up:
            current_gesture = "point"
        elif fingers_up <= 1:
            current_gesture = "fist"
        else:
            current_gesture = "other"
        
        # Gesture stability check - must hold gesture for a moment
        if current_gesture != self.last_gesture:
            self.gesture_start_time = current_time
            self.last_gesture = current_gesture
        
        gesture_held = (current_time - self.gesture_start_time) >= self.gesture_confirm_delay
        
        gesture_text = "Tracking..."
        
        # Use INDEX FINGER TIP for cursor position  
        index_x, index_y = lm[8].x, lm[8].y
        screen_x, screen_y = self.map_to_screen(index_x, index_y)
        smooth_x, smooth_y = self.smooth_move(screen_x, screen_y)
        
        # === GESTURE ACTIONS ===
        
        if current_gesture == "point" and gesture_held:
            # ☝️ Only index finger up = Move cursor (main mode)
            pyautogui.moveTo(smooth_x, smooth_y)
            gesture_text = "Moving"
            self.is_clicking = False
            self.is_right_clicking = False
            
            # Release drag if active
            if self.is_dragging:
                pyautogui.mouseUp()
                self.is_dragging = False
                
        elif current_gesture == "peace" and gesture_held:
            # ✌️ Peace sign = Click
            # Keep moving while clicking
            pyautogui.moveTo(smooth_x, smooth_y)
            
            if not self.is_clicking:
                if current_time - self.last_click_time > self.click_cooldown:
                    pyautogui.click()
                    self.last_click_time = current_time
                    gesture_text = "CLICK!"
                self.is_clicking = True
            else:
                gesture_text = "Peace ✌️"
            self.is_right_clicking = False
            
        elif current_gesture == "palm" and gesture_held:
            # 🖐️ Open palm = Right click
            if not self.is_right_clicking:
                if current_time - self.last_right_click_time > self.click_cooldown:
                    pyautogui.rightClick()
                    self.last_right_click_time = current_time
                    gesture_text = "RIGHT CLICK!"
                self.is_right_clicking = True
            else:
                gesture_text = "Palm 🖐️"
                
        elif current_gesture == "fist" and gesture_held:
            # ✊ Fist = Drag
            if not self.is_dragging and self.index_was_up:
                pyautogui.mouseDown()
                self.is_dragging = True
                gesture_text = "DRAG START"
            elif self.is_dragging:
                # Use palm center for stable drag
                palm_x = (lm[0].x + lm[5].x + lm[17].x) / 3
                palm_y = (lm[0].y + lm[5].y + lm[17].y) / 3
                wx, wy = self.map_to_screen(palm_x, palm_y)
                # Apply smoothing to drag too
                drag_x = self.prev_x + (wx - self.prev_x) * 0.3
                drag_y = self.prev_y + (wy - self.prev_y) * 0.3
                pyautogui.moveTo(int(drag_x), int(drag_y))
                gesture_text = "Dragging..."
            else:
                gesture_text = "Fist ✊"
            self.is_clicking = False
            self.is_right_clicking = False
        else:
            gesture_text = f"Fingers: {fingers_up}"
            self.is_clicking = False
            self.is_right_clicking = False
            self.is_right_clicking = False
        
        # Track previous state
        self.index_was_up = index_up
        self.middle_was_up = middle_up
        
        return gesture_text, (smooth_x, smooth_y)
    
    def run_loop(self):
        """Main processing loop"""
        window_name = "Air Mouse - Press 'q' to quit, 'p' to pause"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 640, 480)
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)  # Mirror
            h, w, _ = frame.shape
            
            # Draw tracking region
            x1 = int(self.track_region['x_min'] * w)
            y1 = int(self.track_region['y_min'] * h)
            x2 = int(self.track_region['x_max'] * w)
            y2 = int(self.track_region['y_max'] * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            gesture_text = "No hand detected"
            cursor_pos = None
            
            if not self.paused:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb)
                
                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    gesture_text, cursor_pos = self.process_gestures(hand_landmarks, frame)
            else:
                gesture_text = "PAUSED"
            
            # Display info
            cv2.putText(frame, f"Gesture: {gesture_text}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Status bar
            mode_text = "PRECISION" if self.precision_mode else "NORMAL"
            accel_text = "Accel ON" if self.acceleration_enabled else "Accel OFF"
            cv2.putText(frame, f"Mode: {mode_text} | {accel_text} | Smooth: {self.smooth_factor:.2f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            if cursor_pos:
                cv2.putText(frame, f"Cursor: {cursor_pos[0]}, {cursor_pos[1]}", (10, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Instructions - gestures
            cv2.putText(frame, "GESTURES:", (10, h - 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "Index = MOVE | Peace = CLICK", (10, h - 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, "Palm = RIGHT CLICK | Fist = DRAG", (10, h - 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Keyboard shortcuts
            cv2.putText(frame, "KEYS: q=quit p=pause a=accel x=precision +/-=speed", (10, h - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            
            cv2.imshow(window_name, frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                self.paused = not self.paused
            elif key == ord('s'):
                self.smoothing = not self.smoothing
            elif key == ord('a'):
                self.acceleration_enabled = not self.acceleration_enabled
            elif key == ord('x'):
                self.precision_mode = not self.precision_mode
            elif key == ord('+') or key == ord('='):
                self.smooth_factor = min(0.8, self.smooth_factor + 0.05)
            elif key == ord('-'):
                self.smooth_factor = max(0.1, self.smooth_factor - 0.05)
        
        self.stop()


class AirMouseGUI:
    """Simple GUI to control Air Mouse settings"""
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Air Mouse Controller")
        self.root.geometry("380x420")
        self.root.resizable(False, False)
        
        self.air_mouse = None
        self.mouse_thread = None
        
        self.create_ui()
    
    def create_ui(self):
        # Title
        ttk.Label(self.root, text="🖱️ Air Mouse Controller", 
                 font=("Helvetica", 16, "bold")).pack(pady=15)
        
        # Instructions
        instructions = """
Control your PC with hand gestures!

☝️ Index finger only → Move cursor
✌️ Peace sign (2 fingers) → LEFT CLICK
🖐️ Open palm (all fingers) → RIGHT CLICK
✊ Fist → DRAG
        """
        ttk.Label(self.root, text=instructions, justify="left", font=("Helvetica", 10)).pack(pady=5)
        
        # Buttons frame
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(pady=20)
        
        self.start_btn = ttk.Button(btn_frame, text="▶ Start Air Mouse", 
                                    command=self.start_mouse, width=20)
        self.start_btn.pack(pady=5)
        
        self.stop_btn = ttk.Button(btn_frame, text="⏹ Stop", 
                                   command=self.stop_mouse, width=20, state="disabled")
        self.stop_btn.pack(pady=5)
        
        # Status
        self.status_var = tk.StringVar(value="Status: Ready")
        ttk.Label(self.root, textvariable=self.status_var, 
                 font=("Helvetica", 10)).pack(pady=10)
        
        # Keyboard shortcuts note
        ttk.Label(self.root, text="Press 'q' in camera window to quit", 
                 foreground="gray").pack()
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
    
    def start_mouse(self):
        self.air_mouse = AirMouse()
        self.mouse_thread = threading.Thread(target=self.air_mouse.start, daemon=True)
        self.mouse_thread.start()
        
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("Status: Running - Show your hand!")
    
    def stop_mouse(self):
        if self.air_mouse:
            self.air_mouse.stop()
            self.air_mouse = None
        
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("Status: Stopped")
    
    def on_close(self):
        self.stop_mouse()
        self.root.destroy()
    
    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    print("Starting Air Mouse...")
    print("Make sure you have a webcam connected!")
    
    app = AirMouseGUI()
    app.run()
