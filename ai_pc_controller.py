"""
AI PC Controller - Voice + Vision + Hand Gesture Control
=========================================================

Control your PC with:
- Voice commands in Hindi/English
- Natural AI conversation (like ChatGPT)
- Hand gestures to control mouse
- AI can see your screen and help you

Usage: python ai_pc_controller.py
"""

import speech_recognition as sr
import pyautogui
import threading
import time
import os
import subprocess
import tkinter as tk
from tkinter import ttk, scrolledtext
from PIL import ImageGrab, Image
import io
import base64
import re
import cv2
import numpy as np
import tempfile

# Google TTS for natural voice
try:
    from gtts import gTTS
    import pygame
    pygame.mixer.init()
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# AI Assistant Name
AI_NAME = "Buddy"

# Try to import MediaPipe for hand tracking
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("MediaPipe not available - Hand gestures disabled")

# Try to import Google Generative AI
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Google Generative AI not available")

# Screen size
SCREEN_W, SCREEN_H = pyautogui.size()

# Disable pyautogui failsafe
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


class HandController:
    """Advanced Hand Gesture Control - Like Air Mouse"""
    
    def __init__(self, status_callback=None):
        self.status_callback = status_callback
        self.running = False
        self.thread = None
        
        if MEDIAPIPE_AVAILABLE:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.6
            )
            self.mp_draw = mp.solutions.drawing_utils
        
        # Advanced smoothing
        self.prev_x, self.prev_y = SCREEN_W // 2, SCREEN_H // 2
        self.smooth_factor = 0.4
        self.position_history = []
        self.history_size = 6
        self.dead_zone = 3
        
        # Velocity tracking
        self.velocity_x, self.velocity_y = 0, 0
        self.prev_raw_x, self.prev_raw_y = 0, 0
        
        # Click detection
        self.is_clicking = False
        self.is_right_clicking = False
        self.is_dragging = False
        self.click_cooldown = 0.3
        self.last_click_time = 0
        self.last_right_click_time = 0
        
        # Gesture stability
        self.gesture_start_time = 0
        self.gesture_confirm_delay = 0.08
        self.last_gesture = ""
        
        # Tracking region
        self.track_region = {'x_min': 0.1, 'x_max': 0.9, 'y_min': 0.1, 'y_max': 0.9}
    
    def log(self, msg):
        if self.status_callback:
            self.status_callback(msg)
    
    def start(self):
        if not MEDIAPIPE_AVAILABLE:
            self.log("❌ MediaPipe not installed")
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.log("🖐️ Hand control ON")
    
    def stop(self):
        self.running = False
        self.log("🖐️ Hand control OFF")
    
    def map_to_screen(self, x, y):
        """Map hand position to screen with tracking region"""
        x = max(self.track_region['x_min'], min(self.track_region['x_max'], x))
        y = max(self.track_region['y_min'], min(self.track_region['y_max'], y))
        
        x_norm = (x - self.track_region['x_min']) / (self.track_region['x_max'] - self.track_region['x_min'])
        y_norm = (y - self.track_region['y_min']) / (self.track_region['y_max'] - self.track_region['y_min'])
        
        return int(x_norm * SCREEN_W), int(y_norm * SCREEN_H)
    
    def smooth_move(self, target_x, target_y):
        """Advanced smoothing with dead zone"""
        # Calculate velocity
        raw_vx = target_x - self.prev_raw_x
        raw_vy = target_y - self.prev_raw_y
        self.prev_raw_x, self.prev_raw_y = target_x, target_y
        
        self.velocity_x = self.velocity_x * 0.7 + raw_vx * 0.3
        self.velocity_y = self.velocity_y * 0.7 + raw_vy * 0.3
        
        speed = (self.velocity_x**2 + self.velocity_y**2)**0.5
        
        # Dead zone - ignore tiny jitter
        if speed < self.dead_zone:
            return int(self.prev_x), int(self.prev_y)
        
        # Weighted history
        self.position_history.append((target_x, target_y, speed))
        if len(self.position_history) > self.history_size:
            self.position_history.pop(0)
        
        total_w = 0
        wx, wy = 0, 0
        for i, (px, py, spd) in enumerate(self.position_history):
            w = (i + 1) * (1 + spd / 100)
            wx += px * w
            wy += py * w
            total_w += w
        
        avg_x = wx / total_w if total_w > 0 else target_x
        avg_y = wy / total_w if total_w > 0 else target_y
        
        # Smooth movement
        new_x = self.prev_x + (avg_x - self.prev_x) * self.smooth_factor
        new_y = self.prev_y + (avg_y - self.prev_y) * self.smooth_factor
        
        new_x = max(0, min(SCREEN_W - 1, new_x))
        new_y = max(0, min(SCREEN_H - 1, new_y))
        
        self.prev_x, self.prev_y = new_x, new_y
        return int(new_x), int(new_y)
    
    def is_finger_up(self, lm, tip_id, pip_id):
        """Check if finger is extended"""
        return lm[tip_id].y < lm[pip_id].y - 0.02
    
    def _run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            
            # Draw tracking region
            x1, y1 = int(self.track_region['x_min'] * w), int(self.track_region['y_min'] * h)
            x2, y2 = int(self.track_region['x_max'] * w), int(self.track_region['y_max'] * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            gesture_text = "No hand"
            current_time = time.time()
            
            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                lm = hand.landmark
                self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
                
                # Check fingers
                index_up = self.is_finger_up(lm, 8, 6)
                middle_up = self.is_finger_up(lm, 12, 10)
                ring_up = self.is_finger_up(lm, 16, 14)
                pinky_up = self.is_finger_up(lm, 20, 18)
                fingers_up = sum([index_up, middle_up, ring_up, pinky_up])
                
                # Determine gesture
                if fingers_up >= 4:
                    gesture = "palm"
                elif index_up and middle_up and not ring_up:
                    gesture = "peace"
                elif index_up and not middle_up:
                    gesture = "point"
                elif fingers_up <= 1:
                    gesture = "fist"
                else:
                    gesture = "other"
                
                # Gesture stability
                if gesture != self.last_gesture:
                    self.gesture_start_time = current_time
                    self.last_gesture = gesture
                
                gesture_held = (current_time - self.gesture_start_time) >= self.gesture_confirm_delay
                
                # Get cursor position from index finger
                idx_x, idx_y = lm[8].x, lm[8].y
                screen_x, screen_y = self.map_to_screen(idx_x, idx_y)
                smooth_x, smooth_y = self.smooth_move(screen_x, screen_y)
                
                # Execute gestures
                if gesture == "point" and gesture_held:
                    # ☝️ Point = Move
                    pyautogui.moveTo(smooth_x, smooth_y)
                    gesture_text = "Move"
                    if self.is_dragging:
                        pyautogui.mouseUp()
                        self.is_dragging = False
                    self.is_clicking = False
                    
                elif gesture == "peace" and gesture_held:
                    # ✌️ Peace = Click
                    pyautogui.moveTo(smooth_x, smooth_y)
                    if not self.is_clicking and current_time - self.last_click_time > self.click_cooldown:
                        pyautogui.click()
                        self.last_click_time = current_time
                        gesture_text = "CLICK!"
                    else:
                        gesture_text = "Peace ✌️"
                    self.is_clicking = True
                    
                elif gesture == "palm" and gesture_held:
                    # 🖐️ Palm = Right click
                    if not self.is_right_clicking and current_time - self.last_right_click_time > self.click_cooldown:
                        pyautogui.rightClick()
                        self.last_right_click_time = current_time
                        gesture_text = "RIGHT CLICK!"
                    else:
                        gesture_text = "Palm 🖐️"
                    self.is_right_clicking = True
                    
                elif gesture == "fist" and gesture_held:
                    # ✊ Fist = Drag
                    if not self.is_dragging:
                        pyautogui.mouseDown()
                        self.is_dragging = True
                        gesture_text = "DRAG"
                    else:
                        palm_x = (lm[0].x + lm[5].x + lm[17].x) / 3
                        palm_y = (lm[0].y + lm[5].y + lm[17].y) / 3
                        sx, sy = self.map_to_screen(palm_x, palm_y)
                        pyautogui.moveTo(sx, sy)
                        gesture_text = "Dragging..."
                else:
                    gesture_text = f"Fingers: {fingers_up}"
                    self.is_clicking = False
                    self.is_right_clicking = False
            
            # Display info
            cv2.putText(frame, f"{AI_NAME}: {gesture_text}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, "Point=MOVE | Peace=CLICK | Palm=RIGHT | Fist=DRAG", (10, h-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            cv2.putText(frame, "Press Q to close", (10, h-45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
            
            cv2.imshow(f"{AI_NAME} Hand Control", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        self.running = False


class VoiceAssistant:
    """Handles speech recognition and text-to-speech with natural Hindi voice"""
    
    def __init__(self, callback):
        self.callback = callback
        self.recognizer = sr.Recognizer()
        
        self.listening = False
        self.listen_thread = None
        self.is_speaking = False
        self.tts_lock = threading.Lock()
        self.temp_dir = tempfile.gettempdir()
        
        # Recognition settings
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.6
        
        # Initial calibration
        try:
            mic = sr.Microphone()
            with mic as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            print("Microphone ready!")
        except Exception as e:
            print(f"Microphone init: {e}")
    
    def detect_language(self, text):
        """Detect if text is Hindi or English"""
        # Check for Hindi characters (Devanagari)
        hindi_chars = sum(1 for c in text if '\u0900' <= c <= '\u097F')
        return 'hi' if hindi_chars > len(text) * 0.3 else 'en'
    
    def speak(self, text):
        """Convert text to speech using Google TTS for natural voice"""
        if not text or len(text) < 2:
            return
        
        with self.tts_lock:
            try:
                self.is_speaking = True
                # Clean text
                clean_text = text.replace('✓', '').replace('✗', '').replace('🎤', '')
                clean_text = clean_text.replace('🤖', '').replace('🖐️', '').replace('💬', '').strip()
                
                if not clean_text:
                    self.is_speaking = False
                    return
                
                if GTTS_AVAILABLE:
                    # Use Google TTS for natural voice
                    lang = self.detect_language(clean_text)
                    tts = gTTS(text=clean_text, lang=lang, slow=False)
                    
                    # Save to temp file
                    temp_file = os.path.join(self.temp_dir, 'tts_audio.mp3')
                    tts.save(temp_file)
                    
                    # Play audio
                    pygame.mixer.music.load(temp_file)
                    pygame.mixer.music.play()
                    
                    # Wait for audio to finish
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    
                    # Cleanup
                    pygame.mixer.music.unload()
                    try:
                        os.remove(temp_file)
                    except:
                        pass
                else:
                    print(f"[No TTS] {clean_text}")
                
                self.is_speaking = False
            except Exception as e:
                self.is_speaking = False
                print(f"TTS Error: {e}")
    
    def speak_async(self, text):
        """Speak in background thread"""
        if text and len(text) > 1:
            threading.Thread(target=self.speak, args=(text,), daemon=True).start()
    
    def listen_once(self):
        """Listen for a single voice command"""
        if self.is_speaking:
            time.sleep(0.3)
            return None
        
        try:
            mic = sr.Microphone()
            with mic as source:
                audio = self.recognizer.listen(source, timeout=3, phrase_time_limit=10)
            
            # Try Hindi first, then English
            try:
                text = self.recognizer.recognize_google(audio, language="hi-IN")
            except:
                try:
                    text = self.recognizer.recognize_google(audio, language="en-US")
                except:
                    return None
            
            return text.lower()
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except Exception as e:
            if "NoneType" not in str(e):
                print(f"Listen error: {e}")
            return None
    
    def start_continuous_listening(self):
        """Start listening continuously"""
        self.listening = True
        self.listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.listen_thread.start()
    
    def stop_listening(self):
        """Stop listening"""
        self.listening = False
    
    def _listen_loop(self):
        """Continuous listening loop"""
        while self.listening:
            text = self.listen_once()
            if text:
                self.callback(text)
            time.sleep(0.1)


import json

class AIBrain:
    """Self-improving AI Assistant - Learns from user patterns"""
    
    def __init__(self):
        self.name = AI_NAME
        self.gemini_model = None
        self.api_key = "AIzaSyChfpq3Bs_lAHLF2me5XT51SRJsIwi74WU"
        
        # Self-learning data
        self.memory_file = "buddy_memory.json"
        self.user_patterns = {}  # Track what user asks frequently
        self.learned_commands = {}  # Custom commands learned
        self.user_preferences = {
            "language": "hindi",  # Preferred response language
            "response_style": "short",  # short/detailed
            "favorite_apps": [],  # Most used apps
        }
        self.session_stats = {
            "commands_executed": 0,
            "conversations": 0,
            "apps_opened": [],
        }
        
        # Load previous memory
        self.load_memory()
        
        if not self.api_key:
            try:
                with open('gemini_api_key.txt', 'r') as f:
                    self.api_key = f.read().strip()
            except:
                pass
        
        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.gemini_model = genai.GenerativeModel('gemini-2.0-flash')
                print(f"{AI_NAME} ready! Memory loaded.")
            except Exception as e:
                print(f"AI init error: {e}")
        
        # Conversation memory
        self.chat_history = []
    
    def load_memory(self):
        """Load learned patterns from file"""
        try:
            with open(self.memory_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.user_patterns = data.get('patterns', {})
                self.learned_commands = data.get('commands', {})
                self.user_preferences = data.get('preferences', self.user_preferences)
        except:
            pass  # First run, no memory yet
    
    def save_memory(self):
        """Save learned patterns to file"""
        try:
            data = {
                'patterns': self.user_patterns,
                'commands': self.learned_commands,
                'preferences': self.user_preferences,
            }
            with open(self.memory_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Memory save error: {e}")
    
    def learn_pattern(self, user_input, action_taken):
        """Learn from user's command patterns"""
        # Track frequency of commands
        key = user_input.lower().strip()
        if key in self.user_patterns:
            self.user_patterns[key]['count'] += 1
        else:
            self.user_patterns[key] = {'count': 1, 'action': action_taken}
        
        # Auto-save periodically
        if sum(p['count'] for p in self.user_patterns.values()) % 5 == 0:
            self.save_memory()
    
    def get_smart_suggestion(self, partial_input):
        """Suggest based on learned patterns"""
        partial = partial_input.lower()
        suggestions = []
        for pattern, data in self.user_patterns.items():
            if partial in pattern and data['count'] >= 2:
                suggestions.append((pattern, data['count']))
        return sorted(suggestions, key=lambda x: x[1], reverse=True)[:3]
    
    def get_frequent_commands(self, top_n=5):
        """Get most frequently used commands"""
        sorted_patterns = sorted(
            self.user_patterns.items(), 
            key=lambda x: x[1]['count'], 
            reverse=True
        )
        return sorted_patterns[:top_n]
    
    def update_preferences(self, key, value):
        """Update user preferences"""
        self.user_preferences[key] = value
        self.save_memory()
    
    def analyze_screen(self, question="What is on the screen?"):
        """Use AI to analyze the screen"""
        if not self.gemini_model:
            return "AI vision not available."
        
        try:
            screenshot = ImageGrab.grab()
            screenshot = screenshot.resize((800, 450))
            
            response = self.gemini_model.generate_content([
                f"""Screen dekho aur batao. Question: {question}
                Rules: Maximum 1-2 sentences. Short answer. Hindi me jawab do.""",
                screenshot
            ])
            return response.text
        except Exception as e:
            return f"Error: {e}"
    
    def chat(self, user_message, include_screen=False):
        """Smart conversation with learning"""
        if not self.gemini_model:
            return "AI not available."
        
        self.session_stats['conversations'] += 1
        
        try:
            # Get user's frequent patterns for context
            freq_cmds = self.get_frequent_commands(3)
            user_context = ""
            if freq_cmds:
                user_context = f"User often says: {', '.join([c[0] for c in freq_cmds])}. "
            
            # Minimal context for speed
            last_exchange = ""
            if self.chat_history:
                last = self.chat_history[-1]
                last_exchange = f"Last exchange: '{last['user']}' → '{last['ai']}'\n"
            
            prompt = f"""{last_exchange}{user_context}You are {self.name}, a smart AI assistant.
User: "{user_message}"
Rules: 1 SHORT sentence only. Hindi mein. Casual. Naam = {self.name}. Be helpful."""

            if include_screen:
                screenshot = ImageGrab.grab()
                screenshot = screenshot.resize((640, 360))
                response = self.gemini_model.generate_content([prompt, screenshot])
            else:
                response = self.gemini_model.generate_content(prompt)
            
            ai_response = response.text.strip()
            
            # Save to history (keep only last 3)
            self.chat_history.append({'user': user_message, 'ai': ai_response})
            if len(self.chat_history) > 3:
                self.chat_history.pop(0)
            
            return ai_response
        except Exception as e:
            return "Sorry, thodi problem hui."
    
    def process_command(self, text):
        """Process voice command and return action"""
        text_lower = text.lower().strip()
        
        # Command patterns
        commands = {
            # Click
            r'(click|क्लिक)': {'action': 'click'},
            r'(double click|डबल क्लिक)': {'action': 'double_click'},
            r'(right click|राइट क्लिक)': {'action': 'right_click'},
            
            # Scroll
            r'(scroll up|ऊपर स्क्रॉल|upar)': {'action': 'scroll', 'direction': 'up'},
            r'(scroll down|नीचे स्क्रॉल|niche)': {'action': 'scroll', 'direction': 'down'},
            
            # Type
            r'(type|लिखो|टाइप)\s+(.+)': {'action': 'type', 'text': 2},
            
            # Shortcuts
            r'(copy|कॉपी)': {'action': 'hotkey', 'keys': ['ctrl', 'c']},
            r'(paste|पेस्ट)': {'action': 'hotkey', 'keys': ['ctrl', 'v']},
            r'(cut|कट)': {'action': 'hotkey', 'keys': ['ctrl', 'x']},
            r'(undo|वापस)': {'action': 'hotkey', 'keys': ['ctrl', 'z']},
            r'(save|सेव)': {'action': 'hotkey', 'keys': ['ctrl', 's']},
            r'(select all|सब सेलेक्ट)': {'action': 'hotkey', 'keys': ['ctrl', 'a']},
            r'(close|बंद करो|क्लोज)': {'action': 'hotkey', 'keys': ['alt', 'f4']},
            r'(minimize|मिनिमाइज|छोटा)': {'action': 'hotkey', 'keys': ['win', 'down']},
            r'(maximize|मैक्सिमाइज|बड़ा)': {'action': 'hotkey', 'keys': ['win', 'up']},
            r'(switch window|स्विच)': {'action': 'hotkey', 'keys': ['alt', 'tab']},
            r'(new tab|नया टैब)': {'action': 'hotkey', 'keys': ['ctrl', 't']},
            r'(close tab|टैब बंद)': {'action': 'hotkey', 'keys': ['ctrl', 'w']},
            
            # Keys
            r'(enter|एंटर)': {'action': 'key', 'key': 'enter'},
            r'(escape|एस्केप)': {'action': 'key', 'key': 'escape'},
            r'(backspace|बैकस्पेस)': {'action': 'key', 'key': 'backspace'},
            r'(refresh|रिफ्रेश)': {'action': 'key', 'key': 'f5'},
            
            # Screenshot
            r'(screenshot|स्क्रीनशॉट)': {'action': 'screenshot'},
            
            # Apps - with more variations
            r'(notepad|नोटपैड)': {'action': 'open_app', 'app': 'notepad'},
            r'(calculator|कैलकुलेटर|calc)': {'action': 'open_app', 'app': 'calc'},
            r'(chrome|क्रोम|ब्राउज़र|browser)': {'action': 'open_app', 'app': 'start chrome'},
            r'(edge|एज)': {'action': 'open_app', 'app': 'start msedge'},
            r'(whatsapp|व्हाट्सएप|वाट्सएप)': {'action': 'open_app', 'app': 'start whatsapp:'},
            r'(explorer|एक्सप्लोरर|file manager|फाइल)': {'action': 'open_app', 'app': 'explorer'},
            r'(vs code|vscode|वीएस कोड|विजुअल स्टूडियो)': {'action': 'open_app', 'app': 'code'},
            r'(cmd|terminal|टर्मिनल|कमांड)': {'action': 'open_app', 'app': 'cmd'},
            r'(settings|सेटिंग)': {'action': 'open_app', 'app': 'ms-settings:'},
            r'(youtube|यूट्यूब)': {'action': 'open_url', 'url': 'https://youtube.com'},
            r'(google|गूगल)': {'action': 'open_url', 'url': 'https://google.com'},
            r'(spotify|स्पॉटिफाई)': {'action': 'open_app', 'app': 'start spotify:'},
            r'(telegram|टेलीग्राम)': {'action': 'open_app', 'app': 'start tg:'},
            
            # Volume
            r'(volume up|आवाज़ बढ़ाओ)': {'action': 'key', 'key': 'volumeup'},
            r'(volume down|आवाज़ कम)': {'action': 'key', 'key': 'volumedown'},
            r'(mute|म्यूट)': {'action': 'key', 'key': 'volumemute'},
            
            # Help
            r'(help|मदद|हेल्प)': {'action': 'help'},
            
            # Stop
            r'(stop|रुको|बस|bas)': {'action': 'stop'},
            
            # Hand control
            r'(hand control|हैंड|gesture|जेस्चर)': {'action': 'toggle_hand'},
            
            # Stats & Learning
            r'(stats|statistics|स्टैट्स)': {'action': 'show_stats'},
            r'(kya seekha|what learned|सीखा क्या)': {'action': 'show_learned'},
        }
        
        # Check learned custom commands first
        for trigger, action_data in self.learned_commands.items():
            if trigger in text_lower:
                return action_data
        
        # Try to match built-in commands
        for pattern, action in commands.items():
            match = re.search(pattern, text_lower)
            if match:
                result = action.copy()
                if 'text' in result and isinstance(result['text'], int):
                    result['text'] = match.group(result['text'])
                return result
        
        # No command matched - use AI for natural conversation
        return {'action': 'chat', 'message': text}


class PCController:
    """Smart PC Controller with learning capabilities"""
    
    def __init__(self, ai_brain, status_callback=None):
        self.ai_brain = ai_brain
        self.status_callback = status_callback
        self.hand_controller = HandController(status_callback)
        self.action_history = []  # Track recent actions
    
    def log(self, message):
        print(message)
        if self.status_callback:
            self.status_callback(message)
    
    def execute(self, command, original_text=""):
        """Execute a command and learn from it"""
        action = command.get('action', 'unknown')
        
        # Track stats
        self.ai_brain.session_stats['commands_executed'] += 1
        
        # Learn pattern if we have original text
        if original_text and action != 'chat':
            self.ai_brain.learn_pattern(original_text, action)
        
        try:
            if action == 'click':
                pyautogui.click()
                self.log("✓ Click")
                return "Done!"
            
            elif action == 'double_click':
                pyautogui.doubleClick()
                self.log("✓ Double click")
                return "Done!"
            
            elif action == 'right_click':
                pyautogui.rightClick()
                self.log("✓ Right clicked")
                return "Right click done"
            
            elif action == 'scroll':
                direction = command.get('direction', 'down')
                amount = 5 if direction == 'up' else -5
                pyautogui.scroll(amount)
                self.log(f"✓ Scrolled {direction}")
                return f"Scrolled {direction}"
            
            elif action == 'type':
                text = command.get('text', '')
                pyautogui.typewrite(text, interval=0.05)
                self.log(f"✓ Typed: {text}")
                return f"Typed: {text}"
            
            elif action == 'hotkey':
                keys = command.get('keys', [])
                pyautogui.hotkey(*keys)
                self.log(f"✓ Pressed: {'+'.join(keys)}")
                return "Done"
            
            elif action == 'key':
                key = command.get('key', '')
                pyautogui.press(key)
                self.log(f"✓ Pressed: {key}")
                return "Done"
            
            elif action == 'screenshot':
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"screenshot_{timestamp}.png"
                screenshot = pyautogui.screenshot()
                screenshot.save(filename)
                self.log(f"✓ Screenshot saved: {filename}")
                return "Screenshot saved!"
            
            elif action == 'open_app':
                app = command.get('app', '')
                try:
                    if app.startswith('ms-'):
                        os.startfile(app)
                    else:
                        subprocess.Popen(app, shell=True)
                    self.log(f"✓ Opened: {app}")
                    return f"खोल दिया!"
                except Exception as e:
                    return f"Could not open {app}"
            
            elif action == 'open_url':
                url = command.get('url', '')
                try:
                    import webbrowser
                    webbrowser.open(url)
                    self.log(f"✓ Opened: {url}")
                    return "खोल दिया!"
                except Exception as e:
                    return f"Could not open {url}"
            
            elif action == 'toggle_hand':
                if self.hand_controller.running:
                    self.hand_controller.stop()
                    return "Hand control बंद"
                else:
                    self.hand_controller.start()
                    return "Hand control चालू!"
            
            elif action == 'chat':
                message = command.get('message', '')
                self.log(f"🤖 Processing...")
                
                # Ask AI if this is a command
                if self.ai_brain.gemini_model:
                    try:
                        action_check = self.ai_brain.gemini_model.generate_content(
                            f""""{message}" - Is this asking to open app/do action? Reply ONE word:
OPEN_WHATSAPP/OPEN_YOUTUBE/OPEN_CHROME/OPEN_NOTEPAD/OPEN_CALCULATOR/OPEN_EDGE/OPEN_EXPLORER/OPEN_VSCODE/MINIMIZE/MAXIMIZE/CLOSE_WINDOW/SCREENSHOT/CHAT"""
                        )
                        ai_action = action_check.text.strip().upper().split()[0]
                        
                        # Execute if it's a command
                        if ai_action == 'OPEN_WHATSAPP':
                            os.system('start whatsapp:')
                            return "WhatsApp खोल रहा हूँ!"
                        elif ai_action == 'OPEN_YOUTUBE':
                            import webbrowser
                            webbrowser.open('https://youtube.com')
                            return "YouTube खोल रहा हूँ!"
                        elif ai_action == 'OPEN_CHROME':
                            os.system('start chrome')
                            return "Chrome खोल रहा हूँ!"
                        elif ai_action == 'OPEN_NOTEPAD':
                            subprocess.Popen('notepad', shell=True)
                            return "Notepad खोल दिया!"
                        elif ai_action == 'OPEN_CALCULATOR':
                            subprocess.Popen('calc', shell=True)
                            return "Calculator खोल दिया!"
                        elif ai_action == 'OPEN_SETTINGS':
                            os.startfile('ms-settings:')
                            return "Settings खोल दी!"
                        elif ai_action == 'OPEN_EXPLORER':
                            subprocess.Popen('explorer', shell=True)
                            return "File Explorer खोल दिया!"
                        elif ai_action == 'OPEN_VSCODE':
                            subprocess.Popen('code', shell=True)
                            return "VS Code खोल दिया!"
                        elif ai_action == 'OPEN_SPOTIFY':
                            os.system('start spotify:')
                            return "Spotify खोल रहा हूँ!"
                        elif ai_action == 'OPEN_TELEGRAM':
                            os.system('start tg:')
                            return "Telegram खोल रहा हूँ!"
                        elif ai_action == 'MINIMIZE':
                            pyautogui.hotkey('win', 'down')
                            return "Window minimize कर दी!"
                        elif ai_action == 'MAXIMIZE':
                            pyautogui.hotkey('win', 'up')
                            return "Window maximize कर दी!"
                        elif ai_action == 'CLOSE_WINDOW':
                            pyautogui.hotkey('alt', 'f4')
                            return "Window बंद कर दी!"
                        elif ai_action == 'SCREENSHOT':
                            timestamp = time.strftime("%Y%m%d_%H%M%S")
                            pyautogui.screenshot().save(f"screenshot_{timestamp}.png")
                            return "Screenshot ले लिया!"
                    except:
                        pass
                
                # If not a command, have a conversation
                screen_keywords = ['dekh', 'screen', 'dikhao', 'kya hai', 'what', 'show', 'see', 'look']
                needs_screen = any(kw in message.lower() for kw in screen_keywords)
                
                response = self.ai_brain.chat(message, include_screen=needs_screen)
                self.log(f"AI: {response}")
                # Learn from this interaction
                self.ai_brain.learn_pattern(message, 'chat')
                
                return response
            
            elif action == 'help':
                freq = self.ai_brain.get_frequent_commands(3)
                freq_text = ""
                if freq:
                    freq_text = f"\n\n📊 Aap sabse zyada use karte ho: {', '.join([c[0] for c in freq])}"
                return f"""Main {AI_NAME} hoon! Madad:
• Apps: WhatsApp, YouTube, Chrome
• Click, Scroll, Copy, Paste
• Screenshot, Minimize, Close
• Hand control
• Stats - mere statistics dekho
• Kuch bhi pucho!{freq_text}"""
            
            elif action == 'show_stats':
                stats = self.ai_brain.session_stats
                patterns = len(self.ai_brain.user_patterns)
                return f"📊 Stats: {stats['commands_executed']} commands, {stats['conversations']} chats, {patterns} patterns seekhe!"
            
            elif action == 'show_learned':
                freq = self.ai_brain.get_frequent_commands(5)
                if freq:
                    items = [f"{c[0]} ({c[1]['count']}x)" for c in freq]
                    return f"📚 Seekha: {', '.join(items)}"
                return "Abhi tak kuch nahi seekha, baat karte raho!"
            
            elif action == 'stop':
                # Save memory before stopping
                self.ai_brain.save_memory()
                return "STOP"
            
            else:
                return "Samjha nahi, phir se bolo"
                
        except Exception as e:
            self.log(f"✗ Error: {e}")
            return "Kuch gadbad hui"


class AIPCControllerGUI:
    """Main GUI application"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(f"🤖 {AI_NAME} - AI Assistant")
        self.root.geometry("550x650")
        self.root.configure(bg='#1a1a2e')
        
        self.ai_brain = AIBrain()
        self.controller = PCController(self.ai_brain, self.log_message)
        self.voice_assistant = VoiceAssistant(self.on_voice_command)
        
        self.listening = False
        self.create_ui()
    
    def create_ui(self):
        # Title
        title = tk.Label(self.root, text=f"🤖 {AI_NAME}", font=('Helvetica', 28, 'bold'),
                        bg='#1a1a2e', fg='#00ff88')
        title.pack(pady=15)
        
        subtitle = tk.Label(self.root, text="Voice + Vision + Hand Gesture Control",
                           font=('Helvetica', 11), bg='#1a1a2e', fg='#888888')
        subtitle.pack()
        
        # Status
        status_frame = tk.Frame(self.root, bg='#1a1a2e')
        status_frame.pack(pady=10)
        
        self.status_indicator = tk.Label(status_frame, text="●", font=('Helvetica', 20),
                                         bg='#1a1a2e', fg='#666666')
        self.status_indicator.pack(side='left', padx=5)
        
        self.status_label = tk.Label(status_frame, text="Ready", font=('Helvetica', 12),
                                     bg='#1a1a2e', fg='white')
        self.status_label.pack(side='left')
        
        # Main buttons
        btn_frame = tk.Frame(self.root, bg='#1a1a2e')
        btn_frame.pack(pady=15)
        
        self.listen_btn = tk.Button(btn_frame, text="🎤 Start Voice", font=('Helvetica', 14, 'bold'),
                                    bg='#00ff88', fg='black', padx=20, pady=10,
                                    command=self.toggle_listening, cursor='hand2')
        self.listen_btn.pack(side='left', padx=5)
        
        self.hand_btn = tk.Button(btn_frame, text="🖐️ Hand Control", font=('Helvetica', 14, 'bold'),
                                  bg='#ff8800', fg='black', padx=20, pady=10,
                                  command=self.toggle_hand_control, cursor='hand2')
        self.hand_btn.pack(side='left', padx=5)
        
        # Quick commands
        quick_frame = tk.LabelFrame(self.root, text="Quick Actions", font=('Helvetica', 10),
                                    bg='#1a1a2e', fg='white', padx=10, pady=10)
        quick_frame.pack(pady=10, padx=20, fill='x')
        
        quick_commands = [
            ("Click", lambda: self.execute_quick({'action': 'click'})),
            ("Right Click", lambda: self.execute_quick({'action': 'right_click'})),
            ("Scroll ↑", lambda: self.execute_quick({'action': 'scroll', 'direction': 'up'})),
            ("Scroll ↓", lambda: self.execute_quick({'action': 'scroll', 'direction': 'down'})),
            ("📷 Screenshot", lambda: self.execute_quick({'action': 'screenshot'})),
            ("🔍 See Screen", lambda: self.execute_quick({'action': 'chat', 'message': 'screen pe kya hai'})),
        ]
        
        for i, (text, cmd) in enumerate(quick_commands):
            btn = tk.Button(quick_frame, text=text, command=cmd, bg='#333355', fg='white',
                           padx=8, pady=5, cursor='hand2')
            btn.grid(row=i//3, column=i%3, padx=4, pady=4, sticky='ew')
        
        quick_frame.columnconfigure(0, weight=1)
        quick_frame.columnconfigure(1, weight=1)
        quick_frame.columnconfigure(2, weight=1)
        
        # Chat input
        chat_frame = tk.LabelFrame(self.root, text="💬 Chat with AI (Type anything!)", font=('Helvetica', 10),
                                   bg='#1a1a2e', fg='white', padx=10, pady=10)
        chat_frame.pack(pady=10, padx=20, fill='x')
        
        self.chat_entry = tk.Entry(chat_frame, font=('Helvetica', 12), bg='#333355', fg='white',
                                   insertbackground='white')
        self.chat_entry.pack(side='left', fill='x', expand=True, padx=(0, 10))
        self.chat_entry.bind('<Return>', self.send_chat)
        
        send_btn = tk.Button(chat_frame, text="Send", command=self.send_chat, bg='#00ff88',
                            fg='black', padx=15)
        send_btn.pack(side='right')
        
        # Log area
        log_frame = tk.LabelFrame(self.root, text="Activity Log", font=('Helvetica', 10),
                                  bg='#1a1a2e', fg='white', padx=10, pady=10)
        log_frame.pack(pady=10, padx=20, fill='both', expand=True)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=12, font=('Consolas', 10),
                                                   bg='#0d0d1a', fg='#00ff88', insertbackground='white')
        self.log_text.pack(fill='both', expand=True)
        
        # Instructions
        tk.Label(self.root, text=f"💡 {AI_NAME} se baat karo - Hindi ya English!",
                font=('Helvetica', 10), bg='#1a1a2e', fg='#666666').pack(pady=5)
        
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        # Initial logs
        self.log_message(f"🚀 {AI_NAME} Ready!")
        self.log_message("💬 Mujhse kuch bhi pucho!")
        if MEDIAPIPE_AVAILABLE:
            self.log_message("🖐️ Hand control available")
    
    def log_message(self, message):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert('end', f"[{timestamp}] {message}\n")
        self.log_text.see('end')
    
    def toggle_listening(self):
        if not self.listening:
            self.listening = True
            self.listen_btn.config(text="🔴 Listening...", bg='#ff4444')
            self.status_indicator.config(fg='#00ff88')
            self.status_label.config(text="Listening...")
            self.voice_assistant.start_continuous_listening()
            self.log_message("🎤 Voice started - Bolo!")
        else:
            self.listening = False
            self.listen_btn.config(text="🎤 Start Voice", bg='#00ff88')
            self.status_indicator.config(fg='#666666')
            self.status_label.config(text="Stopped")
            self.voice_assistant.stop_listening()
            self.log_message("⏹ Voice stopped")
    
    def toggle_hand_control(self):
        if self.controller.hand_controller.running:
            self.controller.hand_controller.stop()
            self.hand_btn.config(text="🖐️ Hand Control", bg='#ff8800')
        else:
            self.controller.hand_controller.start()
            self.hand_btn.config(text="🖐️ Stop Hand", bg='#ff4444')
    
    def on_voice_command(self, text):
        self.log_message(f"🎤 \"{text}\"")
        self.status_label.config(text="Processing...")
        
        command = self.ai_brain.process_command(text)
        result = self.controller.execute(command, original_text=text)
        
        if result and result != "STOP":
            self.voice_assistant.speak_async(result)
        
        if result == "STOP":
            self.toggle_listening()
        
        self.status_label.config(text="Listening...")
    
    def send_chat(self, event=None):
        text = self.chat_entry.get().strip()
        if text:
            self.chat_entry.delete(0, 'end')
            self.log_message(f"You: {text}")
            
            command = self.ai_brain.process_command(text)
            result = self.controller.execute(command, original_text=text)
            
            if result:
                self.log_message(f"{AI_NAME}: {result}")
                self.voice_assistant.speak_async(result)
    
    def execute_quick(self, command):
        result = self.controller.execute(command, original_text="quick_button")
        if result:
            self.voice_assistant.speak_async(result)
    
    def on_close(self):
        # Save learned patterns before closing
        self.ai_brain.save_memory()
        self.log_message("💾 Memory saved!")
        self.voice_assistant.stop_listening()
        self.controller.hand_controller.stop()
        self.root.destroy()
    
    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    print(f"\n{'='*40}")
    print(f"  🤖 {AI_NAME} - Self-Learning AI")
    print(f"{'='*40}\n")
    
    app = AIPCControllerGUI()
    app.run()
