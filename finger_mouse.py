import cv2
import mediapipe as mp
import pyautogui
import time
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FingerMouse:
    def __init__(self):
        # Initialize Webcam
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam. Check camera permissions.")
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # PyAutoGUI Settings
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0

        # Cursor movement settings
        self.smoothing_alpha = 0.3
        self.speed_gain_y = 1200.0
        self.speed_gain_x = 1200.0

        # Dead-zone (stop area)
        self.zone_top = 0.35
        self.zone_bottom = 0.65
        self.zone_left = 0.35
        self.zone_right = 0.65

        self.speed_buffer_y = deque(maxlen=5)
        self.speed_buffer_x = deque(maxlen=5)
        self.smoothed_speed_y = 0.0
        self.smoothed_speed_x = 0.0

        # Pinch threshold
        self.pinch_thresh_min = 0.035
        self.pinch_factor = 0.75

        # Mouse hold state
        self.holding_mouse = False

        # Click cooldown
        self.last_click_time = 0
        self.click_cooldown = 0.4

        # Finger smoothing buffers
        self.finger_buffers = {
            "thumb": deque(maxlen=5),
            "index": deque(maxlen=5),
            "middle": deque(maxlen=5),
            "ring": deque(maxlen=5),
            "pinky": deque(maxlen=5),
        }

        # Load MediaPipe Model
        base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.start_time = time.time()
        self.prev_time = self.start_time

    def finger_direction(self, lm, tip, pip):
        try:
            # Calculate the distance between the tip and the joint
            dx = lm[tip].x - lm[pip].x
            dy = lm[tip].y - lm[pip].y
            
            # We use abs() to see which movement is more dominant (X or Y)
            if abs(dx) > abs(dy):
                # Finger is more horizontal than vertical
                return "LEFT" if dx < -0.02 else "RIGHT" if dx > 0.02 else "STILL"
            else:
                # Finger is more vertical than horizontal
                return "UP" if dy < -0.02 else "DOWN" if dy > 0.02 else "STILL"
        except Exception:
            return "STILL"


    def detect_fingers(self, lm, handedness_name=None):
        try:
            # Now we get directions instead of just 'up'
            results = {
                "index": self.finger_direction(lm, 8, 6),
                "middle": self.finger_direction(lm, 12, 10),
                "ring": self.finger_direction(lm, 16, 14),
                "pinky": self.finger_direction(lm, 20, 18),
            }

            # Thumb is special (it moves differently)
            thumb_dist = ((lm[4].x - lm[2].x) ** 2 + (lm[4].y - lm[2].y) ** 2) ** 0.5
            thumb_side = lm[4].x - lm[2].x
            
            # For simplicity, we'll keep thumb as UP/DOWN or STILL
            if thumb_dist > 0.05:
                if handedness_name and handedness_name.lower().startswith("right"):
                    results["thumb"] = "UP" if thumb_side < -0.01 else "STILL"
                elif handedness_name and handedness_name.lower().startswith("left"):
                    results["thumb"] = "UP" if thumb_side > 0.01 else "STILL"
                else:
                    results["thumb"] = "UP"
            else:
                results["thumb"] = "STILL"

            return results
        except Exception:
            return {"thumb": "STILL", "index": "STILL", "middle": "STILL", "ring": "STILL", "pinky": "STILL"}

    def smooth_fingers(self, states):
        out = {}
        for k, v in states.items():
            # Add the current direction (e.g., "UP") to the buffer
            self.finger_buffers[k].append(v)
            
            # Count how many times each direction appeared in the last 5 frames
            # Example: ["UP", "UP", "UP", "STILL", "UP"]
            counts = {}
            for direction in self.finger_buffers[k]:
                counts[direction] = counts.get(direction, 0) + 1
            
            # Find the direction that appeared most often (the "Mode")
            most_common_direction = max(counts, key=counts.get)
            out[k] = most_common_direction
            
        return out


    def dynamic_pinch_thresh(self, lm):
        try:
            scale = ((lm[5].x - lm[17].x) ** 2 + (lm[5].y - lm[17].y) ** 2) ** 0.5
            return max(self.pinch_thresh_min, self.pinch_factor * scale)
        except Exception:
            return self.pinch_thresh_min

    def compute_velocity(self, x_norm, y_norm, dt):
        # Vertical movement
        if y_norm < self.zone_top:
            deflect_y = (self.zone_top - y_norm) / self.zone_top
            target_speed_y = -self.speed_gain_y * deflect_y
            status_y = "Up"
        elif y_norm > self.zone_bottom:
            deflect_y = (y_norm - self.zone_bottom) / (1.0 - self.zone_bottom)
            target_speed_y = self.speed_gain_y * deflect_y
            status_y = "Down"
        else:
            target_speed_y = 0.0
            status_y = "StopY"

        self.smoothed_speed_y = (1 - self.smoothing_alpha) * self.smoothed_speed_y + self.smoothing_alpha * target_speed_y
        self.speed_buffer_y.append(self.smoothed_speed_y)
        avg_speed_y = sum(self.speed_buffer_y) / max(1, len(self.speed_buffer_y))
        dy = int(avg_speed_y * dt)

        # Horizontal movement
        if x_norm < self.zone_left:
            deflect_x = (self.zone_left - x_norm) / self.zone_left
            target_speed_x = -self.speed_gain_x * deflect_x
            status_x = "Left"
        elif x_norm > self.zone_right:
            deflect_x = (x_norm - self.zone_right) / (1.0 - self.zone_right)
            target_speed_x = self.speed_gain_x * deflect_x
            status_x = "Right"
        else:
            target_speed_x = 0.0
            status_x = "StopX"

        self.smoothed_speed_x = (1 - self.smoothing_alpha) * self.smoothed_speed_x + self.smoothing_alpha * target_speed_x
        self.speed_buffer_x.append(self.smoothed_speed_x)
        avg_speed_x = sum(self.speed_buffer_x) / max(1, len(self.speed_buffer_x))
        dx = int(avg_speed_x * dt)

        if status_x.startswith("Stop") and status_y.startswith("Stop"):
            status = "Stopped"
        else:
            status = f"Moving {status_y}+{status_x}"

        return dx, dy, status

    def run(self):
        print("🚀 Starting the run loop...")
        first_run = True # Flag to ensure window opens once before checking for closure
        
        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("❌ Error: Could not read frame from camera")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            
            now = time.time()
            timestamp_ms = int((now - self.start_time) * 1000)
            dt = min(0.05, max(1e-3, now - self.prev_time))
            self.prev_time = now

            try:
                result = self.detector.detect_for_video(mp_image, timestamp_ms)
            except Exception as e:
                print(f"❌ AI Detection Error: {e}")
                break

            status_action = ""
            status = "No Hand"
            dx_pixels = 0
            dy_pixels = 0

            if result and result.hand_landmarks:
                lm = result.hand_landmarks[0]
                handedness_name = None
                try:
                    if result.handedness and result.handedness[0]:
                        handedness_name = result.handedness[0][0].category_name
                except Exception:
                    handedness_name = None

                idx = lm[8]
                x_px, y_px = int(idx.x * w), int(idx.y * h)
                cv2.circle(frame, (x_px, y_px), 6, (0, 255, 0), -1)

                # Draw Boundaries
                y_top, y_bottom = int(self.zone_top * h), int(self.zone_bottom * h)
                x_left, x_right = int(self.zone_left * w), int(self.zone_right * w)
                cv2.line(frame, (0, y_top), (w, y_top), (0, 255, 255), 2)
                cv2.line(frame, (0, y_bottom), (w, y_bottom), (0, 255, 255), 2)
                cv2.line(frame, (x_left, 0), (x_left, h), (0, 255, 255), 2)
                cv2.line(frame, (x_right, 0), (x_right, h), (0, 255, 255), 2)

                # Detect and Smooth Fingers
                finger_states = self.detect_fingers(lm, handedness_name)
                smooth_states = self.smooth_fingers(finger_states)

                # UI Text for fingers
                info_y = 70
                for name, direction in [
                    ("Thumb", smooth_states["thumb"]),
                    ("Index", smooth_states["index"]),
                    ("Middle", smooth_states["middle"]),
                    ("Ring", smooth_states["ring"]),
                    ("Pinky", smooth_states["pinky"]),
                ]:
                    # Change color based on whether the finger is moving
                    color = (0, 255, 0) if direction != "STILL" else (0, 0, 255)
                    cv2.putText(frame, f"{name}: {direction}",
                                (20, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    info_y += 24


                # Handle Mouse Hold (All 5 fingers must be pointing "UP")
                # We check if every finger in smooth_states is exactly equal to "UP"
                all_fingers_up = all(state == "UP" for state in smooth_states.values())

                if all_fingers_up:
                    if not self.holding_mouse:
                        try:
                            pyautogui.mouseDown()
                            self.holding_mouse = True
                            status_action = "Mouse HOLD (5 Fingers UP)"
                        except Exception: 
                            pass
                    else:
                        status_action = "Holding..."
                else:
                    if self.holding_mouse:
                        try:
                            pyautogui.mouseUp()
                            self.holding_mouse = False
                            status_action = "Mouse Released"
                        except Exception: 
                            pass


                # Handle Mouse Click (Thumb + Middle)
                thumb_tip, middle_tip = lm[4], lm[12]
                dm = ((thumb_tip.x - middle_tip.x) ** 2 + (thumb_tip.y - middle_tip.y) ** 2) ** 0.5
                pth = self.dynamic_pinch_thresh(lm)
                if dm < pth and (time.time() - self.last_click_time > self.click_cooldown):
                    try:
                        pyautogui.click()
                        self.last_click_time = time.time()
                        status_action = "Click (Thumb+Middle)"
                    except Exception: pass

                dx_pixels, dy_pixels, status = self.compute_velocity(idx.x, idx.y, dt)

            # Move Cursor
            try:
                if dx_pixels != 0 or dy_pixels != 0:
                    pyautogui.moveRel(dx_pixels, dy_pixels)
            except Exception: pass

            # UI Overlays
            cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 220, 255), 2)
            if status_action:
                cv2.putText(frame, status_action, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 180), 2)

            # --- FIX FOR ISSUE #21: Window Closure Detection ---
            # Check if window is closed BEFORE calling imshow to prevent instant recreation
            if not first_run:
                if cv2.getWindowProperty("Finger Mouse - 5 Fingers Hold", cv2.WND_PROP_VISIBLE) < 1:
                    print("🚪 Window closed by user. Exiting...")
                    break
            
            cv2.imshow("Finger Mouse - 5 Fingers Hold", frame)
            first_run = False
            # --- END FIX ---

            # ESC Key to exit
            if (cv2.waitKey(1) & 0xFF) == 27:
                print("⌨️ ESC key pressed. Exiting...")
                break

        # Cleanup
        if self.holding_mouse:
            try: pyautogui.mouseUp()
            except Exception: pass
        self.detector.close()
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        app = FingerMouse()
        app.run()
    except Exception as e:
        print("Error:", e)
