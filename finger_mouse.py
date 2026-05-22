import cv2
import time
import numpy as np
import pyautogui
import mediapipe as mp

from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class AdvancedFingerMouse:
    def __init__(self):
        # ================= CAMERA =================
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            raise RuntimeError("Webcam not detected")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        # ================= PYAUTOGUI =================
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0

        self.screen_w, self.screen_h = pyautogui.size()

        # ================= CURSOR SETTINGS =================
        self.smooth_factor = 0.25
        self.move_speed = 1800
        self.drag_mode = False

        self.prev_x = 0
        self.prev_y = 0

        # Dead zone
        self.zone = {
            "left": 0.35,
            "right": 0.65,
            "top": 0.35,
            "bottom": 0.65
        }

        # ================= CLICK SETTINGS =================
        self.click_cooldown = 0.4
        self.last_click = 0

        self.scroll_cooldown = 0.15
        self.last_scroll = 0

        # ================= SMOOTHING =================
        self.speed_x = deque(maxlen=5)
        self.speed_y = deque(maxlen=5)

        self.finger_memory = {
            finger: deque(maxlen=5)
            for finger in ["thumb", "index", "middle", "ring", "pinky"]
        }

        # ================= MEDIAPIPE =================
        base_options = python.BaseOptions(
            model_asset_path="hand_landmarker.task"
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.6,
            min_hand_presence_confidence=0.6
        )

        self.detector = vision.HandLandmarker.create_from_options(options)

        self.start_time = time.time()
        self.prev_frame = time.time()

    # ==========================================================
    # Finger Detection
    # ==========================================================
    def is_finger_up(self, lm, tip, pip):
        return lm[tip].y < lm[pip].y - 0.01

    def detect_fingers(self, lm):
        thumb = lm[4].x < lm[3].x

        fingers = {
            "thumb": thumb,
            "index": self.is_finger_up(lm, 8, 6),
            "middle": self.is_finger_up(lm, 12, 10),
            "ring": self.is_finger_up(lm, 16, 14),
            "pinky": self.is_finger_up(lm, 20, 18),
        }

        return self.smooth_fingers(fingers)

    def smooth_fingers(self, fingers):
        result = {}

        for finger, state in fingers.items():
            self.finger_memory[finger].append(state)

            votes = sum(self.finger_memory[finger])

            result[finger] = votes > len(self.finger_memory[finger]) // 2

        return result

    # ==========================================================
    # Distance
    # ==========================================================
    def distance(self, p1, p2):
        return np.hypot(p1.x - p2.x, p1.y - p2.y)

    # ==========================================================
    # Cursor Movement
    # ==========================================================
    def move_cursor(self, x, y, dt):
        dx = dy = 0

        # Horizontal
        if x < self.zone["left"]:
            power = (self.zone["left"] - x) / self.zone["left"]
            dx = -power * self.move_speed

        elif x > self.zone["right"]:
            power = (x - self.zone["right"]) / (1 - self.zone["right"])
            dx = power * self.move_speed

        # Vertical
        if y < self.zone["top"]:
            power = (self.zone["top"] - y) / self.zone["top"]
            dy = -power * self.move_speed

        elif y > self.zone["bottom"]:
            power = (y - self.zone["bottom"]) / (1 - self.zone["bottom"])
            dy = power * self.move_speed

        self.speed_x.append(dx)
        self.speed_y.append(dy)

        avg_dx = int(sum(self.speed_x) / len(self.speed_x) * dt)
        avg_dy = int(sum(self.speed_y) / len(self.speed_y) * dt)

        if avg_dx or avg_dy:
            pyautogui.moveRel(avg_dx, avg_dy)

        return avg_dx, avg_dy

    # ==========================================================
    # Gesture Actions
    # ==========================================================
    def handle_gestures(self, lm, fingers):
        action = ""

        thumb = lm[4]
        index = lm[8]
        middle = lm[12]

        # ================= LEFT CLICK =================
        pinch_index = self.distance(thumb, index)

        if pinch_index < 0.04:
            if time.time() - self.last_click > self.click_cooldown:
                pyautogui.click()
                self.last_click = time.time()
                action = "Left Click"

        # ================= RIGHT CLICK =================
        pinch_middle = self.distance(thumb, middle)

        if pinch_middle < 0.04:
            if time.time() - self.last_click > self.click_cooldown:
                pyautogui.rightClick()
                self.last_click = time.time()
                action = "Right Click"

        # ================= DRAG MODE =================
        all_up = all(fingers.values())

        if all_up and not self.drag_mode:
            pyautogui.mouseDown()
            self.drag_mode = True
            action = "Drag Start"

        elif not all_up and self.drag_mode:
            pyautogui.mouseUp()
            self.drag_mode = False
            action = "Drag Stop"

        # ================= SCROLL =================
        only_index = (
            fingers["index"]
            and not fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
        )

        if only_index:
            if time.time() - self.last_scroll > self.scroll_cooldown:
                pyautogui.scroll(80)
                self.last_scroll = time.time()
                action = "Scroll Up"

        only_middle = (
            fingers["middle"]
            and not fingers["index"]
            and not fingers["ring"]
            and not fingers["pinky"]
        )

        if only_middle:
            if time.time() - self.last_scroll > self.scroll_cooldown:
                pyautogui.scroll(-80)
                self.last_scroll = time.time()
                action = "Scroll Down"

        return action

    # ==========================================================
    # Draw UI
    # ==========================================================
    def draw_ui(self, frame, fingers, action, fps):
        h, w, _ = frame.shape

        # Dead zone box
        cv2.rectangle(
            frame,
            (int(w * self.zone["left"]), int(h * self.zone["top"])),
            (int(w * self.zone["right"]), int(h * self.zone["bottom"])),
            (0, 255, 255),
            2
        )

        # Finger status
        y = 40

        for finger, state in fingers.items():
            color = (0, 255, 0) if state else (0, 0, 255)

            cv2.putText(
                frame,
                f"{finger.upper()} : {'UP' if state else 'DOWN'}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            y += 28

        # Action
        cv2.putText(
            frame,
            f"ACTION : {action}",
            (20, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        # FPS
        cv2.putText(
            frame,
            f"FPS : {fps}",
            (20, y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    # ==========================================================
    # MAIN LOOP
    # ==========================================================
    def run(self):
        while True:
            ok, frame = self.cap.read()

            if not ok:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            now = time.time()

            dt = min(0.05, max(0.001, now - self.prev_frame))

            self.prev_frame = now

            fps = int(1 / dt)

            timestamp = int((now - self.start_time) * 1000)

            result = self.detector.detect_for_video(mp_image, timestamp)

            action = "Idle"

            fingers = {
                "thumb": False,
                "index": False,
                "middle": False,
                "ring": False,
                "pinky": False
            }

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]

                fingers = self.detect_fingers(lm)

                # Move cursor using index finger
                index_tip = lm[8]

                self.move_cursor(index_tip.x, index_tip.y, dt)

                # Actions
                action = self.handle_gestures(lm, fingers)

                # Draw landmarks
                for point in lm:
                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            self.draw_ui(frame, fingers, action, fps)

            cv2.imshow("Advanced AI Finger Mouse", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break

        # Cleanup
        if self.drag_mode:
            pyautogui.mouseUp()

        self.detector.close()
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        AdvancedFingerMouse().run()

    except Exception as e:
        print(f"Error : {e}")