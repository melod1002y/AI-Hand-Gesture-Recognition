
import cv2
import mediapipe as mp
import time
import numpy as np
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==============================
# 1. AI Model Configuration
# ==============================

model_path = Path(__file__).parent / "gesture_recognizer.task"

options = vision.GestureRecognizerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ==============================
# 2. Smart Device Settings
# ==============================

power = False
power_level = 50
light = False

modes = ["Normal", "Eco", "Performance"]
mode_index = 0

last_action = "System Ready"

# Gesture stabilization
candidate = "None"
candidate_since = time.monotonic()
last_triggered = None

HOLD_TIME = 0.6
CONFIDENCE_THRESHOLD = 0.7

# ==============================
# 3. Gesture Control
# ==============================

def control_device(gesture):

    global power, power_level
    global light, mode_index, last_action

    if gesture == "Open_Palm":
        power = True
        last_action = "Device Started"

    elif gesture == "Closed_Fist":
        power = False
        last_action = "Device Stopped"

    elif gesture == "Thumb_Up" and power:
        power_level = min(100, power_level + 10)
        last_action = "Power Increased"

    elif gesture == "Thumb_Down" and power:
        power_level = max(0, power_level - 10)
        last_action = "Power Decreased"

    elif gesture == "Victory" and power:
        mode_index = (mode_index + 1) % len(modes)
        last_action = "Mode Changed"

    elif gesture == "Pointing_Up":
        light = not light
        last_action = "Light Toggled"

    elif gesture == "ILoveYou":
        power = False
        power_level = 50
        light = False
        mode_index = 0
        last_action = "System Reset"

# ==============================
# 4. Interface Drawing
# ==============================

def draw_text(img, text, x, y,
              size=0.6,
              color=(230, 230, 230),
              thickness=1):

    cv2.putText(
        img, text, (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size, color, thickness,
        cv2.LINE_AA
    )


def draw_dashboard(gesture, confidence,
                   fps, inference_ms, progress):

    panel = np.full(
        (640, 420, 3),
        (35, 25, 18),
        dtype=np.uint8
    )

    cyan = (255, 210, 70)
    green = (100, 240, 100)
    gray = (150, 150, 150)

    draw_text(
        panel, "AI SMART CONTROL",
        20, 35, 0.8, cyan, 2
    )

    draw_text(
        panel, "Touchless Interaction System",
        20, 62, 0.5, gray
    )

    cv2.line(
        panel, (20, 78), (400, 78),
        (80, 80, 80), 1
    )

    # Device status
    draw_text(panel, "DEVICE STATUS", 20, 110)

    status = "ONLINE" if power else "OFFLINE"
    status_color = green if power else gray

    draw_text(
        panel, status,
        20, 145, 1.0, status_color, 2
    )

    # Virtual lighting
    draw_text(
        panel, "LIGHT: " + ("ON" if light else "OFF"),
        240, 145, 0.6,
        (0, 230, 255) if light else gray, 2
    )

    # Power bar
    output = power_level if power else 0

    draw_text(
        panel, f"OUTPUT POWER: {output}%",
        20, 190
    )

    cv2.rectangle(
        panel, (20, 205), (400, 225),
        (65, 65, 65), -1
    )

    if output > 0:
        cv2.rectangle(
            panel,
            (20, 205),
            (20 + int(380 * output / 100), 225),
            cyan, -1
        )

    draw_text(
        panel, f"MODE: {modes[mode_index]}",
        20, 260, 0.7, cyan
    )

    # Gesture information
    draw_text(panel, "DETECTED GESTURE", 20, 305)

    draw_text(
        panel, gesture.replace("_", " "),
        20, 340, 0.8, green, 2
    )

    draw_text(
        panel, f"Confidence: {confidence:.1%}",
        20, 370
    )

    # Gesture hold progress
    cv2.rectangle(
        panel, (20, 385), (400, 397),
        (65, 65, 65), -1
    )

    if progress > 0:
        cv2.rectangle(
            panel,
            (20, 385),
            (20 + int(380 * progress), 397),
            green, -1
        )

    draw_text(
        panel, f"FPS: {fps:.1f}",
        20, 425
    )

    draw_text(
        panel, f"Inference: {inference_ms:.1f} ms",
        190, 425
    )

    draw_text(
        panel, "LAST ACTION",
        20, 465, 0.55, gray
    )

    draw_text(
        panel, last_action,
        20, 495, 0.65, cyan, 2
    )

    draw_text(panel, "GESTURE COMMANDS", 20, 535)

    draw_text(
        panel, "Palm: Start   Fist: Stop",
        20, 560, 0.5
    )

    draw_text(
        panel, "Thumb: Power   Victory: Mode",
        20, 582, 0.5
    )

    draw_text(
        panel, "Point: Light   Love: Reset",
        20, 604, 0.5
    )

    draw_text(
        panel, "Press Q or ESC to exit",
        20, 628, 0.45, gray
    )

    return panel

# ==============================
# 5. Real-Time AI Recognition
# ==============================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

previous_time = time.monotonic()
last_timestamp = -1

window_name = "AI Smart Gesture Control"

try:

    with vision.GestureRecognizer.create_from_options(
        options
    ) as recognizer:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                last_timestamp + 1,
                int(time.monotonic() * 1000)
            )

            last_timestamp = timestamp

            start = time.perf_counter()

            result = recognizer.recognize_for_video(
                mp_image, timestamp
            )

            inference_ms = (
                time.perf_counter() - start
            ) * 1000

            gesture = "None"
            confidence = 0.0

            # Draw hand landmarks
            for hand in result.hand_landmarks:

                points = [
                    (int(p.x * w), int(p.y * h))
                    for p in hand
                ]

                for a, b in connections:

                    cv2.line(
                        frame,
                        points[a],
                        points[b],
                        (0, 255, 0), 2
                    )

                for point in points:

                    cv2.circle(
                        frame, point,
                        4, (0, 0, 255), -1
                    )

            # Gesture classification
            if result.gestures and result.gestures[0]:

                category = result.gestures[0][0]

                confidence = category.score

                if confidence >= CONFIDENCE_THRESHOLD:
                    gesture = category.category_name

            # ==============================
            # 6. Gesture Stabilization
            # ==============================

            now = time.monotonic()

            if gesture != candidate:
                candidate = gesture
                candidate_since = now

            progress = 0.0

            if candidate != "None":

                duration = now - candidate_since

                progress = min(
                    duration / HOLD_TIME, 1.0
                )

                if (
                    progress >= 1.0
                    and candidate != last_triggered
                ):

                    control_device(candidate)
                    last_triggered = candidate

            elif now - candidate_since >= HOLD_TIME:

                last_triggered = None

            # FPS calculation
            fps = 1 / max(
                now - previous_time,
                0.000001
            )

            previous_time = now

            # Camera label
            draw_text(
                frame,
                "LIVE CAMERA",
                15, 30, 0.7,
                (0, 255, 0), 2
            )

            # Keep camera aspect ratio
            scale = min(800 / w, 640 / h)

            resized = cv2.resize(
                frame,
                (int(w * scale), int(h * scale))
            )

            camera_panel = np.zeros(
                (640, 800, 3),
                dtype=np.uint8
            )

            rh, rw = resized.shape[:2]

            y = (640 - rh) // 2
            x = (800 - rw) // 2

            camera_panel[y:y+rh, x:x+rw] = resized

            # Build dashboard
            dashboard = draw_dashboard(
                gesture,
                confidence,
                fps,
                inference_ms,
                progress
            )

            display = np.hstack(
                [camera_panel, dashboard]
            )

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) < 1:
                break

finally:

    cap.release()
    cv2.destroyAllWindows()
