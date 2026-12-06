
import cv2
import mediapipe as mp
import time
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# AI 模型設定
model_path = Path(__file__).parent / "gesture_recognizer.task"

options = vision.GestureRecognizerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# 手勢名稱對應
gesture_names = {
    "Closed_Fist": "Rock",
    "Open_Palm": "Paper",
    "Victory": "Scissors",
    "Thumb_Up": "Thumb Up",
    "Thumb_Down": "Thumb Down",
    "Pointing_Up": "Pointing Up",
    "ILoveYou": "Love You",
    "None": "Unknown"
}

# 手部骨架連接位置
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# 開啟攝影機
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

previous_time = time.monotonic()
last_timestamp = -1

window_name = "AI Gesture Recognition"

try:
    with vision.GestureRecognizer.create_from_options(options) as recognizer:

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

            # AI 手勢辨識
            start_time = time.perf_counter()

            result = recognizer.recognize_for_video(
                mp_image, timestamp
            )

            inference_time = (
                time.perf_counter() - start_time
            ) * 1000

            for hand_index, hand in enumerate(
                result.hand_landmarks
            ):

                points = [
                    (int(p.x * w), int(p.y * h))
                    for p in hand
                ]

                # 繪製手部骨架
                for a, b in connections:
                    cv2.line(
                        frame,
                        points[a],
                        points[b],
                        (0, 255, 0),
                        2
                    )

                # 繪製手部關鍵點
                for point in points:
                    cv2.circle(
                        frame,
                        point,
                        4,
                        (0, 0, 255),
                        -1
                    )

                gesture = "Unknown"
                confidence = 0.0

                # 取得手勢分類結果
                if (
                    hand_index < len(result.gestures)
                    and result.gestures[hand_index]
                ):

                    category = result.gestures[
                        hand_index
                    ][0]

                    gesture = gesture_names.get(
                        category.category_name,
                        category.category_name
                    )

                    confidence = category.score

                    if confidence < 0.6:
                        gesture = "Unknown"

                # 顯示手勢與信心分數
                x = max(5, min(p[0] for p in points))
                y = max(25, min(p[1] for p in points) - 15)

                label = (
                    f"{gesture}: {confidence * 100:.1f}%"
                )

                cv2.putText(
                    frame,
                    label,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

            # 計算 FPS
            current_time = time.monotonic()

            fps = 1 / max(
                current_time - previous_time,
                0.000001
            )

            previous_time = current_time

            # 顯示效能資訊
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hands: {len(result.hand_landmarks)}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Inference: {inference_time:.1f} ms",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Press Q or ESC to exit",
                (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(window_name, frame)

            # 支援 Q、ESC 及視窗關閉
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if cv2.getWindowProperty(
                window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
