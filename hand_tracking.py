
import cv2
import mediapipe as mp
import time
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# AI 模型路徑
model_path = Path(__file__).parent / "hand_landmarker.task"

# 設定手部辨識模型
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# 手部關節連接位置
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

try:
    with vision.HandLandmarker.create_from_options(options) as detector:

        while True:
            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = max(
                last_timestamp + 1,
                int(time.monotonic() * 1000)
            )
            last_timestamp = timestamp

            # AI 手部關鍵點偵測
            result = detector.detect_for_video(
                mp_image, timestamp
            )

            for hand in result.hand_landmarks:

                points = [
                    (int(p.x * w), int(p.y * h))
                    for p in hand
                ]

                # 繪製手部骨架
                for a, b in connections:
                    cv2.line(
                        frame, points[a], points[b],
                        (0, 255, 0), 2
                    )

                # 繪製 21 個關鍵點
                for i, point in enumerate(points):
                    cv2.circle(
                        frame, point, 4,
                        (0, 0, 255), -1
                    )

                    cv2.putText(
                        frame, str(i), point,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1
                    )

            # 計算 FPS
            current_time = time.monotonic()
            fps = 1 / max(
                current_time - previous_time, 0.000001
            )
            previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Hands: {len(result.hand_landmarks)}",
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.imshow("AI Hand Tracking", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
