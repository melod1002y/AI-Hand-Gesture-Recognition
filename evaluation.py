
import cv2
import mediapipe as mp
import time
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==============================
# 1. Experiment Settings
# ==============================

BASE_DIR = Path(__file__).parent
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

GESTURES = [
    "Closed_Fist",
    "Open_Palm",
    "Victory",
    "Thumb_Up",
    "Thumb_Down",
    "Pointing_Up",
    "ILoveYou"
]

TESTS_PER_GESTURE = 10
CONFIDENCE_THRESHOLD = 0.7

test_plan = [
    gesture
    for gesture in GESTURES
    for _ in range(TESTS_PER_GESTURE)
]

records = []
test_index = 0

# ==============================
# 2. Load AI Model
# ==============================

options = vision.GestureRecognizerOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(
            BASE_DIR / "gesture_recognizer.task"
        )
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

last_timestamp = -1
window_name = "AI Gesture Evaluation"

# ==============================
# 3. Collect Real Test Data
# ==============================

try:
    with vision.GestureRecognizer.create_from_options(
        options
    ) as recognizer:

        while test_index < len(test_plan):

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            expected = test_plan[test_index]

            rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            image = mp.Image(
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
                image, timestamp
            )

            inference_ms = (
                time.perf_counter() - start
            ) * 1000

            predicted = "Unknown"
            confidence = 0.0

            if result.gestures and result.gestures[0]:

                category = result.gestures[0][0]
                confidence = category.score

                if (
                    confidence >= CONFIDENCE_THRESHOLD
                    and category.category_name in GESTURES
                ):
                    predicted = category.category_name

            # Draw hand landmarks
            for hand in result.hand_landmarks:
                for point in hand:

                    x = int(point.x * w)
                    y = int(point.y * h)

                    cv2.circle(
                        frame, (x, y),
                        4, (0, 255, 0), -1
                    )

            # Experiment instructions
            cv2.rectangle(
                frame, (0, 0), (w, 125),
                (20, 20, 20), -1
            )

            messages = [
                f"Test: {test_index + 1}/{len(test_plan)}",
                f"Please show: {expected}",
                "SPACE: Record | Q: Finish"
            ]

            for i, message in enumerate(messages):

                cv2.putText(
                    frame,
                    message,
                    (15, 30 + i * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2
                )

            # Prediction hidden to reduce selection bias
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF

            # Record one independent test
            if key == 32:

                correct = int(
                    expected == predicted
                )

                records.append({
                    "test_id": test_index + 1,
                    "expected_gesture": expected,
                    "predicted_gesture": predicted,
                    "confidence": confidence,
                    "inference_ms": inference_ms,
                    "correct": correct
                })

                print(
                    f"Test {test_index + 1}: "
                    f"Expected={expected}, "
                    f"Predicted={predicted}, "
                    f"Correct={correct}"
                )

                test_index += 1

                # Release and perform gesture again
                time.sleep(0.5)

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

# ==============================
# 4. Save Experiment Results
# ==============================

if not records:
    print("No experiment data collected.")
    raise SystemExit

df = pd.DataFrame(records)

df.to_csv(
    RESULT_DIR / "test_results.csv",
    index=False,
    encoding="utf-8-sig"
)

accuracy = accuracy_score(
    df["expected_gesture"],
    df["predicted_gesture"]
)

average_latency = df["inference_ms"].mean()

print("\n========== Experiment Results ==========")
print(f"Total tests: {len(df)}")
print(f"Accuracy: {accuracy:.2%}")
print(f"Average inference: {average_latency:.2f} ms")

# Classification report
report = classification_report(
    df["expected_gesture"],
    df["predicted_gesture"],
    labels=GESTURES + ["Unknown"],
    zero_division=0
)

with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(f"Total tests: {len(df)}\n")
    file.write(f"Accuracy: {accuracy:.2%}\n")
    file.write(
        f"Average inference: {average_latency:.2f} ms\n\n"
    )
    file.write(report)

# ==============================
# 5. Accuracy Visualization
# ==============================

gesture_accuracy = (
    df.groupby("expected_gesture")["correct"].mean()
    * 100
)

plt.figure(figsize=(10, 5))

bars = plt.bar(
    gesture_accuracy.index,
    gesture_accuracy.values
)

plt.bar_label(
    bars, fmt="%.1f%%", padding=3
)

plt.title("Gesture Recognition Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 115)
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "accuracy_comparison.png",
    dpi=300
)

plt.close()

# ==============================
# 6. Confusion Matrix
# ==============================

labels = GESTURES + ["Unknown"]

matrix = confusion_matrix(
    df["expected_gesture"],
    df["predicted_gesture"],
    labels=labels
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
)

display.plot(
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Gesture Recognition Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# ==============================
# 7. Inference Time Analysis
# ==============================

plt.figure(figsize=(10, 5))

plt.plot(
    df["test_id"],
    df["inference_ms"],
    marker="o",
    markersize=3
)

plt.axhline(
    average_latency,
    linestyle="--",
    label=f"Mean: {average_latency:.2f} ms"
)

plt.title("AI Inference Time Analysis")
plt.xlabel("Test ID")
plt.ylabel("Inference Time (ms)")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "inference_time.png",
    dpi=300
)

plt.close()

print("\nAll results saved to results folder.")

