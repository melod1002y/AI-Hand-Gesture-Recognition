
import cv2
import mediapipe as mp
import time
import random
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from collections import Counter
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from PIL import Image, ImageDraw, ImageFont

# ==============================
# 1. Experiment Configuration
# ==============================

BASE_DIR = Path(__file__).parent

RESULT_DIR = BASE_DIR / "results_advanced"
RESULT_DIR.mkdir(exist_ok=True)

GESTURES = {
    "Closed_Fist": "握拳：五根手指握起",
    "Open_Palm": "張開手掌：五指伸直",
    "Victory": "剪刀手：伸出食指與中指",
    "Thumb_Up": "比讚：大拇指朝上",
    "Thumb_Down": "倒讚：大拇指朝下",
    "Pointing_Up": "食指向上：其餘手指握起",
    "ILoveYou": "愛你手勢：伸出拇指、食指及小指"
}

GESTURE_NAMES = {
    "Closed_Fist": "握拳",
    "Open_Palm": "張開手掌",
    "Victory": "剪刀手",
    "Thumb_Up": "比讚",
    "Thumb_Down": "倒讚",
    "Pointing_Up": "食指向上",
    "ILoveYou": "愛你手勢"
}

TESTS_PER_GESTURE = 10
CONFIDENCE_THRESHOLD = 0.7
SAMPLE_FRAMES = 15
PREPARE_TIME = 5

test_plan = [
    gesture
    for gesture in GESTURES
    for _ in range(TESTS_PER_GESTURE)
]

random.Random(42).shuffle(test_plan)

records = []
frame_records = []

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
window_name = "Advanced AI Evaluation"

# ==============================
# 3. Voting Algorithm
# ==============================

def majority_vote(labels):

    if not labels:
        return "Unknown"

    counts = Counter(labels)
    label, count = counts.most_common(1)[0]

    if count <= len(labels) / 2:
        return "Unknown"

    return label


FONT_PATH = "C:/Windows/Fonts/msjh.ttc"

def draw_text(frame, text, position,
              size=0.7, color=(0, 255, 255)):

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)

    font = ImageFont.truetype(
        FONT_PATH,
        max(16, int(size * 32))
    )

    x, y = position

    draw.text(
        (x, y),
        text,
        font=font,
        fill=(color[2], color[1], color[0]),
        anchor="ls"
    )

    frame[:] = cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )

# ==============================
# 4. Real-Time Experiment
# ==============================

test_index = 0
samples = []
phase_start = time.monotonic()
finished = False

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

                if category.category_name in GESTURES:
                    predicted = category.category_name

            # Hand landmarks
            for hand in result.hand_landmarks:

                for point in hand:

                    x = int(point.x * w)
                    y = int(point.y * h)

                    cv2.circle(
                        frame, (x, y), 4,
                        (0, 255, 0), -1
                    )

            elapsed = time.monotonic() - phase_start

            cv2.rectangle(
                frame, (0, 0), (w, 155),
                (20, 20, 20), -1
            )

            draw_text(
                frame,
                f"Test: {test_index + 1}/{len(test_plan)}",
                (15, 30)
            )

            draw_text(
                frame,
                f"Show: {expected}",
                (15, 65)
            )

            draw_text(
                frame,
                GESTURES[expected],
                (15, 95), 0.5
            )

            # Preparation countdown
            if elapsed < PREPARE_TIME:

                remaining = PREPARE_TIME - elapsed

                draw_text(
                    frame,
                    f"Prepare: {remaining:.1f}s",
                    (15, 135),
                    color=(0, 165, 255)
                )

            # Automatic frame collection
            else:

                samples.append({
                    "prediction": predicted,
                    "confidence": confidence,
                    "inference_ms": inference_ms
                })

                draw_text(
                    frame,
                    f"Recording: {len(samples)}/{SAMPLE_FRAMES}",
                    (15, 135),
                    color=(0, 255, 0)
                )

                if len(samples) == SAMPLE_FRAMES:

                    labels = [
                        s["prediction"]
                        for s in samples
                    ]

                    filtered = [
                        s["prediction"]
                        if s["confidence"] >= CONFIDENCE_THRESHOLD
                        else "Unknown"
                        for s in samples
                    ]

                    # Method A: Single frame
                    method_a = labels[0]

                    # Method B: Majority voting
                    method_b = majority_vote(labels)

                    # Method C: Voting + threshold
                    method_c = majority_vote(filtered)

                    average_ms = sum(
                        s["inference_ms"]
                        for s in samples
                    ) / len(samples)

                    for frame_id, sample in enumerate(samples, 1):

                        frame_records.append({
                            "test_id": test_index + 1,
                            "frame_id": frame_id,
                            "expected": expected,
                            **sample
                        })

                    records.append({
                        "test_id": test_index + 1,
                        "expected": expected,
                        "single_frame": method_a,
                        "majority_vote": method_b,
                        "confidence_vote": method_c,
                        "single_correct": int(
                            method_a == expected
                        ),
                        "vote_correct": int(
                            method_b == expected
                        ),
                        "confidence_correct": int(
                            method_c == expected
                        ),
                        "average_inference_ms": average_ms
                    })

                    print(
                        f"Test {test_index + 1}: "
                        f"Expected={expected}, "
                        f"A={method_a}, "
                        f"B={method_b}, "
                        f"C={method_c}"
                    )

                    test_index += 1
                    samples = []
                    phase_start = time.monotonic()

            cv2.imshow(window_name, frame)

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

# ==============================
# 5. Save Experimental Data
# ==============================

if not records:

    print("No test data collected.")
    raise SystemExit

df = pd.DataFrame(records)

df.to_csv(
    RESULT_DIR / "experiment_results.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(frame_records).to_csv(
    RESULT_DIR / "frame_results.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = pd.DataFrame({
    "Method": [
        "Single Frame",
        "Majority Voting",
        "Voting + Confidence"
    ],
    "Accuracy": [
        df["single_correct"].mean() * 100,
        df["vote_correct"].mean() * 100,
        df["confidence_correct"].mean() * 100
    ]
})

summary.to_csv(
    RESULT_DIR / "method_comparison.csv",
    index=False
)

print("\n===== EXPERIMENT RESULTS =====")
print(f"Total tests: {len(df)}")
print(summary.to_string(index=False))

print(
    f"Average model inference: "
    f"{df['average_inference_ms'].mean():.2f} ms"
)

# ==============================
# 6. Accuracy Comparison
# ==============================

plt.figure(figsize=(9, 6))

bars = plt.bar(
    summary["Method"],
    summary["Accuracy"],
    color=["#94a3b8", "#2563eb", "#16a34a"]
)

plt.bar_label(
    bars, fmt="%.2f%%", padding=5
)

plt.ylim(0, 115)
plt.ylabel("Accuracy (%)")
plt.title("AI Gesture Recognition Method Comparison")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "method_comparison.png",
    dpi=300
)

plt.close()

# ==============================
# 7. Per-Gesture Comparison
# ==============================

comparison = df.groupby("expected")[
    [
        "single_correct",
        "vote_correct",
        "confidence_correct"
    ]
].mean() * 100

comparison.columns = [
    "Single Frame",
    "Majority Voting",
    "Voting + Confidence"
]

comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.ylabel("Accuracy (%)")
plt.title("Accuracy by Gesture and Method")
plt.ylim(0, 110)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "gesture_comparison.png",
    dpi=300
)

plt.close()

# ==============================
# 8. Confusion Matrices
# ==============================

labels = list(GESTURES.keys()) + ["Unknown"]

methods = {
    "single_frame": "Single Frame",
    "majority_vote": "Majority Voting",
    "confidence_vote": "Voting + Confidence"
}

for column, title in methods.items():

    matrix = confusion_matrix(
        df["expected"],
        df[column],
        labels=labels
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    ).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(title)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"confusion_{column}.png",
        dpi=300
    )

    plt.close()

print("\nAll advanced results saved.")
