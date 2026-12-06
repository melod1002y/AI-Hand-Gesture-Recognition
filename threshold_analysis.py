
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

# ==============================
# 1. 讀取原始實驗資料
# ==============================

BASE_DIR = Path(__file__).parent

DATA_PATH = (
    BASE_DIR / "results_advanced" / "frame_results.csv"
)

RESULT_DIR = BASE_DIR / "results_threshold"
RESULT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

df = pd.read_csv(DATA_PATH)

print(f"總影像幀數：{len(df)}")
print(f"總測試組數：{df['test_id'].nunique()}")

# ==============================
# 2. 設定信心門檻
# ==============================

thresholds = [
    0.0,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9
]

results = []

# ==============================
# 3. 多數決演算法
# ==============================

def majority_vote(labels):

    counts = Counter(labels)

    label, count = counts.most_common(1)[0]

    if count <= len(labels) / 2:
        return "Unknown"

    return label

# ==============================
# 4. 比較不同信心門檻
# ==============================

for threshold in thresholds:

    correct = 0
    rejected = 0
    wrong = 0
    total = 0

    for test_id, group in df.groupby("test_id"):

        expected = group["expected"].iloc[0]

        predictions = [
            prediction if confidence >= threshold
            else "Unknown"

            for prediction, confidence in zip(
                group["prediction"],
                group["confidence"]
            )
        ]

        final_prediction = majority_vote(predictions)

        total += 1

        if final_prediction == expected:
            correct += 1

        elif final_prediction == "Unknown":
            rejected += 1

        else:
            wrong += 1

    accuracy = correct / total * 100
    rejection_rate = rejected / total * 100
    wrong_rate = wrong / total * 100

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Rejection Rate": rejection_rate,
        "Wrong Rate": wrong_rate,
        "Correct": correct,
        "Rejected": rejected,
        "Wrong": wrong,
        "Total": total
    })

    print(
        f"信心門檻 {threshold:.0%} | "
        f"準確率 {accuracy:.2f}% | "
        f"拒絕辨識率 {rejection_rate:.2f}%"
    )

# ==============================
# 5. 儲存實驗結果
# ==============================

summary = pd.DataFrame(results)

summary.to_csv(
    RESULT_DIR / "threshold_results.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==============================
# 6. 繪製信心門檻比較圖
# ==============================

plt.figure(figsize=(11, 6))

x = summary["Threshold"] * 100

plt.plot(
    x,
    summary["Accuracy"],
    marker="o",
    linewidth=2,
    label="Accuracy"
)

plt.plot(
    x,
    summary["Rejection Rate"],
    marker="s",
    linewidth=2,
    label="Rejection Rate"
)

plt.plot(
    x,
    summary["Wrong Rate"],
    marker="^",
    linewidth=2,
    label="Wrong Classification Rate"
)

plt.xlabel("Confidence Threshold (%)")
plt.ylabel("Rate (%)")
plt.title("Confidence Threshold Sensitivity Analysis")

plt.xticks(x)
plt.ylim(0, 105)
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "threshold_analysis.png",
    dpi=300
)

plt.close()

# ==============================
# 7. 尋找最高準確率的門檻
# ==============================

best = summary.loc[
    summary["Accuracy"].idxmax()
]

print("\n========== 分析完成 ==========")

print(
    f"本次最高準確率門檻："
    f"{best['Threshold']:.0%}"
)

print(
    f"最高辨識準確率："
    f"{best['Accuracy']:.2f}%"
)

print(
    f"拒絕辨識率："
    f"{best['Rejection Rate']:.2f}%"
)

print("\n實驗結果已儲存至 results_threshold")
