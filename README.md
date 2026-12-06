# AI 智慧手勢辨識與人機互動系統

Real-Time AI Hand Gesture Recognition
and Human-Computer Interaction System

## 下載與操作影片

<a href="demo/gesture-demo.mp4"><img alt="觀看操作影片" src="https://img.shields.io/badge/觀看_操作影片-DC2626?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" width="260"></a><br>
<a href="https://github.com/melod1002y/AI-Hand-Gesture-Recognition/releases"><img alt="Windows 下載頁" src="https://img.shields.io/badge/Windows_下載頁-0078D4?style=for-the-badge" width="300"></a><br>

影片展示修正版的操作畫面。本專案的 Windows 安裝包待發布。修正版請依[安裝方式](#9-安裝方式)和[執行方式](#10-執行方式)啟動。

## 操作展示

![張開手掌啟動虛擬設備](screenshots/open-palm.webp)

| 手勢 | 操作截圖 |
|---|---|
| 張開手掌 | [啟動設備](screenshots/open-palm.webp) |
| 握拳 | [關閉設備](screenshots/closed-fist.webp) |
| 比讚 | [辨識比讚](screenshots/thumb-up.webp) |
| 倒讚 | [辨識倒讚](screenshots/thumb-down.webp) |
| 剪刀手 | [辨識剪刀手](screenshots/victory.webp) |
| 食指向上 | [切換照明](screenshots/pointing-up.webp) |
| Rock 手勢 | [系統重置](screenshots/i-love-you.webp) |

## 專案來源與本版修改

本版本以 [原始手勢辨識專案](https://github.com/411211448/AI-Hand-Gesture-Recognition) 為基礎。這個版本新增七張實際操作截圖和示範影片，並更新 `app.py` 的攝影機啟停與歷史操作紀錄。評估資料與圖表沿用原始專案。

## 📥 Windows 版下載與啟動

本專案發布 Windows ZIP 後，可從上方的 Windows 下載頁取得。要使用更新後的 `app.py`，請依第 9、10 節從原始碼啟動。

### 快速啟動方式

1. 點擊上方下載按鈕。
2. 下載 AI-Gesture-Windows-v3.zip。
3. 將壓縮檔完整解壓縮。
4. 雙擊 AI-Gesture-v3.exe。
5. 點擊「啟動攝影機」即可操作。

本系統提供 Windows 繁體中文執行版本，無須另外安裝 Python。

注意：請保留 `_internal` 資料夾。

---
## 1. 專案背景與研究動機

本專案結合人工智慧、電腦視覺與人機互動技術，
透過即時影像擷取與手部關鍵點偵測，
建立無接觸式智慧設備控制系統。

系統採用 MediaPipe 預訓練模型進行手勢分類，
並探討多幀多數決與信心門檻機制
對辨識效能的影響。

## 2. 系統功能

- 即時攝影機影像擷取
- 21 個手部關鍵點追蹤
- 七種 AI 手勢分類
- 虛擬智慧設備控制
- 手勢時間穩定機制
- 即時 FPS 與模型推論時間監測
- 歷史操作紀錄
- 繁體中文 GUI 操作介面
- 實驗數據蒐集與視覺化分析

## 3. 系統架構

```mermaid
flowchart TD
    A[攝影機影像擷取] --> B[OpenCV 影像處理]
    B --> C[MediaPipe AI 模型]
    C --> D[手部關鍵點擷取]
    C --> E[手勢分類]
    E --> F[時間穩定判斷]
    F --> G[智慧設備控制]
    G --> H[GUI 操作介面]
    E --> I[實驗數據蒐集]
    I --> J[效能評估與分析]
```

## 4. 使用技術

| 技術 | 用途 |
|---|---|
| Python | 系統開發 |
| OpenCV | 即時影像處理 |
| MediaPipe | AI 手勢辨識 |
| NumPy | 數值運算 |
| Pandas | 實驗數據處理 |
| Scikit-learn | 分類效能評估 |
| Matplotlib | 數據視覺化 |
| CustomTkinter | GUI 介面開發 |

## 5. 手勢控制功能

| 手勢 | 控制功能 |
|---|---|
| 張開手掌 | 啟動設備 |
| 握拳 | 關閉設備 |
| 比讚 | 增加輸出功率 |
| 倒讚 | 降低輸出功率 |
| 剪刀手 | 切換運作模式 |
| 食指向上 | 切換智慧照明 |
| 愛你手勢 | 系統重置 |

## 6. 研究實驗設計

本研究比較三種手勢辨識方法：

- A：單幀辨識
- B：15 幀多數決辨識
- C：15 幀多數決搭配 70% 信心門檻

實驗包含七種手勢，每種測試十次，
共 70 組測試及 1,050 幀辨識資料。

## 7. 實驗結果

| 辨識方法 | 準確率 |
|---|---:|
| Single Frame | 88.57% |
| Majority Voting | 88.57% |
| Voting + Confidence | 81.43% |

平均模型推論時間：9.46 ms

![Method Comparison](results_advanced/method_comparison.png)

![Gesture Comparison](results_advanced/gesture_comparison.png)

## 8. 研究發現

本次實驗發現，多幀多數決機制並未提升
整體辨識準確率，而加入 70% 信心門檻後，
準確率下降約 7.14 個百分點。

此結果顯示信心門檻的設定可能影響
系統辨識與拒絕判斷之間的平衡。

目前實驗規模有限，尚需透過不同使用者、
光線、距離及獨立測試資料進一步驗證。

## 9. 安裝方式

建議使用 Python 3.10。

```bash
pip install -r requirements.txt
```

下載手勢辨識模型：

https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task

下載手部關鍵點模型：

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

將模型放在專案根目錄。

## 10. 執行方式

啟動智慧手勢辨識系統：

```bash
python app.py
```

執行初步辨識實驗：

```bash
python evaluation.py
```

執行多方法比較實驗：

```bash
python evaluation_advanced.py
```

執行信心門檻分析：

```bash
python threshold_analysis.py
```

## 11. 未來研究方向

- 自訂手勢分類模型訓練
- 不同環境下的辨識強健性分析
- Edge AI 模型輕量化
- 嵌入式系統整合
- IoT 智慧設備實體控制
- 人機互動控制延遲最佳化

## 12. 開發與研究限制

本系統使用 MediaPipe 預訓練模型，
並非自行從零訓練深度學習模型。

智慧設備目前採用軟體模擬，
尚未連接實體硬體。

本專案使用生成式 AI 輔助程式開發，
並透過實際操作進行功能驗證與數據蒐集。

## 13. 參考資料

- MediaPipe
- OpenCV
- Scikit-learn
- CustomTkinter
