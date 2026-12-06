
import cv2
import time
import mediapipe as mp
import customtkinter as ctk
import os

from pathlib import Path
from PIL import Image
from datetime import datetime
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==============================
# 1. 系統基本設定
# ==============================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BASE_DIR = Path(__file__).parent

GESTURES = {
    "Open_Palm": "張開手掌",
    "Closed_Fist": "握拳",
    "Victory": "剪刀手",
    "Thumb_Up": "比讚",
    "Thumb_Down": "倒讚",
    "Pointing_Up": "食指向上",
    "ILoveYou": "愛你手勢",
    "None": "未辨識"
}

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

CONFIDENCE_THRESHOLD = 0.7
HOLD_TIME = 0.6

FONT = "Microsoft JhengHei"

# ==============================
# 2. 主程式介面
# ==============================

class GestureApp(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("AI 智慧手勢辨識與人機互動系統")
        self.geometry("1350x850")
        self.minsize(1050, 720)
        self.configure(fg_color="#0F172A")

        self.power = False
        self.power_level = 50
        self.light = False

        self.modes = [
            "一般模式",
            "節能模式",
            "高效能模式"
        ]

        self.mode_index = 0

        self.running = False
        self.cap = None
        self.recognizer = None
        self.after_id = None
        self.read_failures = 0
        self.camera_image = None

        self.candidate = "None"
        self.candidate_since = time.monotonic()
        self.last_triggered = None

        self.last_timestamp = -1
        self.previous_time = time.monotonic()

        self.history_path = Path(os.getenv("LOCALAPPDATA") or Path.home()) / "AI-Hand-Gesture-Recognition" / "history.log"
        self.build_ui()
        self.load_history()
        self.log_event("系統初始化完成")

        self.protocol(
            "WM_DELETE_WINDOW",
            self.close_app
        )

    # ==============================
    # 3. 建立操作介面
    # ==============================

    def build_ui(self):

        header = ctk.CTkFrame(
            self,
            fg_color="#1E293B",
            corner_radius=12
        )

        header.pack(
            fill="x", padx=20, pady=(15, 10)
        )

        ctk.CTkLabel(
            header,
            text="AI 智慧手勢辨識系統",
            font=(FONT, 28, "bold"),
            text_color="#38BDF8"
        ).pack(anchor="w", padx=20, pady=(12, 0))

        ctk.CTkLabel(
            header,
            text="Intelligent Gesture Recognition & Human-Computer Interaction",
            font=("Arial", 14),
            text_color="#94A3B8"
        ).pack(anchor="w", padx=20, pady=(3, 12))

        content = ctk.CTkFrame(
            self, fg_color="transparent"
        )

        content.pack(
            fill="both", expand=True,
            padx=20, pady=5
        )

        content.grid_columnconfigure(0, weight=3, uniform="panel")
        content.grid_columnconfigure(1, weight=2, uniform="panel")
        content.grid_rowconfigure(0, weight=1)

        # 左側攝影機區域
        left = ctk.CTkFrame(
            content, fg_color="#1E293B"
        )

        left.grid(
            row=0, column=0,
            sticky="nsew", padx=(0, 10)
        )

        ctk.CTkLabel(
            left,
            text="即時影像與手部關鍵點追蹤",
            font=(FONT, 20, "bold"),
            text_color="#38BDF8"
        ).pack(pady=12)

        self.camera_label = ctk.CTkLabel(
            left,
            text="請點擊下方啟動攝影機",
            font=(FONT, 20),
            fg_color="#0B1220",
            corner_radius=10
        )

        self.camera_label.pack(
            fill="both", expand=True,
            padx=15, pady=5
        )

        buttons = ctk.CTkFrame(
            left, fg_color="transparent"
        )

        buttons.pack(fill="x", padx=15, pady=12)

        ctk.CTkButton(
            buttons,
            text="啟動攝影機",
            font=(FONT, 16, "bold"),
            fg_color="#059669",
            command=self.start_camera
        ).pack(
            side="left", expand=True,
            fill="x", padx=5
        )

        ctk.CTkButton(
            buttons,
            text="停止攝影機",
            font=(FONT, 16, "bold"),
            fg_color="#DC2626",
            command=self.stop_camera
        ).pack(
            side="left", expand=True,
            fill="x", padx=5
        )

        # 右側資訊控制面板
        right = ctk.CTkScrollableFrame(
            content, fg_color="#1E293B"
        )

        right.grid(
            row=0, column=1,
            sticky="nsew"
        )

        ctk.CTkLabel(
            right,
            text="智慧設備控制面板",
            font=(FONT, 22, "bold"),
            text_color="#38BDF8"
        ).pack(pady=10)

        self.status_label = ctk.CTkLabel(
            right,
            text="設備狀態：已關閉",
            font=(FONT, 22, "bold"),
            text_color="#94A3B8"
        )

        self.status_label.pack(pady=5)

        self.gesture_label = ctk.CTkLabel(
            right,
            text="目前手勢：未辨識",
            font=(FONT, 23, "bold"),
            text_color="#4ADE80"
        )

        self.gesture_label.pack(pady=8)

        self.confidence_label = ctk.CTkLabel(
            right,
            text="AI 信心分數：0%",
            font=(FONT, 16)
        )

        self.confidence_label.pack()

        self.confidence_bar = ctk.CTkProgressBar(
            right, progress_color="#22C55E"
        )

        self.confidence_bar.pack(
            fill="x", padx=20, pady=8
        )

        self.confidence_bar.set(0)

        self.power_label = ctk.CTkLabel(
            right,
            text="輸出功率：0%",
            font=(FONT, 18)
        )

        self.power_label.pack(pady=(8, 0))

        self.power_bar = ctk.CTkProgressBar(
            right, progress_color="#38BDF8"
        )

        self.power_bar.pack(
            fill="x", padx=20, pady=8
        )

        self.power_bar.set(0)

        self.mode_label = ctk.CTkLabel(
            right,
            text="運作模式：一般模式",
            font=(FONT, 17)
        )

        self.mode_label.pack(pady=4)

        self.light_label = ctk.CTkLabel(
            right,
            text="智慧照明：關閉",
            font=(FONT, 17)
        )

        self.light_label.pack(pady=4)

        self.performance_label = ctk.CTkLabel(
            right,
            text="FPS：0  |  推論時間：0 ms",
            font=(FONT, 15),
            text_color="#7DD3FC"
        )

        self.performance_label.pack(pady=8)

        ctk.CTkLabel(
            right,
            text="手勢穩定判斷進度",
            font=(FONT, 14)
        ).pack()

        self.hold_bar = ctk.CTkProgressBar(
            right, progress_color="#FBBF24"
        )

        self.hold_bar.pack(
            fill="x", padx=20, pady=8
        )

        self.hold_bar.set(0)

        self.action_label = ctk.CTkLabel(
            right,
            text="最近指令：系統就緒",
            font=(FONT, 16, "bold"),
            text_color="#38BDF8"
        )

        self.action_label.pack(pady=5)

        ctk.CTkLabel(
            right,
            text="歷史操作紀錄",
            font=(FONT, 17, "bold")
        ).pack(pady=(12, 5))

        self.history = ctk.CTkTextbox(
            right,
            height=110,
            font=(FONT, 13),
            fg_color="#0F172A"
        )

        self.history.pack(
            fill="x", padx=15, pady=5
        )

        self.history.configure(state="disabled")

        ctk.CTkButton(
            right,
            text="查看研究實驗成果",
            font=(FONT, 15),
            command=self.open_results
        ).pack(fill="x", padx=15, pady=10)

        # 下方操作說明
        guide = ctk.CTkFrame(
            self, fg_color="#1E293B"
        )

        guide.pack(
            fill="x", padx=20, pady=12
        )

        ctk.CTkLabel(
            guide,
            text="手勢操作指南",
            font=(FONT, 18, "bold")
        ).pack(pady=(8, 4))

        ctk.CTkLabel(
            guide,
            text=(
                "張開手掌：啟動　｜　握拳：關閉　｜　"
                "比讚：增加功率　｜　倒讚：降低功率\n"
                "剪刀手：切換模式　｜　食指向上：照明　｜　"
                "愛你手勢：系統重置"
            ),
            font=(FONT, 14),
            justify="center"
        ).pack(padx=10, pady=(3, 12))

    # ==============================
    # 4. 智慧設備控制
    # ==============================

    def control_device(self, gesture):

        action = None

        if gesture == "Open_Palm":
            self.power = True
            action = "啟動設備"

        elif gesture == "Closed_Fist":
            self.power = False
            action = "關閉設備"

        elif gesture == "Thumb_Up" and self.power:
            self.power_level = min(
                100, self.power_level + 10
            )
            action = "增加輸出功率"

        elif gesture == "Thumb_Down" and self.power:
            self.power_level = max(
                0, self.power_level - 10
            )
            action = "降低輸出功率"

        elif gesture == "Victory" and self.power:
            self.mode_index = (
                self.mode_index + 1
            ) % len(self.modes)
            action = "切換運作模式"

        elif gesture == "Pointing_Up":
            self.light = not self.light
            action = "切換智慧照明"

        elif gesture == "ILoveYou":
            self.power = False
            self.power_level = 50
            self.light = False
            self.mode_index = 0
            action = "系統重置"

        if action is None:
            return

        self.action_label.configure(
            text=f"最近指令：{action}"
        )

        self.log_event(f"{GESTURES.get(gesture, gesture)}－{action}")

        self.update_device()

    def load_history(self):
        try:
            if self.history_path.exists():
                with self.history_path.open("r", encoding="utf-8") as f:
                    from collections import deque
                    lines = deque(f, maxlen=200)
                self.history.configure(state="normal")
                self.history.insert("end", "".join(lines))
                self.history.see("end")
        except OSError as error:
            print(f"History load error: {error}")
        finally:
            self.history.configure(state="disabled")

    def log_event(self, action):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] {action}\n"
        self.history.configure(state="normal")
        try:
            self.history.insert("end", entry)
            self.history.see("end")
        finally:
            self.history.configure(state="disabled")
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as f:
                f.write(entry)
        except OSError as error:
            self.action_label.configure(text="紀錄已顯示，但無法儲存至檔案")
            print(f"History save error: {error}")

    def update_device(self):

        self.status_label.configure(
            text=(
                "設備狀態：運作中"
                if self.power else
                "設備狀態：已關閉"
            ),
            text_color=(
                "#4ADE80" if self.power
                else "#94A3B8"
            )
        )

        output = self.power_level if self.power else 0

        self.power_label.configure(
            text=f"輸出功率：{output}%"
        )

        self.power_bar.set(output / 100)

        self.mode_label.configure(
            text=f"運作模式：{self.modes[self.mode_index]}"
        )

        self.light_label.configure(
            text=(
                "智慧照明：開啟"
                if self.light else
                "智慧照明：關閉"
            ),
            text_color=(
                "#FBBF24" if self.light
                else "#94A3B8"
            )
        )

    # ==============================
    # 5. 啟動攝影機與 AI 模型
    # ==============================

    def start_camera(self):

        if self.running:
            return

        self.stop_camera()
        self.camera_label.configure(text="正在啟動攝影機…")
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(0, backend)
                if cap.isOpened():
                    self.cap = cap
                    break
            except Exception as error:
                print(f"Camera backend {backend}: {error}")
            finally:
                if cap is not None and self.cap is not cap:
                    cap.release()

        if self.cap is None:
            self.camera_label.configure(text="無法開啟攝影機，請確認權限後再次啟動")
            self.log_event("攝影機啟動失敗")
            return

        try:
            options = vision.GestureRecognizerOptions(
                base_options=python.BaseOptions(
                    model_asset_path=str(
                        BASE_DIR / "gesture_recognizer.task"
                    )
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1
            )

            self.recognizer = (
                vision.GestureRecognizer
                .create_from_options(options)
            )

        except Exception as error:
            self.stop_camera()
            self.camera_label.configure(
                text=f"模型載入失敗：{error}"
            )
            self.log_event(f"模型載入失敗：{error}")
            return

        self.running = True
        self.camera_logged = False
        self.read_failures = 0
        self.previous_time = time.monotonic()
        self.last_timestamp = -1

        self.candidate = "None"
        self.last_triggered = None
        self.candidate_since = time.monotonic()

        self.after_id = self.after(150, self.update_camera)

    # ==============================
    # 6. 即時 AI 手勢辨識
    # ==============================

    def update_camera(self):

        self.after_id = None

        if not self.running:
            return

        try:
            success, frame = self.cap.read()
            if not success or frame is None or frame.size == 0:
                self.read_failures += 1
                if self.read_failures >= 20:
                    self.stop_camera()
                    self.camera_label.configure(text="攝影機讀取失敗，請再次啟動")
                    self.log_event("攝影機讀取失敗")
                else:
                    self.after_id = self.after(100, self.update_camera)
                return
            self.read_failures = 0
            self.process_frame(frame)
            if not self.camera_logged:
                self.camera_logged = True
                self.log_event("攝影機啟動成功")
        except Exception as error:
            self.stop_camera()
            self.camera_label.configure(text=f"辨識中斷：{error}\n請再次啟動攝影機")
            self.log_event(f"辨識中斷：{error}")
            print(f"Camera update error: {error}")

    def process_frame(self, frame):

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            self.last_timestamp + 1,
            int(time.monotonic() * 1000)
        )

        self.last_timestamp = timestamp

        start = time.perf_counter()

        result = self.recognizer.recognize_for_video(
            image, timestamp
        )

        inference_ms = (
            time.perf_counter() - start
        ) * 1000

        gesture = "None"
        confidence = 0.0

        if result.gestures and result.gestures[0]:

            category = result.gestures[0][0]
            confidence = category.score

            if (
                confidence >= CONFIDENCE_THRESHOLD
                and category.category_name in GESTURES
            ):
                gesture = category.category_name

        # 繪製手部骨架
        for hand in result.hand_landmarks:

            points = [
                (int(p.x * w), int(p.y * h))
                for p in hand
            ]

            for a, b in CONNECTIONS:

                cv2.line(
                    frame, points[a], points[b],
                    (0, 255, 0), 2
                )

            for point in points:

                cv2.circle(
                    frame, point, 4,
                    (0, 0, 255), -1
                )

        # 手勢時間穩定機制
        now = time.monotonic()

        if gesture != self.candidate:

            self.candidate = gesture
            self.candidate_since = now

        duration = now - self.candidate_since

        progress = 0.0

        if gesture != "None":

            progress = min(
                duration / HOLD_TIME, 1.0
            )

            if (
                progress >= 1.0
                and gesture != self.last_triggered
            ):

                self.control_device(gesture)
                self.last_triggered = gesture

        elif duration >= HOLD_TIME:

            self.last_triggered = None

        # 更新即時效能
        fps = 1 / max(
            now - self.previous_time, 0.000001
        )

        self.previous_time = now

        self.gesture_label.configure(
            text=f"目前手勢：{GESTURES.get(gesture, '未辨識')}"
        )

        self.confidence_label.configure(
            text=f"AI 信心分數：{confidence:.1%}"
        )

        self.confidence_bar.set(confidence)
        self.hold_bar.set(progress)

        self.performance_label.configure(
            text=(
                f"FPS：{fps:.1f}  |  "
                f"推論時間：{inference_ms:.1f} ms"
            )
        )

        # 攝影機畫面
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(rgb_frame)

        target_w = 680
        target_h = 440

        scale = min(
            target_w / w, target_h / h
        )

        size = (
            max(1, int(w * scale)),
            max(1, int(h * scale))
        )

        self.camera_image = ctk.CTkImage(
            light_image=pil_image,
            dark_image=pil_image,
            size=size
        )

        self.camera_label.configure(
            image=self.camera_image,
            text=""
        )

        self.after_id = self.after(
            10, self.update_camera
        )

    # ==============================
    # 7. 停止與關閉系統
    # ==============================

    def stop_camera(self):

        was_running = self.running
        self.running = False

        if self.after_id is not None:
            pending, self.after_id = self.after_id, None
            try:
                self.after_cancel(pending)
            except Exception as error:
                print(f"Cancel callback: {error}")

        cap, self.cap = self.cap, None
        recognizer, self.recognizer = self.recognizer, None
        if cap is not None:
            try:
                cap.release()
            except Exception as error:
                print(f"Camera release: {error}")
        if recognizer is not None:
            try:
                recognizer.close()
            except Exception as error:
                print(f"Recognizer close: {error}")

        self.read_failures = 0
        self.candidate = "None"
        self.candidate_since = time.monotonic()
        self.last_triggered = None
        self.last_timestamp = -1
        self.camera_label.configure(image="", text="攝影機已停止，請再次點擊啟動")
        self.camera_image = None

        self.gesture_label.configure(
            text="目前手勢：未辨識"
        )

        self.confidence_label.configure(
            text="AI 信心分數：0%"
        )

        self.performance_label.configure(
            text="FPS：0  |  推論時間：0 ms"
        )

        self.confidence_bar.set(0)
        self.hold_bar.set(0)
        if was_running:
            self.log_event("攝影機已停止")

    def open_results(self):

        folder = BASE_DIR / "results_advanced"

        if folder.exists():
            os.startfile(str(folder))
        else:
            self.action_label.configure(
                text="尚未找到實驗成果資料夾"
            )

    def close_app(self):

        try:
            self.stop_camera()
            self.log_event("系統關閉")
        finally:
            self.destroy()


# ==============================
# 8. 執行系統
# ==============================

if __name__ == "__main__":

    app = GestureApp()
    app.mainloop()
