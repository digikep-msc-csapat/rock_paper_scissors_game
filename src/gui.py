import os
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from torchvision.transforms.v2 import ToImage

from CNNClassifier.CNNClassifier import CNNClassifier

try:
    import mediapipe as mp
except ImportError:
    mp = None



# Színpaletta
BG = "#0B1020"
PANEL = "#151D35"
PANEL_2 = "#1C2847"
PURPLE = "#8B5CF6"
BLUE = "#38BDF8"
TEXT = "#F4F7FF"
MUTED = "#AAB6D3"
GREEN = "#34D399"
RED = "#FB7185"

GESTURE_NAMES = {
    "rock": "KŐ",
    "paper": "PAPÍR",
    "scissors": "OLLÓ",
}


class RockPaperScissorsGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Kő – Papír – Olló játék")
        self.root.geometry("1220x820")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG)


        self.camera = None
        self.camera_index = 0
        self.camera_running = False
        self.current_frame = None
        self.preview_image = None

        self.model = None
        self.hands = None
        self.mp_drawing = None
        self.mp_hands = None

        self.scores = [0, 0]
        self.round_number = 0
        self.stable_count = 0
        self.required_stable_frames = 8
        self.last_pair = None
        self.round_locked = False
        self.last_result = "Mutassátok a kezeteket a kamera felé!"

        # Beállítások
        self.confidence_var = tk.StringVar(value="0.70")
        self.stability_var = tk.StringVar(value="8")
        self.recognizer_var = tk.StringVar(value="CNN")

        # HSV alsó/felső határértékek (OpenCV HSV tartomány)
        self.hsv_h_min_var = tk.StringVar(value="0")
        self.hsv_s_min_var = tk.StringVar(value="30")
        self.hsv_v_min_var = tk.StringVar(value="40")
        self.hsv_h_max_var = tk.StringVar(value="179")
        self.hsv_s_max_var = tk.StringVar(value="255")
        self.hsv_v_max_var = tk.StringVar(value="255")
        self.show_hsv_mask_var = tk.BooleanVar(value=False)

        self.status_var = tk.StringVar(value="Kamera előkészítése…")
        self.left_move_var = tk.StringVar(value="—")
        self.right_move_var = tk.StringVar(value="—")
        self.result_var = tk.StringVar(value=self.last_result)
        self.score_var = tk.StringVar(value="0     :     0")
        self.detection_var = tk.StringVar(value="Két kézre várok…")

        self._setup_styles()
        self._build_ui()
        self._load_model()
        self._setup_mediapipe()
        self._start_camera()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TEntry", fieldbackground="#202B49", foreground=TEXT,
            insertcolor=TEXT, bordercolor="#39476B", padding=7
        )
        style.configure(
            "TButton", background=PURPLE, foreground="white",
            padding=(10, 9), borderwidth=0, font=("Segoe UI", 10, "bold")
        )
        style.map(
            "TButton",
            background=[("active", "#7046D8"), ("disabled", "#39415A")]
        )
        style.configure(
            "Secondary.TButton", background="#263657", foreground=TEXT,
            padding=(10, 9), borderwidth=0, font=("Segoe UI", 10, "bold")
        )
        style.map("Secondary.TButton", background=[("active", "#34496F")])
        style.configure(
            "TCombobox", fieldbackground="#202B49", background="#202B49",
            foreground=TEXT, arrowcolor=TEXT, padding=6
        )

    def _build_ui(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 12))
        tk.Label(
            header, text="KŐ – PAPÍR – OLLÓ", bg=BG, fg=TEXT,
            font=("Segoe UI", 25, "bold")
        ).pack(anchor="w")


        content = tk.Frame(self.root, bg=BG)
        content.pack(fill="both", expand=True, padx=24, pady=(0, 18))

        left = tk.Frame(content, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(content, bg=BG, width=320)
        right.pack(side="right", fill="y", padx=(18, 0))
        right.pack_propagate(False)


        camera_card = tk.Frame(
            left, bg=PANEL, highlightthickness=1,
            highlightbackground="#293657"
        )
        camera_card.pack(fill="both", expand=True)
        camera_card.pack_propagate(False)

        camera_top = tk.Frame(camera_card, bg=PANEL)
        camera_top.pack(fill="x", padx=16, pady=12)
        tk.Label(
            camera_top, text="ÉLŐ KAMERAKÉP", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 11, "bold")
        ).pack(side="left")
        tk.Label(
            camera_top, text="● LIVE", bg=PANEL, fg=GREEN,
            font=("Segoe UI", 9, "bold")
        ).pack(side="right")

        self.video_label = tk.Label(
            camera_card, text="Kamera betöltése…", bg="#080D19",
            fg=MUTED, font=("Segoe UI", 13), relief="flat"
        )
        self.video_label.pack(
            fill="both", expand=True, padx=12, pady=(0, 12)
        )

        status_bar = tk.Frame(left, bg=PANEL_2)
        status_bar.pack(fill="x", pady=(12, 0))
        tk.Label(
            status_bar, textvariable=self.status_var, bg=PANEL_2,
            fg=BLUE, font=("Segoe UI", 10), anchor="w",
            padx=14, pady=10
        ).pack(fill="x")

        # Jobb oldali beállítások
        settings = self._card(right, "⚙  BEÁLLÍTÁSOK")

        tk.Label(
            settings, text="Felismerő mód", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(4, 3))
        self.recognizer_combo = ttk.Combobox(
            settings, textvariable=self.recognizer_var,
            values=("CNN", "MediaPipe"), state="readonly"
        )
        self.recognizer_combo.pack(fill="x")

        self._setting(
            settings, "CNN biztonsági küszöb (0–1)",
            self.confidence_var
        )
        self._setting(
            settings, "Stabil képkockák száma",
            self.stability_var
        )

        tk.Label(
            settings, text="HSV alsó határ (H, S, V)",
            bg=PANEL, fg=BLUE, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(12, 4))
        self._hsv_row(
            settings,
            (self.hsv_h_min_var, self.hsv_s_min_var, self.hsv_v_min_var)
        )

        tk.Label(
            settings, text="HSV felső határ (H, S, V)",
            bg=PANEL, fg=BLUE, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(9, 4))
        self._hsv_row(
            settings,
            (self.hsv_h_max_var, self.hsv_s_max_var, self.hsv_v_max_var)
        )

        tk.Checkbutton(
            settings,
            text="HSV maszk megjelenítése (ellenőrzéshez)",
            variable=self.show_hsv_mask_var,
            bg=PANEL, fg=MUTED, selectcolor=PANEL_2,
            activebackground=PANEL, activeforeground=TEXT,
            font=("Segoe UI", 8), wraplength=265, justify="left"
        ).pack(anchor="w", pady=(9, 2))

        ttk.Button(
            settings, text="Beállítások alkalmazása",
            command=self._apply_settings, style="Secondary.TButton"
        ).pack(fill="x", pady=(12, 2))

        controls = self._card(right, "JÁTÉKVEZÉRLÉS")
        ttk.Button(
            controls, text="▶  JÁTÉK INDÍTÁSA",
            command=self._new_game
        ).pack(fill="x", pady=(0, 8))
        ttk.Button(
            controls, text="↻  PONTSZÁM NULLÁZÁSA",
            command=self._reset_score, style="Secondary.TButton"
        ).pack(fill="x")

        detection = self._card(right, "AUTOMATIKUS FELISMERÉS")
        tk.Label(
            detection,
            text=(
                "A MediaPipe megkeresi a két kezet. CNN módban a tanított "
                "hálózat osztályoz; MediaPipe módban az ujjpozíciók alapján "
                "történik a becslés."
            ),
            bg=PANEL, fg=MUTED, justify="left", wraplength=265,
            font=("Segoe UI", 9)
        ).pack(anchor="w")
        tk.Label(
            detection, textvariable=self.detection_var, bg=PANEL,
            fg=GREEN, font=("Segoe UI", 10, "bold"),
            wraplength=265, justify="left"
        ).pack(anchor="w", pady=(10, 0))

        # Eredmény és pontszám
        bottom = tk.Frame(
            left, bg=PANEL, highlightthickness=1,
            highlightbackground="#293657"
        )
        bottom.pack(fill="x", pady=(12, 0))
        tk.Label(
            bottom, text="AKTUÁLIS KÖR", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(pady=(12, 4))

        moves = tk.Frame(bottom, bg=PANEL)
        moves.pack(fill="x", padx=12)
        self._move_tile(
            moves, "BAL JÁTÉKOS", self.left_move_var, BLUE
        ).pack(side="left", expand=True, fill="x", padx=5)
        self._move_tile(
            moves, "JOBB JÁTÉKOS", self.right_move_var, PURPLE
        ).pack(side="left", expand=True, fill="x", padx=5)

        tk.Label(
            bottom, text="PONTSZÁM", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(pady=(12, 0))
        tk.Label(
            bottom, textvariable=self.score_var, bg=PANEL, fg=TEXT,
            font=("Segoe UI", 25, "bold")
        ).pack(pady=(0, 3))
        tk.Label(
            bottom, textvariable=self.result_var, bg=PANEL, fg=GREEN,
            font=("Segoe UI", 11, "bold"), wraplength=760
        ).pack(pady=(0, 13))

    def _card(self, parent, title):
        card = tk.Frame(
            parent, bg=PANEL, highlightthickness=1,
            highlightbackground="#293657"
        )
        card.pack(fill="x", pady=(0, 12))
        tk.Label(
            card, text=title, bg=PANEL, fg=TEXT,
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", padx=13, pady=(12, 8))
        inner = tk.Frame(card, bg=PANEL)
        inner.pack(fill="x", padx=13, pady=(0, 13))
        return inner

    def _setting(self, parent, label, variable):
        tk.Label(
            parent, text=label, bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(5, 3))
        ttk.Entry(parent, textvariable=variable).pack(fill="x")

    def _hsv_row(self, parent, variables):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x")
        for label, variable in zip(("H", "S", "V"), variables):
            cell = tk.Frame(row, bg=PANEL)
            cell.pack(side="left", expand=True, fill="x", padx=(0, 5))
            tk.Label(
                cell, text=label, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 8)
            ).pack(anchor="w")
            ttk.Entry(cell, textvariable=variable, width=7).pack(fill="x")

    def _move_tile(self, parent, title, variable, accent):
        tile = tk.Frame(parent, bg=PANEL_2, padx=12, pady=9)
        tk.Label(
            tile, text=title, bg=PANEL_2, fg=accent,
            font=("Segoe UI", 9, "bold")
        ).pack()
        tk.Label(
            tile, textvariable=variable, bg=PANEL_2, fg=TEXT,
            font=("Segoe UI", 18, "bold")
        ).pack(pady=(3, 0))
        return tile

    def _load_model(self):
        try:
            self.model = CNNClassifier(
                min_confidence=float(self.confidence_var.get())
            )
            self.status_var.set(
                "CNN modell betöltve. Kézfelismerés indítása…"
            )
        except Exception as exc:
            self.model = None
            self.status_var.set("Hiányzik vagy nem tölthető be a CNN modell.")
            messagebox.showwarning(
                "CNN modell nem tölthető be",
                f"Részletek: {exc}"
            )

    def _setup_mediapipe(self):
        if mp is None:
            messagebox.showerror(
                "Hiányzó csomag",
                "Telepítsd: python -m pip install mediapipe"
            )
            return

        try:
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=1,
                min_detection_confidence=0.35,
                min_tracking_confidence=0.35
            )
            self.detection_var.set("Kézfelismerő sikeresen elindult.")
        except Exception as exc:
            self.status_var.set(f"MediaPipe hiba: {exc}")
            messagebox.showerror("MediaPipe hiba", str(exc))

    def _start_camera(self):
        index = 0
        self.camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(index)
        if not self.camera.isOpened():
            self.status_var.set("A kamera nem nyitható meg.")
            self.video_label.config(text="Nem sikerült megnyitni a kamerát.")
            return

        self.camera_index = index
        self.camera_running = True
        self.status_var.set("Kamera aktív – mutassátok a kezeteket!")
        self._camera_tick()
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera.set(cv2.CAP_PROP_FPS, 30)

    def _camera_tick(self):

        if not self.camera_running or self.camera is None:
            return

        ok, frame = self.camera.read()
        if ok:
            self.current_frame = frame.copy()
            annotated = frame.copy()
            detected = (
                self._detect_and_classify(annotated)
                if self.hands is not None else []
            )
            self._update_game(detected)
            self._show_frame(annotated)
        else:
            self.status_var.set("Nem érkezik kép a kamerából.")

        self.root.after(25, self._camera_tick)

    def _detect_and_classify(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        detected = []

        if not results.multi_hand_landmarks:
            self.stable_count = 0
            self.last_pair = None
            self.round_locked = False
            self.detection_var.set(
                "Nem látok kezet! Tartsd a kezed a kamera elé."
            )
            return detected

        height, width = frame.shape[:2]

        for landmarks in results.multi_hand_landmarks:
            xs = [p.x for p in landmarks.landmark]
            ys = [p.y for p in landmarks.landmark]
            x1 = max(0, int(min(xs) * width) - 25)
            y1 = max(0, int(min(ys) * height) - 25)
            x2 = min(width, int(max(xs) * width) + 25)
            y2 = min(height, int(max(ys) * height) + 25)

            if x2 - x1 < 20 or y2 - y1 < 20:
                continue


            crop = frame[y1:y2, x1:x2].copy()
            label, confidence = self._classify_crop(
                crop, landmarks
            )

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), (190, 110, 255), 2
            )
            self.mp_drawing.draw_landmarks(
                frame, landmarks, self.mp_hands.HAND_CONNECTIONS
            )

            center_x = (x1 + x2) // 2
            detected.append((center_x, label, confidence))

            shown = (
                f"{GESTURE_NAMES.get(label, label)} {confidence:.0%}"
                if label else f"Felismerés… {confidence:.0%}"
            )
            cv2.putText(
                frame, shown, (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 190, 80), 2
            )


            if self.show_hsv_mask_var.get():
                try:
                    lower, upper = self._get_hsv_bounds()
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    mask = cv2.inRange(hsv, lower, upper)
                    mask_small = cv2.resize(
                        mask, (max(1, x2 - x1), max(1, y2 - y1))
                    )
                    overlay = np.zeros_like(
                        frame[y1:y2, x1:x2]
                    )
                    overlay[:, :, 1] = mask_small
                    frame[y1:y2, x1:x2] = cv2.addWeighted(
                        frame[y1:y2, x1:x2], 0.75, overlay, 0.25, 0
                    )
                except (ValueError, cv2.error):
                    pass

        detected.sort(key=lambda item: item[0])
        return detected[:2]

    def _classify_crop(self, crop, landmarks):
        recognizer = self.recognizer_var.get()

        if recognizer == "MediaPipe":
            return self._classify_landmarks(landmarks)

        if self.model is None or crop is None or crop.size == 0:
            return None, 0.0

        try:
            confidence, label = self.model.predict_BGR_ndarray(crop)
            confidence = float(confidence)
            label = str(label).strip().lower()

            if label.startswith("uncertain"):
                return None, confidence
            if label not in ("rock", "paper", "scissors"):
                return None, confidence
            if confidence < float(self.confidence_var.get()):
                return None, confidence

            return label, confidence

        except Exception as exc:
            self.status_var.set(f"Felismerési hiba: {exc}")
            return None, 0.0

    def _classify_landmarks(self, hand_landmarks):
        """Egyszerű MediaPipe-alapú ujjállás-becslés."""
        points = hand_landmarks.landmark


        finger_pairs = (
            (8, 6),    # mutatóujj
            (12, 10),  # középső ujj
            (16, 14),  # gyűrűsujj
            (20, 18),  # kisujj
        )
        extended = [
            points[tip].y < points[pip].y
            for tip, pip in finger_pairs
        ]
        count = sum(extended)

        if count <= 1:
            return "rock", 0.75
        if count >= 4:
            return "paper", 0.75
        if extended[0] and extended[1] and not extended[2] and not extended[3]:
            return "scissors", 0.75

        return None, 0.0

    def _get_hsv_bounds(self):
        values = [
            int(self.hsv_h_min_var.get()),
            int(self.hsv_s_min_var.get()),
            int(self.hsv_v_min_var.get()),
            int(self.hsv_h_max_var.get()),
            int(self.hsv_s_max_var.get()),
            int(self.hsv_v_max_var.get()),
        ]
        h_min, s_min, v_min, h_max, s_max, v_max = values

        if not (0 <= h_min <= 179 and 0 <= h_max <= 179):
            raise ValueError("A HSV H értéke 0 és 179 közé essen.")
        if not (0 <= s_min <= 255 and 0 <= s_max <= 255):
            raise ValueError("A HSV S értéke 0 és 255 közé essen.")
        if not (0 <= v_min <= 255 and 0 <= v_max <= 255):
            raise ValueError("A HSV V értéke 0 és 255 közé essen.")
        if h_min > h_max or s_min > s_max or v_min > v_max:
            raise ValueError("Minden HSV alsó érték legyen kisebb a felsőnél.")

        return (
            np.array([h_min, s_min, v_min], dtype=np.uint8),
            np.array([h_max, s_max, v_max], dtype=np.uint8),
        )

    def _update_game(self, hands):
        if len(hands) < 2:
            self.stable_count = 0
            self.last_pair = None
            self.round_locked = False
            if len(hands) == 1:
                self.detection_var.set(
                    "1 kéz látható – a másik játékos kezére várok."
                )
            return

        left, right = hands[0], hands[1]
        left_label, right_label = left[1], right[1]

        if left_label is None or right_label is None:
            self.stable_count = 0
            self.last_pair = None
            self.detection_var.set(
                "A kezek láthatók, de a mozdulat nem elég egyértelmű."
            )
            return

        self.left_move_var.set(GESTURE_NAMES.get(left_label, left_label))
        self.right_move_var.set(GESTURE_NAMES.get(right_label, right_label))
        self.detection_var.set(
            f"Bal: {GESTURE_NAMES.get(left_label, left_label)} "
            f"({left[2]:.0%})  |  Jobb: "
            f"{GESTURE_NAMES.get(right_label, right_label)} ({right[2]:.0%})"
        )

        pair = (left_label, right_label)
        if pair == self.last_pair:
            self.stable_count += 1
        else:
            self.last_pair = pair
            self.stable_count = 1
            self.round_locked = False

        if (
            self.stable_count >= self.required_stable_frames
            and not self.round_locked
        ):
            self._register_round(
                left_label, right_label, left[2], right[2]
            )
            self.round_locked = True

    def _register_round(self, left, right, left_conf, right_conf):
        self.round_number += 1

        if left == right:
            outcome = "Döntetlen!"
        elif (
            (left == "rock" and right == "scissors")
            or (left == "paper" and right == "rock")
            or (left == "scissors" and right == "paper")
        ):
            self.scores[0] += 1
            outcome = "A bal játékos nyert!"
        else:
            self.scores[1] += 1
            outcome = "A jobb játékos nyert!"

        self.score_var.set(
            f"{self.scores[0]}     :     {self.scores[1]}"
        )
        self.result_var.set(
            f"{self.round_number}. kör – "
            f"Bal: {GESTURE_NAMES.get(left, left)} ({left_conf:.0%}), "
            f"Jobb: {GESTURE_NAMES.get(right, right)} "
            f"({right_conf:.0%})  |  {outcome}"
        )
        self.status_var.set(
            "Kör rögzítve. Engedjétek le a kezeteket, majd mutassátok újra!"
        )
        self.detection_var.set(
            "Kör kész – új körhöz vegyétek ki a kezeteket a képből."
        )

    def _show_frame(self, frame):
        # Pontosan az eredeti, teljes képet megőrző aránytartó megjelenítés.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        target_w = self.video_label.winfo_width()
        target_h = self.video_label.winfo_height()

        if target_w <= 1 or target_h <= 1:
            return

        h, w = rgb.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(
            rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR
        )

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x = (target_w - new_w) // 2
        y = (target_h - new_h) // 2
        canvas[y:y + new_h, x:x + new_w] = resized

        self.preview_image = ImageTk.PhotoImage(Image.fromarray(canvas))
        self.video_label.configure(image=self.preview_image, text="")

    def _apply_settings(self):
        try:
            confidence = float(self.confidence_var.get())
            stable = int(self.stability_var.get())
            self._get_hsv_bounds()

            if not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    "A biztonsági küszöb 0 és 1 közötti érték legyen."
                )
            if stable < 1 or stable > 120:
                raise ValueError(
                    "A stabil képkockák száma 1 és 120 közötti legyen."
                )
            if self.recognizer_var.get() == "CNN" and self.model is None:
                raise ValueError(
                    "A CNN modell nincs betöltve. Válassz MediaPipe módot "
                    "vagy ellenőrizd a modellfájlt."
                )

            self.required_stable_frames = stable
            if self.model is not None:
                self.model.min_confidence = confidence

            self._reset_round_state()
            self.status_var.set(
                "Beállítások alkalmazva. "
                f"Felismerő: {self.recognizer_var.get()}."
            )

        except (ValueError, TypeError) as exc:
            messagebox.showerror("Hibás beállítás", str(exc))

    def _new_game(self):
        self.scores = [0, 0]
        self.round_number = 0
        self._reset_round_state()
        self.score_var.set("0     :     0")
        self.left_move_var.set("—")
        self.right_move_var.set("—")
        self.result_var.set(
            "Új játék indult. Mutassátok egyszerre a kezeteket!"
        )
        self.status_var.set(
            "Játék folyamatban – automatikus felismerés aktív."
        )

    def _reset_score(self):
        self.scores = [0, 0]
        self.round_number = 0
        self.score_var.set("0     :     0")
        self.left_move_var.set("—")
        self.right_move_var.set("—")
        self.result_var.set("A pontszám nullázva.")
        self._reset_round_state()

    def _reset_round_state(self):
        self.stable_count = 0
        self.last_pair = None
        self.round_locked = False

    def _stop_camera(self):
        self.camera_running = False
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def _on_close(self):
        self._stop_camera()
        if self.hands is not None:
            self.hands.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = RockPaperScissorsGUI(root)
    root.mainloop()
