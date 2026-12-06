import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque
from PIL import Image, ImageTk
import cv2
import numpy as np
import os

from Webcam.webcam import Webcam
from Webcam.movement_detector import MovementDetector
from ColorSegmenter.hand_segmenter import HandSegmenter
from CNNClassifier.classifier import CNNClassifier
from MediaPipeClassifier.mediapipe_recognizer import MediaPipeRecognizer
from Game.game_logic import GameLogic

# ── Colour palette ────────────────────────────────────────────────────
BG      = "#0B1020"
PANEL   = "#151D35"
PANEL_2 = "#1C2847"
PURPLE  = "#8B5CF6"
BLUE    = "#38BDF8"
TEXT    = "#F4F7FF"
MUTED   = "#AAB6D3"
GREEN   = "#34D399"
RED     = "#FB7185"

GESTURE_NAMES = {
    "rock":     "KŐ",
    "paper":    "PAPÍR",
    "scissors": "OLLÓ",
}


class RockPaperScissorsGUI:
    def __init__(self, root):

        # extra attributumok
        self.mirror_frame = True
        self.saved_img_idx = 0

        self.root = root
        self.root.title("Kő - Papír - Olló játék")
        self.root.geometry("1220x820")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG)

        # ── Runtime state ─────────────────────────────────────────────
        self.camera_running = False
        self.current_frame  = None
        self.preview_image  = None

        # ── Components (initialised in _setup_* methods below) ────────
        self.webcam:           Webcam | None            = None
        self.movement_detector: MovementDetector | None = None
        self.hand_segmenter:   HandSegmenter | None     = None
        self.model:            CNNClassifier | None     = None
        self.mp_recognizer:    MediaPipeRecognizer | None = None
        self.game_logic:       GameLogic                = GameLogic()

        # ── Settings StringVars ───────────────────────────────────────
        self.confidence_var   = tk.StringVar(value="0.70")
        self.recognizer_var   = tk.StringVar(value="CNN")

        # MovementDetector parameters
        self.detector_fps_var = tk.StringVar(value="10")
        self.detector_n_var   = tk.StringVar(value="5")
        self.detector_eps_var = tk.StringVar(value="4.0")

        # last stable frame (shown side-by-side with live feed)
        self.last_stable_frame: np.ndarray | None = None

        # HSV bounds (H 0-360, S/V 0-100)
        # OpenCV ranges: H 0-180, S/V 0-255
        self.hsv_h_min_var = tk.StringVar(value="0") # 0
        self.hsv_s_min_var = tk.StringVar(value="20") # 20
        self.hsv_v_min_var = tk.StringVar(value="30") # 50
        self.hsv_h_max_var = tk.StringVar(value="30") # 50
        self.hsv_s_max_var = tk.StringVar(value="80") # 70
        self.hsv_v_max_var = tk.StringVar(value="100") # 100
        self.show_hsv_mask_var = tk.BooleanVar(value=False)

        # ── Display StringVars ────────────────────────────────────────
        self.status_var    = tk.StringVar(value="Kamera előkészítése…")
        self.left_move_var = tk.StringVar(value="—")
        self.right_move_var = tk.StringVar(value="—")
        self.result_var    = tk.StringVar(
            value="Mutassátok a kezeteket a kamera felé!"
        )
        self.score_var     = tk.StringVar(value="-     :     -")

        self._setup_styles()
        self._build_ui()
        self._load_model()
        self._setup_mediapipe()
        self._setup_hand_segmenter()
        self._start_camera()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ══════════════════════════════════════════════════════════════════
    # UI construction helpers
    # ══════════════════════════════════════════════════════════════════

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
        content = tk.Frame(self.root, bg=BG)
        content.pack(fill="both", expand=True, padx=24, pady=(12, 18))

        left = tk.Frame(content, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(content, bg=BG, width=320)
        right.pack(side="right", fill="y", padx=(18, 0))
        right.pack_propagate(False)

        # ── Camera card ───────────────────────────────────────────────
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

        # ── Settings panel ────────────────────────────────────────────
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

        self._setting(settings, "CNN biztonsági küszöb (0-1)", self.confidence_var)

        tk.Label(
            settings, text="Mozgásérzékelő (FPS, N, EPS)",
            bg=PANEL, fg=BLUE, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(12, 4))
        self._labeled_row(
            settings,
            (self.detector_fps_var, self.detector_n_var, self.detector_eps_var),
            ("FPS", "N", "EPS"),
        )

        tk.Label(
            settings, text="HSV alsó határ",
            bg=PANEL, fg=BLUE, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(12, 4))
        self._labeled_row(
            settings,
            (self.hsv_h_min_var, self.hsv_s_min_var, self.hsv_v_min_var),
            ("H (0-360°)", "S (0-100%)", "V (0-100%)"),
        )

        tk.Label(
            settings, text="HSV felső határ",
            bg=PANEL, fg=BLUE, font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(9, 4))
        self._labeled_row(
            settings,
            (self.hsv_h_max_var, self.hsv_s_max_var, self.hsv_v_max_var),
            ("H (0-360°)", "S (0-100%)", "V (0-100%)"),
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

        # ── Game controls ─────────────────────────────────────────────
        controls = self._card(right, "JÁTÉKVEZÉRLÉS")
        ttk.Button(
            controls, text="▶  JÁTÉK INDÍTÁSA",
            command=self._new_game
        ).pack(fill="x", pady=(0, 8))
        ttk.Button(
            controls, text="↻  PONTSZÁM NULLÁZÁSA",
            command=self._reset_score, style="Secondary.TButton"
        ).pack(fill="x")

        # ── Score / result strip ──────────────────────────────────────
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

    # ── Reusable widget builders ──────────────────────────────────────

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
        self._labeled_row(parent, variables, ("H", "S", "V"))

    def _labeled_row(self, parent, variables, labels):
        """Generic 3-cell row of labelled Entry widgets."""
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x")
        for label, variable in zip(labels, variables):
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

    # ══════════════════════════════════════════════════════════════════
    # Component setup
    # ══════════════════════════════════════════════════════════════════

    def _load_model(self):
        try:
            self.model = CNNClassifier(
                min_confidence=float(self.confidence_var.get())
            )
            self.status_var.set("CNN modell betöltve. Kézfelismerés indítása…")
        except Exception as exc:
            self.model = None
            self.status_var.set("Hiányzik vagy nem tölthető be a CNN modell.")
            messagebox.showwarning(
                "CNN modell nem tölthető be", f"Részletek: {exc}"
            )

    def _setup_mediapipe(self):
        try:
            self.mp_recognizer = MediaPipeRecognizer()
            self.status_var.set("Kézfelismerő sikeresen elindult.")
        except Exception as exc:
            self.mp_recognizer = None
            self.status_var.set(f"MediaPipe hiba: {exc}")

    def _setup_hand_segmenter(self):
        """Create (or recreate) HandSegmenter from the current HSV StringVars."""
        try:
            lower, upper = self._get_hsv_bounds()
            self.hand_segmenter = HandSegmenter(lower, upper)
        except Exception as exc:
            self.hand_segmenter = None
            self.status_var.set(f"HandSegmenter hiba: {exc}")

    def _start_camera(self):
        try:
            self.webcam = Webcam()
        except Exception as exc:
            self.status_var.set(f"A kamera nem nyitható meg: {exc}")
            self.video_label.config(text="Nem sikerült megnyitni a kamerát.")
            return

        self.movement_detector = MovementDetector(
            fps=float(self.detector_fps_var.get()),
            n=int(self.detector_n_var.get()),
            epsilon=float(self.detector_eps_var.get()),
        )
        self.camera_running = True
        self.status_var.set("Kamera aktív - mutassátok a kezeteket!")
        self._camera_tick()

    # ══════════════════════════════════════════════════════════════════
    # Camera loop
    # ══════════════════════════════════════════════════════════════════

    def _camera_tick(self):
        if not self.camera_running or self.webcam is None:
            return

        try:
            frame = self.webcam.read()
        except RuntimeError as exc:
            self.status_var.set(f"Nem érkezik kép a kamerából: {exc}")
            self.root.after(25, self._camera_tick)
            return

        # Mirror horizontally so it feels like looking in a mirror
        if self.mirror_frame:
            frame = cv2.flip(frame, 1)

        self.current_frame = frame.copy()
        annotated = frame.copy()

        # Apply HSV mask overlay on current frame if requested
        if self.show_hsv_mask_var.get() and self.hand_segmenter is not None:
            mask = self.hand_segmenter.segment(frame)
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            self.current_frame = cv2.addWeighted(self.current_frame, 0.5, mask_bgr, 0.5, 0)

        # Only detect/classify when hands just became still
        if self.movement_detector.is_next_stable_frame(frame):
            # Clear move tiles before we know what the new frame contains
            self.left_move_var.set("—")
            self.right_move_var.set("—")

            detected = self._detect_and_classify(frame, annotated)
            self.last_stable_frame = annotated

            if len(detected) == 2:
                left, right = detected[0], detected[1]

                # Always show label (or "?"); show confidence only when it is a float
                left_name  = GESTURE_NAMES.get(left[1],  "?") if left[1]  else "?"
                right_name = GESTURE_NAMES.get(right[1], "?") if right[1] else "?"
                left_conf_str  = f" ({left[2]:.0%})"  if isinstance(left[2],  float) else ""
                right_conf_str = f" ({right[2]:.0%})" if isinstance(right[2], float) else ""

                self.left_move_var.set(left_name)
                self.right_move_var.set(right_name)
                self.status_var.set(
                    f"Bal: {left_name}{left_conf_str}  |  "
                    f"Jobb: {right_name}{right_conf_str}"
                )

                # Only register a round when both hands could be classified
                # and only when the game has been started
                if left[1] is not None and right[1] is not None:
                    result = self.game_logic.register_round(left[1], right[1])
                    if result is not None:
                        self._on_round_result(result)
                        self.status_var.set(
                            "Kör rögzítve. Mozgassátok meg a kezeteket, "
                            "majd állítsátok meg újra!"
                        )

            elif len(detected) == 1:
                self.status_var.set(
                    "1 kéz látható - a másik játékos kezére várok."
                )
            else:
                self.status_var.set("Két kézre várok…")

        # Build side-by-side composite: live feed | separator | last stable frame
        h, w = self.current_frame.shape[:2]
        if self.last_stable_frame is not None:
            stable = cv2.resize(self.last_stable_frame, (w, h))
        else:
            stable = np.zeros((h, w, 3), dtype=np.uint8)
        separator = np.zeros((h, 4, 3), dtype=np.uint8)
        composite = np.concatenate([self.current_frame, separator, stable], axis=1)

        self._show_frame(composite)
        self.root.after(25, self._camera_tick)

    # ══════════════════════════════════════════════════════════════════
    # Detection & classification
    # ══════════════════════════════════════════════════════════════════

    def _detect_and_classify(
        self, frame: np.ndarray, annotated: np.ndarray
    ) -> list[tuple[int, str | None, float]]:
        """Detect and classify both hands; return list of (center_x, label, conf).

        MediaPipe mode: delegate entirely to MediaPipeRecognizer.detect()
                        which also draws landmarks onto *annotated*.
        CNN mode:       use HandSegmenter to find and crop each hand,
                        run CNNClassifier on each crop, draw the extended-square
                        bounding boxes on *annotated*.
        """
        recognizer = self.recognizer_var.get()

        # ── MediaPipe mode ─────────────────────────────────────────
        if recognizer == "MediaPipe":
            if self.mp_recognizer is None:
                return []
            return self.mp_recognizer.detect(annotated)

        # ── CNN mode ───────────────────────────────────────────────
        if recognizer == "CNN":
            if self.model is None or self.hand_segmenter is None:
                return []

            mask  = self.hand_segmenter.segment(frame)
            crops = self.hand_segmenter.extract_hand_crops(frame, mask)

            if not crops:
                return []

            detected: list[tuple[int, str | None, float]] = []

            for crop_img, (x1, y1, x2, y2) in crops:
                if crop_img.size == 0:
                    continue

                try:
                    confidence, label = self.model.predict_BGR_ndarray(crop_img)
                except Exception as exc:
                    self.status_var.set(f"Felismerési hiba: {exc}")
                    continue

                
                cv2.imwrite(os.path.join("gui_images_sent_to_cnn", f"{self.saved_img_idx:03}.png"), crop_img)
                self.saved_img_idx += 1

                # min_confidence check made by CNNClassifier
                if label.startswith("uncertain"):
                    label = None

                center_x = (x1 + x2) // 2
                detected.append((center_x, label, confidence))

                # Draw the extended-square bounding box on the annotated frame
                color  = (190, 110, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                """
                shown = (
                    f"{GESTURE_NAMES.get(label, label)} {confidence:.0%}"
                    if label
                    else f"? {confidence:.0%}"
                )
                cv2.putText(
                    annotated, shown, (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 190, 80), 2
                )
                """

            # Sort left-to-right
            detected.sort(key=lambda item: item[0])
            return detected[:2]

        return []

    # ══════════════════════════════════════════════════════════════════
    # HSV helpers
    # ══════════════════════════════════════════════════════════════════

    def _get_hsv_bounds(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Parse and validate the HSV StringVars; return (lower, upper) arrays."""
        values = [
            int(self.hsv_h_min_var.get()),
            int(self.hsv_s_min_var.get()),
            int(self.hsv_v_min_var.get()),
            int(self.hsv_h_max_var.get()),
            int(self.hsv_s_max_var.get()),
            int(self.hsv_v_max_var.get()),
        ]
        h_min, s_min, v_min, h_max, s_max, v_max = values

        if not (0 <= h_min <= 360 and 0 <= h_max <= 360):
            raise ValueError("A HSV H értéke 0 és 360 közé essen.")
        if not (0 <= s_min <= 100 and 0 <= s_max <= 100):
            raise ValueError("A HSV S értéke 0 és 100 közé essen.")
        if not (0 <= v_min <= 100 and 0 <= v_max <= 100):
            raise ValueError("A HSV V értéke 0 és 100 közé essen.")
        if h_min > h_max or s_min > s_max or v_min > v_max:
            raise ValueError("Minden HSV alsó érték legyen kisebb a felsőnél.")

        return (
            np.array([h_min, s_min, v_min], dtype=np.uint8),
            np.array([h_max, s_max, v_max], dtype=np.uint8),
        )

    # ══════════════════════════════════════════════════════════════════
    # Game UI updates
    # ══════════════════════════════════════════════════════════════════

    def _on_round_result(self, result: dict) -> None:
        """Update score and round-outcome labels from a GameLogic result dict."""
        winner = result["winner"]
        scores = result["scores"]
        rnd    = result["round_number"]

        if winner == "draw":
            outcome = "Döntetlen!"
        elif winner == "left":
            outcome = "A bal játékos nyert!"
        else:
            outcome = "A jobb játékos nyert!"

        self.score_var.set(f"{scores[0]}     :     {scores[1]}")
        self.result_var.set(f"{rnd}. kör  |  {outcome}")
        self.status_var.set(
            "Kör kész - új körhöz mozgassátok meg újra a kezeteket."
        )

    # ══════════════════════════════════════════════════════════════════
    # Settings / game control
    # ══════════════════════════════════════════════════════════════════

    def _apply_settings(self):
        try:
            confidence = float(self.confidence_var.get())
            fps        = float(self.detector_fps_var.get())
            n          = int(self.detector_n_var.get())
            epsilon    = float(self.detector_eps_var.get())
            lower, upper = self._get_hsv_bounds()

            if not 0.0 <= confidence <= 1.0:
                raise ValueError("A biztonsági küszöb 0 és 1 közötti érték legyen.")
            if fps <= 0:
                raise ValueError("FPS must be > 0.")
            if n < 2:
                raise ValueError("N must be >= 2.")
            if epsilon < 0:
                raise ValueError("EPS must be >= 0.")
            if self.recognizer_var.get() == "CNN" and self.model is None:
                raise ValueError(
                    "A CNN modell nincs betöltve. Válassz MediaPipe módot "
                    "vagy ellenőrizd a modellfájlt."
                )

            # Apply confidence to CNN model
            if self.model is not None:
                self.model.min_confidence = confidence

            # Apply all three params to MovementDetector
            if self.movement_detector is not None:
                self.movement_detector.fps     = fps
                self.movement_detector.n       = n
                self.movement_detector.epsilon = epsilon
                self.movement_detector.frames  = deque(maxlen=n)

            # Recreate HandSegmenter with the new HSV bounds
            self.hand_segmenter = HandSegmenter(lower, upper)

            self.status_var.set(
                f"Beállítások alkalmazva. Felismerő: {self.recognizer_var.get()}."
            )

        except (ValueError, TypeError) as exc:
            messagebox.showerror("Hibás beállítás", str(exc))

    def _new_game(self):
        self.game_logic.start_game()
        self.score_var.set("0     :     0")
        self.left_move_var.set("—")
        self.right_move_var.set("—")
        self.result_var.set("Új játék indult. Mutassátok egyszerre a kezeteket!")
        self.status_var.set("Játék folyamatban - automatikus felismerés aktív.")

    def _reset_score(self):
        self.game_logic.reset()
        self.score_var.set("-     :     -")
        self.left_move_var.set("—")
        self.right_move_var.set("—")
        self.result_var.set("A pontszám nullázva.")

    # ══════════════════════════════════════════════════════════════════
    # Frame display
    # ══════════════════════════════════════════════════════════════════

    def _show_frame(self, frame: np.ndarray) -> None:
        """Scale *frame* to fill the video label while preserving aspect ratio."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        target_w = self.video_label.winfo_width()
        target_h = self.video_label.winfo_height()
        if target_w <= 1 or target_h <= 1:
            return

        h, w = rgb.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x = (target_w - new_w) // 2
        y = (target_h - new_h) // 2
        canvas[y:y + new_h, x:x + new_w] = resized

        self.preview_image = ImageTk.PhotoImage(Image.fromarray(canvas))
        self.video_label.configure(image=self.preview_image, text="")

    # ══════════════════════════════════════════════════════════════════
    # Teardown
    # ══════════════════════════════════════════════════════════════════

    def _on_close(self):
        self.camera_running = False
        self.webcam = None          # triggers Webcam.__del__ → cv2 release
        if self.mp_recognizer is not None:
            self.mp_recognizer.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = RockPaperScissorsGUI(root)
    root.mainloop()

