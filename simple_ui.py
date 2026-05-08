import os
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk

from run_project import (
    IMAGE_SIZE,
    build_feature_extractor,
    get_saved_input_shape,
    img_to_array,
    load_class_names,
    load_img,
    load_trained_head,
)


DISPLAY_ALIASES = {
    "squirells": "squirrel",
}

DEFAULT_UNKNOWN_THRESHOLD = 0.65
DEFAULT_MARGIN_THRESHOLD = 0.15

COLORS = {
    "bg": "#0f172a",
    "card": "#111827",
    "card_alt": "#1f2937",
    "text": "#e5e7eb",
    "muted": "#9ca3af",
    "accent": "#22d3ee",
    "accent_soft": "#164e63",
    "good": "#34d399",
    "warn": "#f59e0b",
    "bad": "#f87171",
}


class RoundedButton(tk.Canvas):
    def __init__(
        self,
        parent: tk.Widget,
        text: str,
        command,
        width: int = 140,
        height: int = 40,
        radius: int = 16,
        bg_color: str = "#22d3ee",
        hover_color: str = "#67e8f9",
        text_color: str = "#082f49",
        font=("Segoe UI", 10, "bold"),
    ):
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=parent.cget("bg"),
            highlightthickness=0,
            bd=0,
            relief=tk.FLAT,
        )
        self.command = command
        self.label = text
        self.radius = radius
        self.normal_color = bg_color
        self.hover_color = hover_color
        self.text_color = text_color
        self.font = font
        self._current_color = self.normal_color

        self._draw()
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _draw(self):
        self.delete("all")
        width = int(self.cget("width"))
        height = int(self.cget("height"))
        self._create_rounded_rect(1, 1, width - 1, height - 1, self.radius, self._current_color)
        self.create_text(
            width // 2,
            height // 2,
            text=self.label,
            fill=self.text_color,
            font=self.font,
        )

    def _create_rounded_rect(self, x1, y1, x2, y2, radius, color):
        points = [
            x1 + radius,
            y1,
            x2 - radius,
            y1,
            x2,
            y1,
            x2,
            y1 + radius,
            x2,
            y2 - radius,
            x2,
            y2,
            x2 - radius,
            y2,
            x1 + radius,
            y2,
            x1,
            y2,
            x1,
            y2 - radius,
            x1,
            y1 + radius,
            x1,
            y1,
        ]
        self.create_polygon(points, smooth=True, fill=color, outline=color)

    def _on_enter(self, _event):
        self._current_color = self.hover_color
        self._draw()

    def _on_leave(self, _event):
        self._current_color = self.normal_color
        self._draw()

    def _on_click(self, _event):
        if callable(self.command):
            self.command()


class AnimalClassifierUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Astra Animal Vision")
        self.root.geometry("1120x760")
        self.root.minsize(980, 680)
        self.root.configure(bg=COLORS["bg"])

        self.artifacts_dir = Path("artifacts")
        self.selected_image = tk.StringVar(value="")
        self.status_text = tk.StringVar(value="Loading model...")
        self.threshold_text = tk.StringVar(value="Unknown threshold: 65%")
        self.result_title_text = tk.StringVar(value="No prediction yet")
        self.result_meta_text = tk.StringVar(value="Choose an image to start")
        self.detail_text = tk.StringVar(value="")
        self.preview_image_tk = None

        self.feature_extractor = None
        self.model = None
        self.class_names = []
        self.class_centroids = None
        self.distance_threshold = None
        self.unknown_threshold = DEFAULT_UNKNOWN_THRESHOLD
        self.prob_rows = []

        self._build_layout()
        self._load_models()

    def _build_layout(self):
        container = tk.Frame(self.root, bg=COLORS["bg"], padx=20, pady=20)
        container.pack(fill=tk.BOTH, expand=True)

        header = tk.Frame(container, bg=COLORS["bg"])
        header.pack(fill=tk.X, pady=(0, 14))

        tk.Label(
            header,
            text="Astra Animal Vision",
            font=("Segoe UI", 24, "bold"),
            fg=COLORS["text"],
            bg=COLORS["bg"],
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Classify trained classes with uncertainty-aware unknown detection",
            font=("Segoe UI", 10),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
        ).pack(anchor="w", pady=(4, 0))

        content = tk.Frame(container, bg=COLORS["bg"])
        content.pack(fill=tk.BOTH, expand=True)

        left_card = tk.Frame(content, bg=COLORS["card"], padx=16, pady=16, highlightthickness=1, highlightbackground="#374151")
        left_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right_card = tk.Frame(content, bg=COLORS["card_alt"], padx=16, pady=16, width=340, highlightthickness=1, highlightbackground="#374151")
        right_card.pack(side=tk.RIGHT, fill=tk.Y, padx=(14, 0))
        right_card.pack_propagate(False)

        tk.Label(left_card, text="Input", font=("Segoe UI", 12, "bold"), fg=COLORS["text"], bg=COLORS["card"]).pack(anchor="w")

        input_row = tk.Frame(left_card, bg=COLORS["card"])
        input_row.pack(fill=tk.X, pady=(10, 0))

        self.path_entry = tk.Entry(
            input_row,
            textvariable=self.selected_image,
            bg="#0b1220",
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief=tk.FLAT,
            font=("Consolas", 10),
        )
        self.path_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8)

        browse_btn = RoundedButton(
            input_row,
            text="Browse",
            command=self._browse_image,
            width=110,
            height=34,
            radius=14,
            bg_color=COLORS["accent_soft"],
            hover_color="#155e75",
            text_color=COLORS["text"],
            font=("Segoe UI", 9, "bold"),
        )
        browse_btn.pack(side=tk.LEFT, padx=(8, 0))

        controls = tk.Frame(left_card, bg=COLORS["card"])
        controls.pack(fill=tk.X, pady=(12, 0))

        classify_btn = RoundedButton(
            controls,
            text="Classify Image",
            command=self._classify,
            width=160,
            height=40,
            radius=18,
            bg_color=COLORS["accent"],
            hover_color="#67e8f9",
            text_color="#082f49",
            font=("Segoe UI", 10, "bold"),
        )
        classify_btn.pack(side=tk.LEFT)

        threshold_slider = tk.Scale(
            controls,
            from_=40,
            to=95,
            orient=tk.HORIZONTAL,
            command=self._on_threshold_change,
            showvalue=False,
            length=190,
            bg=COLORS["card"],
            fg=COLORS["muted"],
            highlightthickness=0,
            troughcolor="#111827",
            activebackground=COLORS["accent"],
        )
        threshold_slider.set(int(DEFAULT_UNKNOWN_THRESHOLD * 100))
        threshold_slider.pack(side=tk.LEFT, padx=(14, 8))

        tk.Label(
            controls,
            textvariable=self.threshold_text,
            fg=COLORS["muted"],
            bg=COLORS["card"],
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        tk.Label(left_card, textvariable=self.status_text, fg=COLORS["accent"], bg=COLORS["card"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(12, 2))

        self.supported_label = tk.Label(
            left_card,
            text="Supported classes: loading...",
            fg=COLORS["muted"],
            bg=COLORS["card"],
            justify=tk.LEFT,
            wraplength=620,
        )
        self.supported_label.pack(anchor="w", pady=(0, 10))

        result_card = tk.Frame(left_card, bg="#0b1220", padx=14, pady=12)
        result_card.pack(fill=tk.X)

        tk.Label(result_card, text="Prediction", fg=COLORS["muted"], bg="#0b1220", font=("Segoe UI", 9)).pack(anchor="w")
        tk.Label(result_card, textvariable=self.result_title_text, fg=COLORS["text"], bg="#0b1220", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        tk.Label(result_card, textvariable=self.result_meta_text, fg=COLORS["muted"], bg="#0b1220", font=("Segoe UI", 10)).pack(anchor="w", pady=(2, 0))

        tk.Label(left_card, text="Confidence Distribution", font=("Segoe UI", 11, "bold"), fg=COLORS["text"], bg=COLORS["card"]).pack(anchor="w", pady=(14, 8))

        self.bars_container = tk.Frame(left_card, bg=COLORS["card"])
        self.bars_container.pack(fill=tk.X)

        for _ in range(6):
            row = self._create_bar_row(self.bars_container)
            row["frame"].pack(fill=tk.X, pady=3)
            self.prob_rows.append(row)

        tk.Label(left_card, text="Details", font=("Segoe UI", 10, "bold"), fg=COLORS["text"], bg=COLORS["card"]).pack(anchor="w", pady=(12, 6))

        self.details_label = tk.Label(
            left_card,
            textvariable=self.detail_text,
            fg=COLORS["muted"],
            bg=COLORS["card"],
            justify=tk.LEFT,
            anchor="w",
            wraplength=640,
        )
        self.details_label.pack(fill=tk.X)

        tk.Label(right_card, text="Image Preview", font=("Segoe UI", 12, "bold"), fg=COLORS["text"], bg=COLORS["card_alt"]).pack(anchor="w")

        self.preview_canvas = tk.Label(
            right_card,
            text="No image selected",
            bg="#0b1220",
            fg=COLORS["muted"],
            anchor="center",
            font=("Segoe UI", 10),
        )
        self.preview_canvas.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

    def _create_bar_row(self, parent: tk.Widget):
        row_frame = tk.Frame(parent, bg=COLORS["card"])
        name_label = tk.Label(row_frame, text="-", width=12, anchor="w", fg=COLORS["text"], bg=COLORS["card"], font=("Segoe UI", 9))
        name_label.pack(side=tk.LEFT)

        bar_bg = tk.Canvas(row_frame, width=300, height=16, bg="#0b1220", highlightthickness=0)
        bar_bg.pack(side=tk.LEFT, padx=(8, 8))
        bar_fg = bar_bg.create_rectangle(0, 0, 0, 16, fill=COLORS["accent"], width=0)

        pct_label = tk.Label(row_frame, text="0.00%", width=8, anchor="e", fg=COLORS["muted"], bg=COLORS["card"], font=("Consolas", 9))
        pct_label.pack(side=tk.LEFT)

        return {"frame": row_frame, "name": name_label, "canvas": bar_bg, "rect": bar_fg, "pct": pct_label}

    def _on_threshold_change(self, value: str):
        pct = int(float(value))
        self.unknown_threshold = pct / 100.0
        self.threshold_text.set(f"Unknown threshold: {pct}%")

    def _load_models(self):
        self.root.update_idletasks()
        try:
            self.class_names = load_class_names(self.artifacts_dir)
            input_shape = get_saved_input_shape(self.artifacts_dir)
            self.model = load_trained_head(self.artifacts_dir, input_shape=input_shape, num_classes=len(self.class_names))
            self.feature_extractor = build_feature_extractor()
            self._build_open_set_profile()
            display_classes = [DISPLAY_ALIASES.get(name, name) for name in self.class_names]
            self.supported_label.configure(text="Supported classes: " + ", ".join(display_classes))
            self.status_text.set("Model ready")
            self.result_title_text.set("Ready")
            self.result_meta_text.set("Select an image to classify")
            self.detail_text.set("Model loaded successfully. The app can flag images as Unknown when confidence is weak or far from known classes.")
        except Exception as exc:
            self.status_text.set("Failed to load model.")
            self.result_title_text.set("Load Error")
            self.result_meta_text.set("Model could not be initialized")
            self.detail_text.set(f"Error while loading model: {exc}")
            messagebox.showerror("Model Load Error", str(exc))

    def _browse_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.selected_image.set(path)
            self._update_preview(Path(path))

    def _update_preview(self, image_path: Path):
        try:
            image = Image.open(image_path)
            image.thumbnail((260, 260))
            self.preview_image_tk = ImageTk.PhotoImage(image)
            self.preview_canvas.configure(image=self.preview_image_tk, text="")
        except Exception as exc:
            self.preview_canvas.configure(image="", text=f"Preview unavailable\n{exc}")

    def _interpret_prediction(self, probs: np.ndarray):
        sorted_indices = np.argsort(probs)[::-1]
        top_idx = int(sorted_indices[0])
        second_idx = int(sorted_indices[1]) if len(sorted_indices) > 1 else top_idx

        top_conf = float(probs[top_idx])
        second_conf = float(probs[second_idx])
        margin = top_conf - second_conf
        threshold = self.unknown_threshold

        is_unknown = top_conf < threshold or margin < DEFAULT_MARGIN_THRESHOLD
        predicted_name = DISPLAY_ALIASES.get(self.class_names[top_idx], self.class_names[top_idx])

        if is_unknown:
            result_label = "Unknown (outside trained classes)"
        else:
            result_label = predicted_name

        return result_label, predicted_name, top_conf, margin, sorted_indices

    def _build_open_set_profile(self):
        features_path = self.artifacts_dir / "bottleneck_features_train.npy"
        labels_path = self.artifacts_dir / "labels_train.npy"

        if not features_path.exists() or not labels_path.exists():
            self.class_centroids = None
            self.distance_threshold = None
            return

        features = np.load(features_path, mmap_mode="r")
        labels = np.load(labels_path)
        num_classes = len(self.class_names)

        centroids = np.zeros((num_classes, 512), dtype=np.float64)
        counts = np.zeros((num_classes,), dtype=np.int64)

        batch_size = 256
        for start in range(0, labels.shape[0], batch_size):
            end = min(start + batch_size, labels.shape[0])
            batch_embeddings = np.asarray(features[start:end]).mean(axis=(1, 2))
            batch_labels = labels[start:end]
            for class_idx in range(num_classes):
                mask = batch_labels == class_idx
                if np.any(mask):
                    centroids[class_idx] += batch_embeddings[mask].sum(axis=0)
                    counts[class_idx] += int(np.sum(mask))

        for class_idx in range(num_classes):
            if counts[class_idx] > 0:
                centroids[class_idx] /= counts[class_idx]

        min_dists = []
        for start in range(0, labels.shape[0], batch_size):
            end = min(start + batch_size, labels.shape[0])
            batch_embeddings = np.asarray(features[start:end]).mean(axis=(1, 2))
            deltas = batch_embeddings[:, None, :] - centroids[None, :, :]
            dists = np.sqrt(np.sum(deltas * deltas, axis=2))
            min_dists.extend(np.min(dists, axis=1).tolist())

        self.class_centroids = centroids
        self.distance_threshold = float(np.percentile(np.array(min_dists), 95))

    def _distance_unknown_check(self, bottleneck: np.ndarray):
        if self.class_centroids is None or self.distance_threshold is None:
            return False, None, None

        embedding = bottleneck[0].mean(axis=(0, 1))
        deltas = self.class_centroids - embedding[None, :]
        dists = np.sqrt(np.sum(deltas * deltas, axis=1))
        min_dist = float(np.min(dists))
        is_unknown = min_dist > self.distance_threshold
        return is_unknown, min_dist, self.distance_threshold

    def _classify(self):
        raw = self.selected_image.get().strip().strip('"').strip("'")
        if not raw:
            messagebox.showwarning("Missing input", "Please select an image first.")
            return

        image_path = Path(raw)

        if not image_path.exists():
            messagebox.showerror("Invalid path", f"Image not found: {image_path}")
            return

        if self.model is None or self.feature_extractor is None:
            messagebox.showerror("Model unavailable", "Model is not loaded yet.")
            return

        self.status_text.set("Classifying...")
        self.result_title_text.set("Running inference")
        self.result_meta_text.set("Extracting features and ranking classes")
        self.root.update_idletasks()

        try:
            self._update_preview(image_path)

            image = load_img(str(image_path), target_size=IMAGE_SIZE)
            image_array = img_to_array(image)
            image_array = np.expand_dims(image_array, axis=0)
            image_array /= 255.0

            bottleneck = self.feature_extractor.predict(image_array, verbose=0)
            probs = self.model.predict(bottleneck, verbose=0)[0]

            result_label, predicted_name, top_conf, margin, sorted_indices = self._interpret_prediction(probs)
            dist_unknown, min_dist, dist_threshold = self._distance_unknown_check(bottleneck)
            if dist_unknown:
                result_label = "Unknown (outside trained classes)"

            self.result_title_text.set(result_label)
            self.result_meta_text.set(
                f"Top known: {predicted_name} | Confidence: {top_conf * 100:.2f}% | Margin: {margin * 100:.2f}%"
            )
            self._render_probability_bars(probs, sorted_indices)

            details = [
                f"Image: {image_path}",
                "",
                "Model classes: " + ", ".join(DISPLAY_ALIASES.get(name, name) for name in self.class_names),
                (
                    f"Open-set distance: {min_dist:.4f} (threshold: {dist_threshold:.4f})"
                    if min_dist is not None and dist_threshold is not None
                    else "Open-set distance: unavailable"
                ),
                f"Unknown confidence threshold: {self.unknown_threshold * 100:.0f}%",
            ]
            self.detail_text.set("\n".join(details))
            self.status_text.set("Complete")
        except Exception as exc:
            self.status_text.set("Classification failed.")
            self.result_title_text.set("Prediction Error")
            self.result_meta_text.set("Could not classify selected image")
            self.detail_text.set(f"Error while classifying image: {exc}")
            messagebox.showerror("Prediction Error", str(exc))

    def _render_probability_bars(self, probs: np.ndarray, sorted_indices: np.ndarray):
        max_width = 300
        for row, idx in zip(self.prob_rows, sorted_indices):
            label = DISPLAY_ALIASES.get(self.class_names[int(idx)], self.class_names[int(idx)])
            prob = float(probs[int(idx)])
            width = int(max_width * prob)

            row["name"].configure(text=label)
            row["pct"].configure(text=f"{prob * 100:.2f}%")
            row["canvas"].coords(row["rect"], 0, 0, width, 16)

            if prob >= 0.75:
                row["canvas"].itemconfigure(row["rect"], fill=COLORS["good"])
            elif prob >= 0.45:
                row["canvas"].itemconfigure(row["rect"], fill=COLORS["warn"])
            else:
                row["canvas"].itemconfigure(row["rect"], fill=COLORS["bad"])


def main():
    _configure_tk_runtime()

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print("Unable to start Tkinter UI.")
        print(str(exc))
        print("\nTry reinstalling Python with Tcl/Tk support, or set TCL_LIBRARY/TK_LIBRARY environment variables.")
        return

    app = AnimalClassifierUI(root)
    _ = app
    root.mainloop()


def _configure_tk_runtime():
    if os.environ.get("TCL_LIBRARY") and os.environ.get("TK_LIBRARY"):
        return

    candidates = []

    # Typical CPython layout on Windows.
    base_prefix = Path(sys.base_prefix)
    candidates.append((base_prefix / "tcl" / "tcl8.6", base_prefix / "tcl" / "tk8.6"))

    # Typical venv parent layout where system Python owns the Tcl files.
    venv_exe = Path(sys.executable)
    python_root = venv_exe.parents[2] if len(venv_exe.parents) >= 3 else None
    if python_root is not None:
        candidates.append((python_root / "tcl" / "tcl8.6", python_root / "tcl" / "tk8.6"))

    for tcl_dir, tk_dir in candidates:
        if (tcl_dir / "init.tcl").exists() and (tk_dir / "tk.tcl").exists():
            os.environ.setdefault("TCL_LIBRARY", str(tcl_dir))
            os.environ.setdefault("TK_LIBRARY", str(tk_dir))
            return


if __name__ == "__main__":
    main()
