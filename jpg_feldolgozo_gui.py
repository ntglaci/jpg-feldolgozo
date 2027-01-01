from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image


def process_image(
    input_path: Path,
    output_path: Path,
    denoise_level: int = 6,
    blur_sigma: float = 0.35,
    sharpen: bool = False,
    jpeg_quality: int = 90,
    output_format: str = "JPEG",
) -> None:
    img_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Failed to read image: {input_path}")

    # 1. Denoise (0..6 scale mapped to Non-Local Means strength)
    if denoise_level > 0:
        strength = denoise_level * 2.5
        img_bgr = cv2.fastNlMeansDenoisingColored(
            img_bgr,
            None,
            h=strength,
            hColor=strength,
            templateWindowSize=7,
            searchWindowSize=21,
        )

    # 2. Blur (Gaussian blur with sigma in pixels)
    if blur_sigma > 0:
        radius = max(1, int(np.ceil(blur_sigma * 3)))
        ksize = radius * 2 + 1
        img_bgr = cv2.GaussianBlur(
            img_bgr, (ksize, ksize), sigmaX=blur_sigma, sigmaY=blur_sigma
        )

    # 3. Sharpen (unsharp mask when enabled)
    if sharpen:
        blurred = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.0)
        img_bgr = cv2.addWeighted(img_bgr, 1.5, blurred, -0.5, 0)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    fmt = output_format.upper()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt in {"TIF", "TIFF"}:
        if pil_img.mode not in {"RGB", "RGBA", "L"}:
            pil_img = pil_img.convert("RGB")
        pil_img.save(
            output_path.with_suffix(".tif"),
            format="TIFF",
            compression="raw",
        )
    else:
        if pil_img.mode not in {"RGB", "L"}:
            pil_img = pil_img.convert("RGB")
        pil_img.save(
            output_path.with_suffix(".jpg"),
            format="JPEG",
            quality=int(np.clip(jpeg_quality, 1, 100)),
            subsampling=0,
            optimize=True,
        )


def process_jpg(
    input_path: Path,
    output_path: Path,
    denoise_level: int = 6,
    blur_sigma: float = 0.35,
    sharpen: bool = False,
    jpeg_quality: int = 90,
) -> None:
    process_image(
        input_path=input_path,
        output_path=output_path,
        denoise_level=denoise_level,
        blur_sigma=blur_sigma,
        sharpen=sharpen,
        jpeg_quality=jpeg_quality,
        output_format="JPEG",
    )


class BatchJpgGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("JPG / TIF Batch Processor")
        self.root.resizable(False, False)

        self.input_var = tk.StringVar(value="./bemenet")
        self.output_var = tk.StringVar(value="./kimenet")
        self.denoise_var = tk.IntVar(value=6)
        self.blur_var = tk.DoubleVar(value=0.35)
        self.sharpen_var = tk.BooleanVar(value=False)
        self.format_var = tk.StringVar(value="TIF")
        self.quality_var = tk.IntVar(value=90)
        self.status_var = tk.StringVar(value="Ready")

        self._cancel_event = threading.Event()
        self._running = False

        self._build_ui()
        self._on_format_change()

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 6}
        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=0, sticky="nsew")

        # Input folder
        ttk.Label(main, text="Input folder:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(main, textvariable=self.input_var, width=38).grid(row=0, column=1, **pad)
        ttk.Button(main, text="Browse...", command=self._pick_input).grid(row=0, column=2, **pad)

        # Output folder
        ttk.Label(main, text="Output folder:").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(main, textvariable=self.output_var, width=38).grid(row=1, column=1, **pad)
        ttk.Button(main, text="Browse...", command=self._pick_output).grid(row=1, column=2, **pad)

        # Denoise slider (0 - 6)
        self._add_slider_row(
            main,
            row=2,
            label="Denoise level (0-6):",
            variable=self.denoise_var,
            from_=0,
            to=6,
            is_int=True,
        )

        # Blur sigma slider (0.0 - 3.0)
        self._add_slider_row(
            main,
            row=3,
            label="Blur sigma (px):",
            variable=self.blur_var,
            from_=0.0,
            to=3.0,
            is_int=False,
        )

        # Sharpen toggle
        ttk.Label(main, text="Sharpen:").grid(row=4, column=0, sticky="w", **pad)
        ttk.Checkbutton(main, text="Enable unsharp mask", variable=self.sharpen_var).grid(
            row=4, column=1, columnspan=2, sticky="w", **pad
        )

        # Output format selector
        ttk.Label(main, text="Output format:").grid(row=5, column=0, sticky="w", **pad)
        fmt_combo = ttk.Combobox(
            main,
            textvariable=self.format_var,
            values=["TIF", "JPEG"],
            state="readonly",
            width=12,
        )
        fmt_combo.grid(row=5, column=1, sticky="w", **pad)
        fmt_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_format_change())

        # JPEG quality slider (1 - 100)
        self.quality_label, self.quality_scale, self.quality_value_lbl = self._add_slider_row(
            main,
            row=6,
            label="JPEG quality (1-100):",
            variable=self.quality_var,
            from_=1,
            to=100,
            is_int=True,
        )

        # Progress bar
        self.progress = ttk.Progressbar(main, mode="determinate", length=430)
        self.progress.grid(row=7, column=0, columnspan=3, padx=10, pady=(10, 4))

        # Status label
        ttk.Label(main, textvariable=self.status_var).grid(
            row=8, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 8)
        )

        # Action buttons
        btn_frame = ttk.Frame(main)
        btn_frame.grid(row=9, column=0, columnspan=3, sticky="e", padx=10, pady=(4, 0))
        self.cancel_btn = ttk.Button(
            btn_frame, text="Cancel", command=self._cancel, state="disabled"
        )
        self.cancel_btn.pack(side="left", padx=(0, 8))
        self.run_btn = ttk.Button(btn_frame, text="Start Processing", command=self._start)
        self.run_btn.pack(side="left")

    def _add_slider_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.Variable,
        from_: float,
        to: float,
        is_int: bool,
    ) -> tuple[ttk.Label, ttk.Scale, ttk.Label]:
        lbl = ttk.Label(parent, text=label)
        lbl.grid(row=row, column=0, sticky="w", padx=10, pady=6)

        value_lbl = ttk.Label(parent, width=7, anchor="e")
        value_lbl.grid(row=row, column=2, sticky="e", padx=10, pady=6)

        def sync_label(val: str) -> None:
            num = float(val)
            if is_int:
                rounded = int(round(num))
                variable.set(rounded)
                value_lbl.config(text=f"{rounded}")
            else:
                rounded = round(num, 2)
                variable.set(rounded)
                value_lbl.config(text=f"{rounded:.2f}")

        scale = ttk.Scale(
            parent,
            from_=from_,
            to=to,
            variable=variable,
            orient="horizontal",
            length=230,
            command=sync_label,
        )
        scale.grid(row=row, column=1, sticky="ew", padx=10, pady=6)
        sync_label(str(variable.get()))
        return lbl, scale, value_lbl

    def _on_format_change(self) -> None:
        is_tif = self.format_var.get().upper() in {"TIF", "TIFF"}
        state = "disabled" if is_tif else "normal"
        self.quality_scale.config(state=state)
        self.quality_label.config(foreground="#777777" if is_tif else "")
        self.quality_value_lbl.config(text="N/A" if is_tif else f"{int(self.quality_var.get())}")

    def _pick_input(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.input_var.get() or ".")
        if folder:
            self.input_var.set(folder)

    def _pick_output(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.output_var.get() or ".")
        if folder:
            self.output_var.set(folder)

    def _start(self) -> None:
        if self._running:
            return

        src = Path(self.input_var.get())
        dst = Path(self.output_var.get())
        if not src.exists() or not src.is_dir():
            messagebox.showerror("Invalid Folder", f"Input folder does not exist:\n{src}")
            return

        files = [p for p in src.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"}]
        if not files:
            messagebox.showinfo("No Files", "No .jpg or .jpeg files found in the input folder.")
            return

        out_fmt = self.format_var.get().upper()
        params = {
            "denoise_level": int(self.denoise_var.get()),
            "blur_sigma": float(self.blur_var.get()),
            "sharpen": bool(self.sharpen_var.get()),
            "jpeg_quality": int(self.quality_var.get()),
            "output_format": out_fmt,
        }

        self._cancel_event.clear()
        self._running = True
        self.run_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.progress.config(maximum=len(files), value=0)
        self.status_var.set(f"Processing 0 / {len(files)}...")

        threading.Thread(
            target=self._worker,
            args=(src, dst, files, params),
            daemon=True,
        ).start()

    def _cancel(self) -> None:
        self._cancel_event.set()
        self.status_var.set("Cancelling...")

    def _worker(
        self,
        src: Path,
        dst: Path,
        files: list[Path],
        params: dict,
    ) -> None:
        completed = 0
        errors: list[str] = []
        suffix = ".tif" if params.get("output_format", "JPEG").upper() in {"TIF", "TIFF"} else ".jpg"

        def run_one(file_path: Path) -> None:
            if self._cancel_event.is_set():
                return
            rel = file_path.relative_to(src)
            out_file = dst / rel.with_suffix(suffix)
            process_image(
                input_path=file_path,
                output_path=out_file,
                **params,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_one, f) for f in files]
            for fut in futures:
                if self._cancel_event.is_set():
                    break
                try:
                    fut.result()
                except Exception as exc:
                    errors.append(str(exc))
                completed += 1
                self.root.after(0, self._on_progress, completed, len(files))

        self.root.after(0, self._on_finished, completed, len(files), errors)

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.config(value=done)
        self.status_var.set(f"Processing {done} / {total}...")

    def _on_finished(self, done: int, total: int, errors: list[str]) -> None:
        self._running = False
        self.run_btn.config(state="normal")
        self.cancel_btn.config(state="disabled")

        if self._cancel_event.is_set():
            self.status_var.set(f"Cancelled at {done} / {total}.")
        elif errors:
            self.status_var.set(f"Done with {len(errors)} error(s).")
            messagebox.showwarning("Completed with Errors", "\n".join(errors[:10]))
        else:
            self.status_var.set(f"Done: {total} file(s) processed.")
            messagebox.showinfo("Complete", f"Processed {total} file(s).")


def main() -> None:
    root = tk.Tk()
    BatchJpgGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
