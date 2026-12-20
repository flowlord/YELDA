"""Local desktop interface for YELDA. Run with Python 3.11+."""
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

ROOT = Path(__file__).resolve().parent
RESOLUTIONS = {"720p": 1280, "1080p": 1920, "4K": 3840, "8K": 7680, "16K": 15360}


def build_command(kind, source, output, resolution, mode, engine=""):
    video = kind == "Video"
    script = "upscale_video_16k.py" if video else "upscale_image_16k.py"
    cmd = [sys.executable, "-u", str(ROOT / script), str(source),
           "--output", str(output), "--long-edge", str(RESOLUTIONS[resolution])]
    if video:
        quality, speed = {"Fast": (29, 5), "Balanced": (23, 3), "Quality": (18, 0)}[mode]
        cmd += ["--quality", str(quality), "--encoder-speed", str(speed), "--chunk-frames", "48"]
    elif mode == "Quality":
        cmd += ["--passes", "2"]
    if engine:
        cmd += ["--weights", engine]
    return cmd


class App:
    def __init__(self, root):
        self.root = root
        root.title("YELDA | AI Upscaler")
        root.geometry("660x580")
        root.minsize(540, 500)
        self.kind = tk.StringVar(value="Video")
        self.source = tk.StringVar()
        self.resolution = tk.StringVar(value="1080p")
        self.mode = tk.StringVar(value="Balanced")
        self.engine = tk.StringVar()
        self.status = tk.StringVar(value="Choose a local file.")
        self.events = queue.Queue()
        self.running = False
        self.output = None
        self.controls = []
        panel = ttk.Frame(root, padding=24)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="YELDA", font=("TkDefaultFont", 26, "bold")).pack(anchor="w")
        ttk.Label(panel, text="NVIDIA CUDA · FP16 · HEVC NVENC · 16K tiled").pack(anchor="w", pady=(0, 16))
        for label, variable, values in [
            ("Media", self.kind, ("Image", "Video")),
            ("Resolution · longest edge", self.resolution, tuple(RESOLUTIONS)),
            ("Processing", self.mode, ("Fast", "Balanced", "Quality"))
        ]:
            ttk.Label(panel, text=label).pack(anchor="w")
            row = ttk.Frame(panel)
            row.pack(fill="x", pady=(4, 10))
            for value in values:
                button = ttk.Radiobutton(row, text=value, value=value, variable=variable,
                    command=self.change_kind if variable is self.kind else None)
                button.pack(side="left", padx=(0, 12))
                self.controls.append(button)
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=6)
        ttk.Entry(row, textvariable=self.source, state="readonly").pack(side="left", fill="x", expand=True)
        browse = ttk.Button(row, text="Upload / Browse", command=self.browse)
        browse.pack(side="left", padx=(8, 0))
        self.controls.append(browse)
        engine = ttk.Button(panel, text="Optional: select x4 model weights (.pth)", command=self.choose_engine)
        engine.pack(anchor="w")
        self.controls.append(engine)
        self.start = ttk.Button(panel, text="Start upscale", command=self.run)
        self.start.pack(fill="x", pady=10)
        self.controls.append(self.start)
        self.progress = ttk.Progressbar(panel, mode="indeterminate")
        self.progress.pack(fill="x")
        ttk.Label(panel, textvariable=self.status, wraplength=560).pack(anchor="w", pady=6)
        self.log = tk.Text(panel, height=6, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        self.open = ttk.Button(panel, text="Open output folder", command=self.open_folder, state="disabled")
        self.open.pack(anchor="e", pady=(8, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def change_kind(self):
        self.source.set("")

    def browse(self):
        patterns = "*.mp4 *.mkv *.mov *.webm *.avi *.m4v" if self.kind.get() == "Video" else "*.png *.jpg *.jpeg *.webp *.bmp *.tiff"
        path = filedialog.askopenfilename(filetypes=[("Media", patterns), ("All files", "*")])
        if path:
            self.source.set(path)

    def choose_engine(self):
        path = filedialog.askopenfilename(title="Select Real-ESRGAN x4 weights (.pth)")
        if path:
            self.engine.set(path)

    def run(self):
        source = Path(self.source.get())
        if not source.is_file():
            messagebox.showerror("YELDA", "Choose a valid source file.")
            return
        resolution = self.resolution.get()
        if resolution == "16K":
            warning = "16K requires substantial memory, disk space and time."
            if self.kind.get() == "Video":
                warning += ("\n\nNVENC cannot encode a single 16K frame on the RTX A4500. "
                            "This experimental MKV contains four synchronized HEVC tracks "
                            "(top left, top right, bottom left, bottom right). "
                            "Most players show only one quarter. A 2x2 compositor and four "
                            "NVENC sessions are required for this workflow.")
            if not messagebox.askyesno("16K", warning + "\n\nContinue?", default="no"):
                return
        suffix = ".mkv" if self.kind.get() == "Video" else ".png"
        output = source.with_name(source.stem + "_YELDA_" + resolution + suffix)
        index = 1
        while output.exists():
            output = source.with_name(source.stem + "_YELDA_" + resolution + "_" + str(index) + suffix)
            index += 1
        cmd = build_command(self.kind.get(), source, output, resolution, self.mode.get(), self.engine.get())
        self.output = output
        self.running = True
        for control in self.controls:
            control.configure(state="disabled")
        self.open.configure(state="disabled")
        self.status.set("Preparing engine and processing...")
        self.progress.start(12)
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        threading.Thread(target=self.worker, args=(cmd,), daemon=True).start()

    def worker(self, cmd):
        try:
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                    errors="replace", env=env, stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                for line in proc.stdout:
                    self.events.put(("log", line))
                code = proc.wait()
            self.events.put(("done", code))
        except Exception as exc:
            self.events.put(("log", str(exc)))
            self.events.put(("done", 1))

    def poll(self):
        for _ in range(100):
            try:
                event, value = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "log":
                self.log.configure(state="normal")
                self.log.insert("end", value.rstrip() + "\n")
                self.log.see("end")
                self.log.configure(state="disabled")
                self.status.set(value.strip()[:240])
            else:
                self.running = False
                self.progress.stop()
                for control in self.controls:
                    control.configure(state="normal")
                if value == 0 and self.output.is_file() and self.output.stat().st_size:
                    self.status.set("Completed: " + self.output.name)
                    self.open.configure(state="normal")
                else:
                    self.status.set("Processing failed. See log for details.")
        self.root.after(100, self.poll)

    def open_folder(self):
        folder = str(self.output.parent)
        try:
            if os.name == "nt":
                os.startfile(folder)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", folder])
        except OSError as exc:
            messagebox.showerror("YELDA", str(exc))

    def close(self):
        if self.running:
            messagebox.showinfo("YELDA", "Wait for the current job to finish before closing.")
        else:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
