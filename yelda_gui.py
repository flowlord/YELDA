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
    if mode == "CPU (no AI)":
        cmd += ["--cpu-only"]
    if video:
        quality, speed = {"Fast": (32, 5), "Balanced": (27, 4),
                          "Quality": (18, 2), "CPU (no AI)": (27, 5)}[mode]
        cmd += ["--quality", str(quality), "--encoder-speed", str(speed),
                "--workers", "1", "--chunk-frames", "4" if resolution == "16K" else "12",
                "--codec", "vp9" if resolution == "16K" else "auto"]
    elif mode == "Quality":
        cmd += ["--passes", "2"]
    if engine and mode != "CPU (no AI)":
        cmd += ["--engine", engine]
    return cmd


class App:
    def __init__(self, root):
        self.root = root
        root.title("YELDA | AI Upscaler")
        root.geometry("710x680")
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
        bg, surface, ink, muted, accent = "#151419", "#29272f", "#faf7fb", "#bcb7c5", "#ffabc1"
        root.configure(bg=bg)
        style = ttk.Style(root)
        style.theme_use("clam")
        font = "Segoe UI" if os.name == "nt" else "DejaVu Sans"
        style.configure(".", font=(font, 10), background=bg, foreground=ink)
        style.configure("Muted.TLabel", foreground=muted)
        for name in ("TButton", "Choice.TRadiobutton"):
            style.configure(name, background=surface, foreground=ink, padding=(9, 8),
                            borderwidth=0, anchor="center", focuscolor=accent)
            style.map(name, background=[("disabled", "#222127"), ("selected", accent),
                                        ("active", "#413943")],
                      foreground=[("disabled", muted), ("selected", bg)])
        style.layout("Choice.TRadiobutton", style.layout("TButton"))
        style.configure("Primary.TButton", background=accent, foreground=bg,
                        font=(font, 11, "bold"), padding=10)
        style.map("Primary.TButton", background=[("disabled", surface), ("active", "#ffcada")],
                  foreground=[("disabled", muted)])
        style.configure("Horizontal.TProgressbar", background=accent, troughcolor=surface,
                        bordercolor=bg, lightcolor=accent, darkcolor=accent, thickness=5)
        panel = ttk.Frame(root, padding=(26, 18))
        panel.pack(fill="both", expand=True)

        def row(gap=0):
            frame = ttk.Frame(panel)
            frame.pack(fill="x", pady=(gap, 0))
            return frame

        def button(parent, title, action):
            widget = ttk.Button(parent, text=title, command=action, cursor="hand2")
            self.controls.append(widget)
            return widget

        header = row()
        ttk.Label(header, text="YELDA", font=(font, 21, "bold")).pack(side="left")
        ttk.Label(header, text="Local upscaler", style="Muted.TLabel").pack(side="right")
        self.summary = tk.StringVar()
        self.description = tk.StringVar()
        self.filename = tk.StringVar()
        for title, variable, values, hint in [
            ("Source", self.kind, ("Video", "Image"), None),
            ("Resolution", self.resolution, tuple(RESOLUTIONS), self.summary),
            ("Processing", self.mode, ("Fast", "Balanced", "Quality", "CPU (no AI)"), self.description)
        ]:
            heading = row(14)
            ttk.Label(heading, text=title, font=(font, 10, "bold")).pack(side="left")
            if hint is not None:
                ttk.Label(heading, textvariable=hint, style="Muted.TLabel").pack(side="right")
            choices = row(5)
            for i, value in enumerate(values):
                choices.columnconfigure(i, weight=1, uniform="option")
                option = ttk.Radiobutton(choices, text=value, value=value, variable=variable,
                    style="Choice.TRadiobutton", cursor="hand2")
                option.grid(row=0, column=i, sticky="ew", padx=(0 if not i else 5, 0))
                self.controls.append(option)
            if variable is self.kind:
                source_row = row(7)
                button(source_row, "Browse…", self.browse).pack(side="right")
                ttk.Label(source_row, textvariable=self.filename, width=1, anchor="w",
                          style="Muted.TLabel").pack(side="left", fill="x", expand=True)
        actions = row(16)
        self.engine_button = button(actions, "AI engine…", self.choose_engine)
        self.engine_button.pack(side="left", fill="y", padx=(0, 8))
        self.start = button(actions, "Start upscale", self.run)
        self.start.configure(style="Primary.TButton")
        self.start.pack(fill="x", expand=True)
        self.progress = ttk.Progressbar(row(12), mode="indeterminate")
        self.progress.pack(fill="x")
        ttk.Label(row(7), textvariable=self.status, width=1).pack(fill="x")
        footer = row(10)
        ttk.Label(footer, text="Activity", style="Muted.TLabel").pack(side="left")
        self.open = ttk.Button(footer, text="Open output folder", command=self.open_folder, state="disabled")
        self.open.pack(side="right")
        self.log = tk.Text(panel, height=3, wrap="word", state="disabled", bg=surface, fg=muted,
                           relief="flat", padx=10, pady=7, font=("TkFixedFont", 9))
        self.log.pack(fill="both", expand=True, pady=(6, 0))
        self.previous_kind = self.kind.get()
        self.kind.trace_add("write", self.change_kind)
        for var in (self.source, self.resolution, self.mode, self.engine):
            var.trace_add("write", self.refresh)
        self.refresh()
        root.update_idletasks()
        root.minsize(max(590, panel.winfo_reqwidth()), panel.winfo_reqheight())
        root.bind("<Control-o>", lambda e: self.browse() if not self.running else None)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def refresh(self, *_):
        edge = RESOLUTIONS[self.resolution.get()]
        ext = "MKV" if self.kind.get() == "Video" else "PNG"
        self.summary.set(f"{ext}  ·  {edge:,} px longest edge")
        self.description.set({"Fast": "Shorter processing time", "Balanced": "Speed and detail",
                              "Quality": "More detail, longer export", "CPU (no AI)": "Standard resizing"}[self.mode.get()])
        name = Path(self.source.get()).name
        self.filename.set((name if len(name) <= 46 else name[:20] + "…" + name[-22:]) or "Choose a local file  ·  Ctrl+O")
        self.start.configure(text=f"Start upscale  ·  {self.resolution.get()}",
                             state="normal" if name and not self.running else "disabled")
        self.engine_button.configure(text="Change engine…" if self.engine.get() else "AI engine…",
            state="disabled" if self.running or self.mode.get() == "CPU (no AI)" else "normal")
        if not self.running:
            self.progress.configure(value=0)
            self.status.set("Saved next to the original file." if name else "Select a file to begin.")

    def change_kind(self, *_):
        if self.previous_kind == self.kind.get():
            return
        self.previous_kind = self.kind.get()
        self.source.set("")

    def browse(self):
        patterns = "*.mp4 *.mkv *.mov *.webm *.avi *.m4v" if self.kind.get() == "Video" else "*.png *.jpg *.jpeg *.webp *.bmp *.tiff"
        path = filedialog.askopenfilename(filetypes=[("Media", patterns), ("All files", "*")])
        if path:
            self.source.set(path)

    def choose_engine(self):
        path = filedialog.askopenfilename(title="Select Real-ESRGAN executable")
        if path:
            self.engine.set(path)

    def run(self):
        source = Path(self.source.get())
        if not source.is_file():
            messagebox.showerror("YELDA", "Choose a valid source file.")
            return
        resolution = self.resolution.get()
        if resolution == "16K" and not messagebox.askyesno("16K", "16K requires substantial RAM, disk space and time. Codec support is not guaranteed. Continue?"):
            return
        suffix = ".mkv" if self.kind.get() == "Video" else ".png"
        output = source.with_name(source.stem + "_YELDA_" + resolution + suffix)
        index = 1
        while output.exists():
            output = source.with_name(source.stem + "_YELDA_" + resolution + "_" + str(index) + suffix)
            index += 1
        cmd = build_command(self.kind.get(), source, output, resolution, self.mode.get(), "" if self.mode.get() == "CPU (no AI)" else self.engine.get())
        self.output = output
        self.running = True
        for control in self.controls:
            control.configure(state="disabled")
        self.open.configure(state="disabled")
        self.status.set("Preparing engine and processing...")
        self.progress.configure(mode="indeterminate", value=0)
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
                if value.startswith("[PROGRESS] "):
                    parts = value[len("[PROGRESS] "):].strip().split(" | ")
                    try:
                        percent = float(parts[0].rstrip("%"))
                    except ValueError:
                        pass
                    else:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", value=percent)
                    self.status.set("  ·  ".join(parts[:4]))

            else:
                self.running = False
                self.progress.stop()
                for control in self.controls:
                    control.configure(state="normal")
                self.refresh()
                if value == 0 and self.output.is_file() and self.output.stat().st_size:
                    self.progress.configure(mode="determinate", value=100)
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
