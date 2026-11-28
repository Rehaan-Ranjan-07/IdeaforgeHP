"""Always-on-top progress window for scripts/extract_dir9.py, read from its log.   pythonw tools/progress_dir9.py <log> [total]"""
import re, sys, time, tkinter as tk
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import ttk

log = Path(sys.argv[1]); total = int(sys.argv[2]) if len(sys.argv) > 2 else 182
root = tk.Tk(); root.title("9-direction extraction"); root.attributes("-topmost", True); root.geometry("360x120")
bar = ttk.Progressbar(root, length=330, maximum=total); bar.pack(pady=10)
lab = tk.Label(root, text="", font=("Segoe UI", 10), justify="left"); lab.pack()
t0 = time.time(); first = None; done_at = None

def tick():
    global first, done_at
    txt = log.read_text(errors="ignore") if log.exists() else ""
    m = re.findall(r"(\d+)/\d+ frames, ([\d.]+) min", txt)
    n, el = (int(m[-1][0]), float(m[-1][1])) if m else (0, 0.0)
    fin = "wrote" in txt
    if fin: n = total
    bar["value"] = n
    left = (total - n) * el / n if n and not fin else 0
    eta = (datetime.now() + timedelta(minutes=left)).strftime("%H:%M")
    lab.config(text=f"{n}/{total} frames  ({100*n/total:.0f}%)\nelapsed {el:.1f} min   left {left:.1f} min\n" + ("DONE" if fin else f"finishes about {eta}"))
    if fin:
        done_at = done_at or time.time()
        if time.time() - done_at > 20: root.destroy(); return
    root.after(2000, tick)
tick(); root.mainloop()
