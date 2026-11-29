"""Small always-on-top window showing the progress of a scripts/run_frame.py run, read from its log.

    pythonw tools/progress_window.py runs/rajasthan_182_this_folder/run.log

Shows: progress bar, frames done / total, answered / refused so far, elapsed time, average s/frame, last frame's time,
time left and the clock time it should finish; at the end the run's score line. Elapsed and the average count only frames done since the window opened (frames
resumed from an earlier run are excluded from the rate). Closes on its own 30 s after the run writes its results.
"""
from __future__ import annotations

import re
import sys
import time
import tkinter as tk
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import ttk

PROG = re.compile(r"^\s+(\d+)/(\d+) \S+ alt (\d+) m: (\S+).*, ([\d.]+) s$")


def fmt(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def main():
    log = Path(sys.argv[1])
    root = tk.Tk()
    root.title("Run progress")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    f = ttk.Frame(root, padding=14)
    f.grid()
    ttk.Label(f, text=log.parent.name, font=("Segoe UI", 11, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
    bar = ttk.Progressbar(f, length=380, maximum=100)
    bar.grid(row=1, column=0, columnspan=2, pady=(8, 8))
    names = ["Frames", "Answered / refused", "Elapsed", "Average", "Last frame", "Time left", "Finishes at"]
    vals = {}
    for i, n in enumerate(names):
        ttk.Label(f, text=n, font=("Segoe UI", 10)).grid(row=2 + i, column=0, sticky="w", padx=(0, 20))
        vals[n] = tk.StringVar(value="-")
        ttk.Label(f, textvariable=vals[n], font=("Segoe UI", 10, "bold")).grid(row=2 + i, column=1, sticky="e")
    status = tk.StringVar(value="waiting for the log...")
    ttk.Label(f, textvariable=status, foreground="#555", wraplength=380).grid(row=9, column=0, columnspan=2, sticky="w",
                                                                         pady=(8, 0))
    st = dict(first=None, t0=time.time(), done_at=None)

    def tick():
        try:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        rows = [m for m in (PROG.match(ln) for ln in lines) if m]
        if rows:
            n, tot = int(rows[-1].group(1)), int(rows[-1].group(2))
            if st["first"] is None:
                st["first"], st["t0"] = n, time.time()
            el = time.time() - st["t0"]
            new = n - st["first"]
            # average from the per-frame times in the log since the window opened (robust right after opening)
            recent = [float(m.group(5)) for m in rows if int(m.group(1)) > st["first"]] or [float(rows[-1].group(5))]
            avg = sum(recent) / len(recent)
            left = (tot - n) * avg
            bar["value"] = 100.0 * n / tot
            vals["Frames"].set(f"{n} / {tot}  ({100 * n / tot:.0f}%)")
            stats = [m.group(4).rstrip(",") for m in rows]
            vals["Answered / refused"].set(f"{stats.count('ok')} / {stats.count('refused')}"
                                           + (f"  (no match {stats.count('no_match')})" if "no_match" in stats else ""))
            vals["Elapsed"].set(fmt(el) + f"  ({new} frames)")
            vals["Average"].set(f"{avg:.1f} s / frame")
            vals["Last frame"].set(f"{rows[-1].group(5)} s  (alt {rows[-1].group(3)} m)")
            vals["Time left"].set(fmt(left))
            vals["Finishes at"].set((datetime.now() + timedelta(seconds=left)).strftime("%H:%M"))
            status.set(f"updated {datetime.now():%H:%M:%S}")
        if any(ln.startswith("wrote") for ln in lines):
            bar["value"] = 100
            vals["Time left"].set("0:00")
            sc = [ln for ln in lines if ln.startswith("score ")]
            status.set("DONE - " + (sc[-1] if sc else "results written"))
            if st["done_at"] is None:
                st["done_at"] = time.time()
            if time.time() - st["done_at"] > 30:
                root.destroy()
                return
        root.after(2000, tick)

    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
