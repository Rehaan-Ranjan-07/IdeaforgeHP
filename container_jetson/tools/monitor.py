#!/usr/bin/env python3
"""Live monitor for a `run serve` evaluation: accuracy and latency per altitude band, stage latency per pipeline.

    python3 monitor.py --meta pokaran_all_dstarts.csv --results ~/results_f2.txt --log ~/serve_f2.log
    python3 monitor.py ... --once        # print once and exit (for logs / checks)
    options: --every 2 (s)  --bands 100,250,500,750,1000,1500,2000

Inputs
  --meta     the metadata WITH ground truth (lat_gtruth / lon_gtruth, alt, cam_fx); never given to the pipeline.
  --results  stdout of `run serve` (RESULT,<file>,match,<lat>,<lon>,<conf> | RESULT,<file>,no_match,,,).
  --log      stderr of `run serve`: one line per frame from [low_alt] (pipeline_low.py) and [high_alt] (serve.py).

Score = the Drive's f2_combine.py: error / sigma, sigma = hypot(8, 3 max(alt, 100) / fx); +10 / +6 / +3 / 0 / -20 at 1 / 2 / 4 / 8 sigma;
no_match = 0. "accuracy" = score / (10 x frames done). Distances are flat-earth (fine for comparing runs). Standard library only.
"""
import argparse
import csv
import math
import os
import re
import shutil
import sys
import time

LOW_RE = re.compile(r"^\[low_alt\] (\S+): (?:match p=([\d.]+)|no_match \((.*?)\)) in ([\d.]+) s(?:  OVER BUDGET[^|]*)?(?: \| s: ([^|]*))?(?:\| e0 (\S+))?")
HIGH_RE = re.compile(r"^\[high_alt\] (\S+): (\w+)(?: ->| [\d.]+ [\d.]+ conf [\d.]+)?.*? \| ([\d.]+) s \(prep ([\d.]+) s, locate ([\d.]+) s")
HIGH_SPLIT_RE = re.compile(r"split s: (.*?)(?: \[|$)")


SIDE_BY_SIDE = True


def pct(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(v, w=6, d=1):
    return f"{'-':>{w}}" if v != v else f"{v:{w}.{d}f}"


def kv(text):
    """'a 1.2 b 3.4' -> {'a': 1.2, 'b': 3.4} (non-numeric / '-' values skipped)."""
    t = text.split()
    out = {}
    for i in range(0, len(t) - 1, 2):
        try:
            out[t[i]] = float(t[i + 1])
        except ValueError:
            pass
    return out


def read_mem(path, since=""):
    """Rows of the memory logger's CSV (memmap.sh), or [] when there is none. Columns: time, mem_total, mem_used, mem_avail, ..."""
    if not os.path.exists(path):
        return []
    rows = []
    try:
        for r in csv.DictReader(open(path, newline="", errors="replace")):
            if since and r.get("time", "") < since:                 # "YYYY-MM-DD_HH:MM:SS" sorts as text
                continue
            try:
                rows.append(dict(t=r["time"], used=float(r["mem_used"]), avail=float(r["mem_avail"]), total=float(r["mem_total"]),
                                 swap=float(r.get("swap_used") or 0), cmem=r.get("container_mem") or "", cname=r.get("container") or "",
                                 serve=float(r.get("serve_rss") or 0), bw=float(r.get("bworker_rss") or 0), gpu=r.get("gpu_util_pct") or ""))
            except (ValueError, KeyError, TypeError):
                continue
    except OSError:
        return []
    return rows


def spark(vals, width=60):
    bars = "▁▂▃▄▅▆▇█"
    vals = vals[-width:]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    return "".join(bars[int((v - lo) / (hi - lo) * 7)] if hi > lo else bars[0] for v in vals)


def mem_panel(rows, warn_mb=1500.0):
    if not rows:
        return []
    last = rows[-1]
    pk = max(rows, key=lambda r: r["used"])
    lo = min(rows, key=lambda r: r["avail"])
    try:
        age = time.time() - time.mktime(time.strptime(last["t"], "%Y-%m-%d_%H:%M:%S"))
    except ValueError:
        age = 0.0
    out = ["MEMORY  (%d samples, last %s%s)" % (len(rows), last["t"][11:], "  !! logger stopped?" if age > 20 else "")]
    gpu = ("  gpu %s%%" % last["gpu"]) if last["gpu"] != "" else ""
    out.append("  now   used %5.0f / %5.0f MB   avail %5.0f MB   swap %4.0f MB   container %s   serve %4.0f MB   B worker %4.0f MB%s"
               % (last["used"], last["total"], last["avail"], last["swap"], last["cmem"] or "-", last["serve"], last["bw"], gpu))
    out.append("  peak  used %5.0f MB at %s (serve %.0f, B worker %.0f)   lowest avail %5.0f MB at %s   serve peak %.0f   B worker peak %.0f"
               % (pk["used"], pk["t"][11:], pk["serve"], pk["bw"], lo["avail"], lo["t"][11:], max(r["serve"] for r in rows), max(r["bw"] for r in rows)))
    out.append("  used  " + spark([r["used"] for r in rows]) + "   (last 60 samples, %.0f-%.0f MB)" % (min(r["used"] for r in rows[-60:]), max(r["used"] for r in rows[-60:])))
    if last["avail"] < warn_mb:
        out.append("!! LOW MEMORY: %.0f MB available (OOM kills happened on this board with B resident)" % last["avail"])
    return out


def load_meta(path):
    rows = {}
    for r in csv.DictReader(open(path, newline="")):
        rows[r["filename"]] = dict(alt=float(r["alt"]), fx=float(r["cam_fx"]), lat=float(r["lat_gtruth"]), lon=float(r["lon_gtruth"]))
    return rows


def read_results(path):
    """One file or several (a run that was restarted on the remaining frames); a later file wins for a repeated frame."""
    if isinstance(path, (list, tuple)):
        out = {}
        for p_ in path:
            out.update(read_results(p_))
        return out
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        if not line.startswith("RESULT,"):
            continue
        p = line.rstrip("\n").split(",")
        if len(p) >= 3:
            out[p[1]] = (float(p[3]), float(p[4])) if p[2] == "match" and len(p) >= 5 and p[3] else None
    return out


def read_log(path):
    """{filename: dict(pipe, secs, stages{}, status)}; the last line for a file wins. `path` may be a list of logs (restarted run)."""
    if isinstance(path, (list, tuple)):
        out, flags = {}, {}
        for p_ in path:
            o, f_ = read_log(p_)
            out.update(o)
            flags = {k: flags.get(k, False) or f_.get(k, False) for k in set(flags) | set(f_)}
        return out, flags
    out = {}
    if not os.path.exists(path):
        return out, {}
    flags = dict(low_load_failed=False, high_load_failed=False)
    for line in open(path, errors="replace"):
        if "[low_alt] LOAD FAILED" in line:
            flags["low_load_failed"] = True
        if "[high_alt] LOAD FAILED" in line:
            flags["high_load_failed"] = True
        m = LOW_RE.match(line)
        if m:
            st = kv(m.group(5) or "")
            out[m.group(1)] = dict(pipe="low", secs=float(m.group(4)), stages=st, status="match" if m.group(2) else "no_match",
                                   reason=m.group(3) or "", prep=st.get("prep", float("nan")), e0=m.group(6) or "")
            continue
        m = HIGH_RE.match(line)
        if m:
            sp = HIGH_SPLIT_RE.search(line)
            st = kv(sp.group(1)) if sp else {}
            st["prep"], st["locate"] = float(m.group(4)), float(m.group(5))
            out[m.group(1)] = dict(pipe="high", secs=float(m.group(3)), stages=st, status="match" if m.group(2) == "ok" else "no_match",
                                   reason=m.group(2), prep=float(m.group(4)))
    return out, flags


def points(res, truth):
    sg = math.hypot(8.0, 3.0 * max(truth["alt"], 100.0) / truth["fx"])
    if res is None:
        return 0, float("nan"), sg
    la, lo = res
    d = math.hypot((la - truth["lat"]) * 111320.0, (lo - truth["lon"]) * 111320.0 * math.cos(math.radians(truth["lat"])))
    s = d / sg
    return (10 if s <= 1 else 6 if s <= 2 else 3 if s <= 4 else 0 if s <= 8 else -20), d, sg


def band_of(alt, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= alt < edges[i + 1]:
            return i
    return None


