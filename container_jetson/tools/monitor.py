#!/usr/bin/env python3
"""Live monitor for a `run serve` evaluation: accuracy and latency per altitude band, stage latency per pipeline.

    python3 monitor.py --meta pokaran_all_dstarts.csv --results ~/results_f2.txt --log ~/serve_f2.log
    python3 monitor.py ... --once        # print once and exit (for logs / checks)
    options: --every 2 (s)  --bands 100,250,500,750,1000,1500,2000

Inputs
  --meta     the metadata WITH ground truth (lat_gtruth / lon_gtruth, alt, cam_fx); never given to the pipeline.
  --results  stdout of `run serve` (RESULT,<file>,match,<lat>,<lon>,<conf> | RESULT,<file>,no_match,,,).
  --log      stderr of `run serve`: one line per frame from [low_alt] (pipeline_low.py) and [high_alt] (serve.py).

Score = the source's f2_combine.py: error / sigma, sigma = hypot(8, 3 max(alt, 100) / fx); +10 / +6 / +3 / 0 / -20 at 1 / 2 / 4 / 8 sigma;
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


def render(meta, results, log, flags, edges, t0, mem=None):
    done = [n for n in results if n in meta]
    lines = []
    el = time.time() - t0
    lat_all = [log[n]["secs"] for n in done if n in log]
    per = mean(lat_all)
    left = len(meta) - len(done)
    eta = left * per if per == per else float("nan")
    eta_s = "-" if eta != eta else "%.1f h" % (eta / 3600)
    lines.append(f"EVAL MONITOR  {time.strftime('%H:%M:%S')}   frames {len(done)}/{len(meta)}   mean {fmt(per)} s/frame   "
                 f"ETA {eta_s}   (monitor up {el / 60:.0f} min)")
    for k, msg in (("low_load_failed", "LOW-ALT LOAD FAILED: its frames all answer no_match (see serve log)"),
                   ("high_load_failed", "HIGH-ALT LOAD FAILED: its frames all answer no_match (see serve log)")):
        if flags.get(k):
            lines.append("!! " + msg)
    lines.extend([""] + mem_panel(mem) if mem else [])
    pts_all, wrong_all, ans_all = [], 0, 0
    nb = len(edges) - 1
    B = [dict(pts=[], err=[], err_sig=[], lat=[], ans=0, wrong=0, n=0, pipes=set(), over=0, e0={}) for _ in range(nb)]
    for n in done:
        b = band_of(meta[n]["alt"], edges)
        if b is None:
            continue
        p, d, sg = points(results[n], meta[n])
        x = B[b]
        x["n"] += 1
        x["pts"].append(p)
        if results[n] is not None:
            x["ans"] += 1
            x["err"].append(d)
            x["err_sig"].append(d / sg)
            if p == -20:
                x["wrong"] += 1
        if n in log:
            x["lat"].append(log[n]["secs"])
            x["pipes"].add(log[n]["pipe"])
            x["over"] += log[n]["secs"] > 30.0
            if log[n].get("e0"):
                x["e0"][log[n]["e0"]] = x["e0"].get(log[n]["e0"], 0) + 1
        pts_all.append(p)
        ans_all += results[n] is not None
        wrong_all += p == -20
    tot = {b: sum(1 for m in meta.values() if band_of(m["alt"], edges) == b) for b in range(nb)}
    lines.append("")
    lines.append("PER ALTITUDE BAND                       |  accuracy            |   error (m)       |   latency (s / frame)        ")
    lines.append(f"{'band (m)':<14}{'pipe':<6}{'done':>9}  |{'score':>7}{'answ%':>7}{'wrong':>6}  |{'p50':>7}{'p90':>8}{'e/sig':>6}  |{'mean':>6}{'p50':>7}{'p90':>7}{'max':>7}{'>30s':>5}")
    for i in range(nb):
        x = B[i]
        hi = "inf" if edges[i + 1] == math.inf else f"{edges[i + 1]:g}"
        name = f"{edges[i]:g}-{hi}"
        pipe = "+".join(sorted(x["pipes"])) or "-"
        sc = sum(x["pts"]) / (10 * x["n"]) if x["n"] else float("nan")
        done_s = "%d/%d" % (x["n"], tot[i])
        ansp = 100.0 * x["ans"] / x["n"] if x["n"] else float("nan")
        mx = max(x["lat"]) if x["lat"] else float("nan")
        lines.append(f"{name:<14}{pipe:<6}{done_s:>9}  |{fmt(sc, 7, 3)}{fmt(ansp, 7, 0)}{x['wrong']:>6}  |"
                     f"{fmt(pct(x['err'], .5), 7)}{fmt(pct(x['err'], .9), 8)}{fmt(pct(x['err_sig'], .5), 6, 2)}  |"
                     f"{fmt(mean(x['lat']))}{fmt(pct(x['lat'], .5), 7)}{fmt(pct(x['lat'], .9), 7)}{fmt(mx, 7)}{x['over']:>5}")
    n_all = len(pts_all)
    all_s = "%d/%d" % (n_all, len(meta))
    sc_all = sum(pts_all) / (10 * n_all) if n_all else float("nan")
    ans_p = 100.0 * ans_all / n_all if n_all else float("nan")
    lines.append(f"{'ALL':<14}{'':<6}{all_s:>9}  |{fmt(sc_all, 7, 3)}{fmt(ans_p, 7, 0)}{wrong_all:>6}")

    e0_all = {}
    for x in B:
        for k_, v_ in x["e0"].items():
            e0_all[k_] = e0_all.get(k_, 0) + v_
    if e0_all:
        lines.append("")
        lines.append("E0 (D + B) per band:   " + "   ".join("%s=%d" % kv_ for kv_ in sorted(e0_all.items())))
        lines.append("  agree: D and B within 2 sigma | D: D only | B, B+D: D had no fit | refuse: they disagree | none: neither")
        for i in range(nb):
            if B[i]["e0"]:
                hi = "inf" if edges[i + 1] == math.inf else "%g" % edges[i + 1]
                lines.append("  %-12s" % ("%g-%s" % (edges[i], hi)) + "  ".join("%s=%d" % kv_ for kv_ in sorted(B[i]["e0"].items())))
    tables = []
    for pipe, title, order in (("low", "LOW-ALT stages (s)", ["prep", "embed", "search", "vote", "cfog", "refine", "x3", "x4", "b_wait", "total"]),
                               ("high", "HIGH-ALT stages (s)", ["prep", "locate", "map", "feat", "coarse", "fine", "sweep", "tile"])):
        fr = [log[n] for n in done if n in log and log[n]["pipe"] == pipe]
        t = []
        n_m = sum(f["status"] == "match" for f in fr)
        t.append(f"{title}  frames {len(fr)}  match {n_m}  no_match {len(fr) - n_m}")
        t.append(f"{'stage':<9}{'n':>4}{'mean':>7}{'p50':>7}{'p90':>7}{'max':>7}{'share':>7}")
        wall = mean([f["secs"] for f in fr])
        rows = [("wall", [f["secs"] for f in fr])] + [(s_, [f["stages"][s_] for f in fr if s_ in f["stages"]]) for s_ in order]
        for s_, xs in rows:
            if not xs and s_ != "wall":
                continue
            share = "%5.0f%%" % (100 * mean(xs) / wall) if xs and wall == wall and wall > 0 and s_ not in ("wall", "total") else ""
            mxs = max(xs) if xs else float("nan")
            t.append(f"{s_:<9}{len(xs):>4}{fmt(mean(xs), 7, 2)}{fmt(pct(xs, .5), 7, 2)}{fmt(pct(xs, .9), 7, 2)}{fmt(mxs, 7, 2)}{share:>7}")
        reasons = {}
        for f in fr:
            if f["status"] != "match":
                reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1
        if reasons:
            top = sorted(reasons.items(), key=lambda it: -it[1])[:3]
            t.append("no_match: " + ", ".join("%s x%d" % it for it in top))
        tables.append(t)
    lines.append("")
    if SIDE_BY_SIDE:
        W = max(len(x) for t in tables for x in t) + 3
        for i in range(max(len(t) for t in tables)):
            lines.append("".join((t[i] if i < len(t) else "").ljust(W) for t in tables).rstrip())
    else:
        for t in tables:
            lines.extend(t + [""])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--results", required=True, nargs="+", help="one or more files (a restarted run: part 1 then part 2)")
    ap.add_argument("--log", required=True, nargs="+")
    ap.add_argument("--every", type=float, default=2.0)
    ap.add_argument("--bands", default="100,250,500,750,1000,1500,2000")
    ap.add_argument("--mem", default="~/mem_map.csv", help="memory logger CSV (memmap.sh); shown when the file exists")
    ap.add_argument("--mem-since", default="", help="only memory samples from this time on, e.g. 2026-12-06_00:09:30 (this run only)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--stack", action="store_true", help="stage tables one under the other (default: side by side when the terminal is wide enough)")
    a = ap.parse_args()
    global SIDE_BY_SIDE
    SIDE_BY_SIDE = not a.stack and shutil.get_terminal_size((120, 24)).columns >= 112
    edges = [float(x) for x in a.bands.split(",")] + [math.inf]
    meta = load_meta(os.path.expanduser(a.meta))
    t0 = time.time()
    try:
        while True:
            log, flags = read_log([os.path.expanduser(x) for x in a.log])
            txt = render(meta, read_results([os.path.expanduser(x) for x in a.results]), log, flags, edges, t0, read_mem(os.path.expanduser(a.mem), a.mem_since))
            if a.once:
                print(txt)
                return
            sys.stdout.write("\033[H\033[2J" + txt + "\n\n(Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(a.every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
