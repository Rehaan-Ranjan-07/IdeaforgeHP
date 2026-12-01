#!/usr/bin/env python3
"""Run a submission exactly as the evaluation does. Then validate and score the results.

    # a submission: the team folder that holds frozen/ (tools/freeze.py)
    python3 evaluate.py --submission team_42/ [--freeze-value VALUE] [--run-preprocess] \\
        --map map/ --dataset dataset/
    # With --run-preprocess, the frozen code/preprocess runs again into the run
    # folder, and serve uses that output, not the frozen preprocess/.

    # during development: your team image + your folders
    python3 evaluate.py --image myteam:dev --code myteam/code [--models myteam/models] \\
        [--preprocess myteam/preprocess] [--run-preprocess] --map map/ --dataset dataset/

dataset/ holds images/ and metadata.csv. The steps (interface/SPEC.md):
  1. Preprocess (only with --run-preprocess, and only if code/preprocess
     exists). The harness runs /data/code/preprocess with /data/preprocess
     writable.
  2. Serve. The harness runs /data/code/run serve. After READY, it shows each
     image alone in /data/dataset/images/. It sends the metadata row of the
     image (without the *_gtruth columns) on stdin. The answer is the RESULT
     line on stdout. An answer after --timeout (30 s) is no_match. With no
     answer by --hard-timeout (60 s), or a crash, the image is no_match and
     the harness restarts the container.
  3. The harness writes results.csv, validates it, and scores it if ground
     truth exists.
The output goes to runs/<timestamp>/ (or to --out). The script needs Python
3.8+ (standard library only) and the docker CLI. Run it on Linux or in WSL.
"""
import argparse
import csv
import glob
import io
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "interface"))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, HERE)
import freeze            # noqa: E402
import score             # noqa: E402
import validate_output   # noqa: E402

RESULT_HEADER = ["filename", "status", "lat", "lon", "confidence"]
# Same flags as the evaluation units: fresh container, offline, read-only root,
# scratch only in /tmp (executable, for compiled kernels and engines).
RUN_FLAGS = ["--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp:size=8g,exec",
             "-e", "HOME=/tmp", "--shm-size=2g"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def du(path):
    total = 0
    for dirpath, _, names in os.walk(path):
        for n in names:
            p = os.path.join(dirpath, n)
            if not os.path.islink(p):
                total += os.path.getsize(p)
    return total


def gpu_flags(args):
    if args.cpu:
        return []
    return ["--runtime", "nvidia"] if os.path.exists("/etc/nv_tegra_release") else ["--gpus", "all"]


def drop_page_cache():
    # The evaluation units drop the page cache before the timed run. On your
    # PC this needs root, so a failure is ignored.
    try:
        subprocess.run(["sync"], check=False)
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("3\n")
        return True
    except OSError:
        return False


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


EVAL_POWER_MODE = 2   # nvpmodel mode of the evaluation units: 15 W on Orin NX


def power_state():
    """The nvpmodel mode of a Jetson as {mode_id, mode_name, clocks_locked},
    or None on other machines. clocks_locked is True when the GPU minimum
    clock equals its maximum (jetson_clocks). jetson_clocks stays inside the
    caps of the mode, but it changes latency and power, so it is recorded."""
    if not os.path.exists("/etc/nv_tegra_release"):
        return None
    mode_id = mode_name = None
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10).stdout
        for ln in out.splitlines():
            ln = ln.strip()
            if ln.startswith("NV Power Mode:"):
                mode_name = ln.split(":", 1)[1].strip()
            elif ln.isdigit():
                mode_id = int(ln)
    except (OSError, subprocess.SubprocessError):
        pass
    if mode_id is None:   # nvpmodel missing or not readable: its status file
        try:
            with open("/var/lib/nvpmodel/status") as f:
                for tok in f.read().split():
                    if tok.startswith("pmode:"):
                        mode_id = int(tok[len("pmode:"):])
        except (OSError, ValueError):
            pass
    locked = None
    for dev in glob.glob("/sys/class/devfreq/*gpu*"):
        lo, hi = read_int(os.path.join(dev, "min_freq")), read_int(os.path.join(dev, "max_freq"))
        if lo is not None and hi is not None:
            locked = lo == hi
            break
    return {"mode_id": mode_id, "mode_name": mode_name, "clocks_locked": locked}


def mem_used_mib():
    """Used memory of the whole machine (MemTotal - MemAvailable). On a Jetson,
    the GPU uses the same memory, so this value includes GPU allocations."""
    try:
        with open("/proc/meminfo") as f:
            kb = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in f)}
        return (kb["MemTotal"] - kb["MemAvailable"]) / 1024
    except (OSError, KeyError, ValueError):
        return None


def find_input_rail():
    """The INA3221 rail VDD_IN (power into the module) of a Jetson, as
    (millivolt file, milliampere file). None on other machines."""
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(hw, "name")) as f:
                if f.read().strip() != "ina3221":
                    continue
        except OSError:
            continue
        for label in glob.glob(os.path.join(hw, "in*_label")):
            try:
                with open(label) as f:
                    if f.read().strip() != "VDD_IN":
                        continue
            except OSError:
                continue
            n = os.path.basename(label)[2:-len("_label")]
            volt, curr = os.path.join(hw, f"in{n}_input"), os.path.join(hw, f"curr{n}_input")
            if os.path.exists(volt) and os.path.exists(curr):
                return volt, curr
    return None


class Monitor:
    """Samples used memory and VDD_IN power in a thread. begin() and end()
    put a window around one image (or one start-up) and give its statistics."""

    def __init__(self, period=0.05):
        self.rail = find_input_rail()
        self.period = period
        self.lock = threading.Lock()
        self.window = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _sample(self):
        power = None
        if self.rail:
            mv, ma = read_int(self.rail[0]), read_int(self.rail[1])
            if mv is not None and ma is not None:
                power = mv * ma / 1e6
        return time.monotonic(), mem_used_mib(), power

    def _add(self, s):
        with self.lock:
            if self.window is not None:
                self.window.append(s)

    def _loop(self):
        while True:
            self._add(self._sample())
            time.sleep(self.period)

    def begin(self):
        with self.lock:
            self.window = []
        self._add(self._sample())

    def end(self):
        """{mem_peak_mib, power_mean_w, power_peak_w, energy_j}. The power
        values are None if the machine has no VDD_IN sensor."""
        self._add(self._sample())
        with self.lock:
            w, self.window = self.window or [], None
        mems = [m for _, m, _ in w if m is not None]
        pw = [(t, p) for t, _, p in w if p is not None]
        energy = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(pw, pw[1:]))
        span = pw[-1][0] - pw[0][0] if pw else 0
        return {
            "mem_peak_mib": round(max(mems)) if mems else None,
            "power_mean_w": round(energy / span if span > 0 else pw[0][1], 2) if pw else None,
            "power_peak_w": round(max(p for _, p in pw), 2) if pw else None,
            "energy_j": round(energy, 2) if pw else None,
        }


class Serve:
    """One `serve` container and its line protocol."""

    def __init__(self, cmd, name, stderr_log, stdout_log):
        self.name = name
        self.stdout_log = stdout_log
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=stderr_log, bufsize=0)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for raw in iter(self.proc.stdout.readline, b""):
            self.lines.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
        self.lines.put(None)   # EOF: the program exited

    def wait_for(self, accept, timeout):
        """Next stdout line that accept() takes, within timeout. Returns
        (line, None) or (None, "timeout" | "exited"). Other lines go to the log."""
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None, "timeout"
            try:
                line = self.lines.get(timeout=left)
            except queue.Empty:
                return None, "timeout"
            if line is None:
                return None, "exited"
            if accept(line):
                return line, None
            self.stdout_log.write(line + "\n")

    def send(self, line):
        try:
            self.proc.stdin.write((line + "\n").encode("utf-8"))
            self.proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def stop(self):
        subprocess.run(["docker", "kill", self.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def csv_line(values):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(values)
    return buf.getvalue()


def is_result_for(line, name):
    """A RESULT line for this image. RESULT lines for other images are ignored."""
    if not line.startswith("RESULT,"):
        return False
    try:
        fields = next(csv.reader([line]))
    except (csv.Error, StopIteration):
        return False
    return len(fields) > 1 and fields[1].strip() == name


def parse_result(line, expected):
    """RESULT,<filename>,<match|no_match>,<lat>,<lon>,<confidence> -> the answer
    as sent ([name, status, lat, lon, confidence]), or None. A no_match answer
    may carry lat/lon (bookkeeping only); bad values there are left empty."""
    try:
        fields = next(csv.reader([line]))
    except (csv.Error, StopIteration):
        return None
    if len(fields) < 4 or fields[0] != "RESULT" or fields[1] != expected:
        return None
    fields = (fields + ["", "", "", ""])[:6]
    _, name, status, lat, lon, conf = (f.strip() for f in fields)
    if status not in ("match", "no_match"):
        return None
    try:
        la, lo = float(lat), float(lon)
        ok = -90 <= la <= 90 and -180 <= lo <= 180
    except ValueError:
        ok = False
    if not ok and status == "match":
        return None
    try:
        c = float(conf) if conf else None
    except ValueError:
        c = None
    c = c if c is not None and 0 <= c <= 1 else None
    return [name, status, f"{la:.8f}" if ok else "", f"{lo:.8f}" if ok else "",
            "" if c is None else f"{c:.4f}"]


def scored(answer):
    """The results.csv row of an answer: a no_match row has no lat/lon/confidence."""
    return answer if answer[1] == "match" else [answer[0], "no_match", "", "", ""]


NO_ANSWER = ["", "", "", ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", help="team folder that holds frozen/ (or the frozen/ folder itself)")
    ap.add_argument("--freeze-value", help="the freeze value submitted at the freeze deadline")
    ap.add_argument("--image", help="team image (tag or ID), if you do not use --submission")
    ap.add_argument("--preprocess-image", help="image for code/preprocess (default: --image)")
    ap.add_argument("--code")
    ap.add_argument("--models")
    ap.add_argument("--preprocess", help="preprocess/ folder (read-only in serve, written by --run-preprocess)")
    ap.add_argument("--run-preprocess", action="store_true", help="run code/preprocess first")
    ap.add_argument("--map", required=True)
    ap.add_argument("--dataset", required=True, help="folder with images/ and metadata.csv")
    ap.add_argument("--ground-truth", help="CSV filename,lat_gtruth,lon_gtruth (if not in metadata.csv)")
    ap.add_argument("--out", help="run folder (default runs/<timestamp>)")
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="seconds per image; a later answer is no_match (default 30)")
    ap.add_argument("--hard-timeout", type=float, default=60.0,
                    help="seconds per image before the container restarts (default 60)")
    ap.add_argument("--startup-timeout", type=float, default=600.0, help="seconds to READY (default 600)")
    ap.add_argument("--max-failures", type=int, default=3,
                    help="timeouts, crashes or failed start-ups in sequence, after which "
                         "all remaining images are no_match")
    ap.add_argument("--shuffle", type=int, metavar="SEED", help="answer the images in a random order")
    ap.add_argument("--limit", type=int, help="only the first N images (after the shuffle)")
    ap.add_argument("--cpu", action="store_true", help="no GPU (QEMU smoke test, PC without NVIDIA)")
    ap.add_argument("--platform", help="for example linux/arm64, to run the Jetson image under emulation")
    ap.add_argument("--any-power-mode", action="store_true",
                    help=f"on a Jetson, run even if the nvpmodel mode is not {EVAL_POWER_MODE} (15 W); "
                         "the latency is then not comparable with the evaluation")
    args = ap.parse_args()
    if args.hard_timeout < args.timeout:
        ap.error("--hard-timeout must be at least --timeout")

    # The evaluation units run at 15 W (nvpmodel mode 2). The mode is set on
    # the host. A container without --privileged cannot change it (/sys is
    # read-only in the container), so a check before and after the run is
    # enough.
    power = power_state()
    if power is not None:
        desc = f"nvpmodel mode {power['mode_id']} ({power['mode_name'] or 'name unknown'})"
        if power["mode_id"] != EVAL_POWER_MODE:
            msg = (f"{desc}, but the evaluation runs at mode {EVAL_POWER_MODE} (15 W). "
                   f"Set it with: sudo nvpmodel -m {EVAL_POWER_MODE}")
            if not args.any_power_mode:
                sys.exit(f"POWER MODE CHECK FAILED: {msg} (or give --any-power-mode)")
            log(f"WARNING: {msg}. The latency is not comparable with the evaluation.")
        else:
            log(f"power: {desc}")
        if power["clocks_locked"]:
            log("WARNING: the GPU clock is locked at its maximum (jetson_clocks). "
                "The evaluation units do not run jetson_clocks.")

    out = os.path.abspath(args.out or os.path.join("runs", time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(out, exist_ok=True)

    # ---- resolve the submission
    sub, unpacked = {}, None
    if args.submission:
        root = os.path.abspath(args.submission)
        frozen = root if os.path.isfile(os.path.join(root, "freeze.json")) else os.path.join(root, freeze.FROZEN)
        meta, value, errors = freeze.verify(frozen, args.freeze_value)
        if errors:
            sys.exit("FREEZE CHECK FAILED:\n  " + "\n  ".join(errors))
        log(f"frozen/ OK, freeze value {value}" +
            ("" if args.freeze_value else " (no freeze value given, so no comparison)"))
        sub = dict(meta, freeze_value=value)
        # Run exactly the frozen code, models and preprocess/, and the image
        # that `docker load` reports from the frozen tar, so nothing outside
        # frozen/ (working folders, a local image with the same tag) can
        # stand in for them.
        unpacked = os.path.join(out, "frozen_solution")
        freeze.extract(os.path.join(frozen, freeze.SOLUTION), unpacked)
        code, models = os.path.join(unpacked, "code"), os.path.join(unpacked, "models")
        # With --run-preprocess, the frozen code/preprocess runs again into
        # the run folder (below), as the organizers' second run does.
        pre_dir = None if args.run_preprocess else os.path.join(unpacked, "preprocess")
        loaded = {}
        for key, name in freeze.IMAGE_TARS:
            if not meta.get(key):
                continue
            tar = os.path.join(frozen, name)
            log(f"docker load {tar} ({meta[key]})")
            res = subprocess.run(["docker", "load", "-i", tar], capture_output=True, text=True, check=True).stdout
            refs = [ln.split(": ", 1)[1].strip() for ln in res.splitlines() if ln.startswith("Loaded image")]
            if not refs:
                sys.exit(f"docker load {tar} reported no image: {res.strip()}")
            loaded[key] = refs[0]
        if "image_digest" not in loaded:
            sys.exit("frozen/freeze.json has no image_digest")
        image = loaded["image_digest"]
        pre_image = loaded.get("preprocess_image_digest", image)
    else:
        if not (args.image and args.code):
            ap.error("give --submission, or --image and --code")
        image, pre_image = args.image, args.preprocess_image or args.image
        code = os.path.abspath(args.code)
        models = os.path.abspath(args.models) if args.models else None
        pre_dir = os.path.abspath(args.preprocess) if args.preprocess else None
    for img in {image, pre_image}:
        if subprocess.run(["docker", "image", "inspect", img], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode:
            sys.exit(f"image {img} is not on this machine: load it with docker load, or pull it with docker pull")
    # The serve image must be built FROM the published base (base/published.json).
    # tools/freeze.py refuses it otherwise. Warn now, during development.
    layers = subprocess.run(["docker", "image", "inspect", "--format", "{{json .RootFS.Layers}}", image],
                            capture_output=True, text=True).stdout.strip()
    pub = freeze.load_published()
    if layers and not freeze.on_published_base(json.loads(layers), pub)[0]:
        log("WARNING: " + freeze.not_on_base_msg(f"image {image}", pub) + " tools/freeze.py will refuse it.")
    if not os.path.isfile(os.path.join(code, "run")):
        sys.exit(f"{code}/run not found: code/ must contain the entry point `run`")
    # On an Orin, warn if PyTorch in the image cannot see the GPU. A pip install
    # that replaced the Jetson wheel, or a Python other than 3.10, gives a
    # CPU-only torch. That torch still "works", but many times slower. The
    # probe ignores images without PyTorch.
    if os.path.exists("/etc/nv_tegra_release") and not args.cpu:
        probe = subprocess.run(["docker", "run", "--rm", "--network", "none", "--runtime", "nvidia",
                                "--entrypoint", "python3", image, "-c",
                                "import torch; print(torch.cuda.is_available())"],
                               capture_output=True, text=True)
        if probe.stdout.strip() == "False":
            log(f"WARNING: torch.cuda.is_available() is False in {image}: PyTorch runs only on the CPU. "
                "Install the Jetson GPU wheels (see starter/Dockerfile).")

    empty = os.path.join(out, "empty")
    os.makedirs(empty, exist_ok=True)
    models = models if models and os.path.isdir(models) else empty
    if pre_dir is None:
        pre_dir = os.path.join(out, "preprocess") if args.run_preprocess else empty
    os.makedirs(pre_dir, exist_ok=True)
    map_dir, data_dir = os.path.abspath(args.map), os.path.abspath(args.dataset)
    common = RUN_FLAGS + (["--platform", args.platform] if args.platform else []) + gpu_flags(args)
    base_mounts = ["-v", f"{map_dir}:/data/map:ro", "-v", f"{code}:/data/code:ro", "-v", f"{models}:/data/models:ro"]
    summary = {"image": image, "submission": sub or None, "timeout_s": args.timeout,
               "hard_timeout_s": args.hard_timeout, "power": power}

    # ---- 1. preprocess
    if args.run_preprocess:
        if os.path.isfile(os.path.join(code, "preprocess")):
            log("preprocess")
            t0 = time.monotonic()
            with open(os.path.join(out, "preprocess.log"), "wb") as plog:
                rc = subprocess.run(["docker", "run"] + common + base_mounts +
                                    ["-v", f"{pre_dir}:/data/preprocess", "--entrypoint", "/data/code/preprocess",
                                     pre_image], stdout=plog, stderr=subprocess.STDOUT).returncode
            summary["preprocess_s"] = round(time.monotonic() - t0, 1)
            log(f"preprocess exit {rc} in {summary['preprocess_s']} s (log: preprocess.log)")
            if rc:
                sys.exit("preprocess failed")
        else:
            log("no code/preprocess: preprocess step skipped")

    # ---- 2. serve
    meta_path = os.path.join(data_dir, "metadata.csv")
    if not os.path.isfile(meta_path):   # the development set ships it inside images/
        meta_path = os.path.join(data_dir, "images", "metadata.csv")
    with open(meta_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        all_cols = reader.fieldnames
        rows = list(reader)
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    used_meta = os.path.join(out, "metadata_used.csv")
    with open(used_meta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, all_cols)
        w.writeheader()
        w.writerows(rows)
    send_cols = [c for c in all_cols if not c.endswith("_gtruth")]

    # The container sees only this folder. It holds only the current image.
    stage = os.path.join(out, "stage")
    stage_images = os.path.join(stage, "images")
    os.makedirs(stage_images, exist_ok=True)
    mounts = base_mounts + ["-v", f"{pre_dir}:/data/preprocess:ro", "-v", f"{stage}:/data/dataset:ro"]

    stderr_log = open(os.path.join(out, "serve.stderr.log"), "ab")
    stdout_log = open(os.path.join(out, "serve.stdout.log"), "a", encoding="utf-8")
    counter = [0]

    # The idle values of the machine, before any container starts. The memory
    # values below include them.
    monitor = Monitor()
    monitor.begin()
    time.sleep(2)
    idle = monitor.end()
    startup_profiles = []

    def start():
        counter[0] += 1
        name = f"eval_{os.getpid()}_{counter[0]}"
        stdout_log.write(f"--- start {counter[0]} ---\n")
        drop_page_cache()
        monitor.begin()
        t0 = time.monotonic()
        s = Serve(["docker", "run", "-i", "--name", name] + common + mounts +
                  ["--entrypoint", "/data/code/run", image, "serve"], name, stderr_log, stdout_log)
        _, err = s.wait_for(lambda l: l.strip() == "READY", args.startup_timeout)
        dt = round(time.monotonic() - t0, 1)
        startup_profiles.append(monitor.end())
        if err:
            log(f"start-up {counter[0]} failed: {'no READY within %.0f s' % args.startup_timeout if err == 'timeout' else 'exited before READY'} (see serve.stderr.log)")
            s.stop()
            return None, dt
        if not s.send(csv_line(send_cols)):
            s.stop()
            return None, dt
        log(f"READY after {dt} s")
        return s, dt

    results, timing, startups, profile = [], [], [], {}
    failures = 0
    serve = None
    for i, row in enumerate(rows):
        name = row["filename"]
        if failures >= args.max_failures:
            results.append([name, "no_match", "", "", ""])
            timing.append([name, "no_match", "", "skipped: too many consecutive failures"] + NO_ANSWER)
            continue
        if serve is None:
            serve, dt = start()
            startups.append(dt)
            if serve is None:
                failures += 1
                results.append([name, "no_match", "", "", ""])
                timing.append([name, "no_match", "", "start-up failed"] + NO_ANSWER)
                continue
        for old in os.listdir(stage_images):
            os.remove(os.path.join(stage_images, old))
        # Copy outside images/, then rename: the image appears complete or not at all.
        tmp = os.path.join(stage, ".incoming")
        shutil.copyfile(os.path.join(data_dir, "images", name), tmp)
        os.replace(tmp, os.path.join(stage_images, name))

        monitor.begin()
        t0 = time.monotonic()
        sent = serve.send(csv_line([row[c] for c in send_cols]))
        line, err = serve.wait_for(lambda l: is_result_for(l, name), args.hard_timeout) if sent else (None, "exited")
        dt = time.monotonic() - t0
        profile[name] = monitor.end()
        parsed = parse_result(line, name) if line else None   # the answer as sent
        if line and parsed is None:
            err = "malformed RESULT line"
            stdout_log.write(line + "\n")
        if parsed and dt > args.timeout:
            # Late: no_match, but not a failure, so no restart.
            failures = 0
            results.append([name, "no_match", "", "", ""])
            timing.append([name, "no_match", f"{dt:.3f}", "late"] + parsed[1:])
            log(f"{name}: late answer after {dt:.1f} s, counts as no_match")
        elif parsed:
            failures = 0
            results.append(scored(parsed))
            timing.append([name, parsed[1], f"{dt:.3f}", ""] + parsed[1:])
        else:
            results.append([name, "no_match", "", "", ""])
            timing.append([name, "no_match", f"{dt:.3f}", err] + NO_ANSWER)
            if err in ("timeout", "exited"):
                failures += 1
                log(f"{name}: {err} after {dt:.1f} s, the container restarts")
                serve.stop()
                serve = None
        if (i + 1) % 50 == 0:
            log(f"{i + 1}/{len(rows)} images")
    if serve:
        serve.stop()
    stderr_log.close()
    stdout_log.close()
    shutil.rmtree(stage, ignore_errors=True)

    # The mode must not change during the run.
    if power is not None:
        after = power_state()
        summary["power_after"] = after
        summary["power_mode_ok"] = (power["mode_id"] == after["mode_id"] == EVAL_POWER_MODE
                                    and not after["clocks_locked"])
        if after["mode_id"] != power["mode_id"]:
            log(f"WARNING: the nvpmodel mode changed during the run: {power['mode_id']} -> {after['mode_id']}")

    results_path = os.path.join(out, "results.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(RESULT_HEADER)
        w.writerows(results)
    with open(os.path.join(out, "timing.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # status is what counts; answer_* is what the solution sent (bookkeeping).
        w.writerow(["filename", "status", "seconds", "note",
                    "answer_status", "answer_lat", "answer_lon", "answer_confidence"])
        w.writerows(timing)
    prof_cols = ["mem_peak_mib", "power_mean_w", "power_peak_w", "energy_j"]
    with open(os.path.join(out, "runtime_profile.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "seconds"] + prof_cols)
        for t in timing:
            p = profile.get(t[0], {})
            w.writerow(t[:3] + ["" if p.get(c) is None else p[c] for c in prof_cols])

    # Latency: real time for an answer in time, else --timeout.
    in_time = [t for t in timing if t[2] and t[3] in ("", "malformed RESULT line")]
    secs = [min(float(t[2]), args.timeout) for t in in_time] + [args.timeout] * (len(timing) - len(in_time))
    peaks = [p["mem_peak_mib"] for p in list(profile.values()) + startup_profiles if p["mem_peak_mib"] is not None]
    energies = [profile[t[0]]["energy_j"] for t in in_time
                if t[0] in profile and profile[t[0]]["energy_j"] is not None]
    summary.update({
        "images": len(rows),
        "answered_match": sum(r[1] == "match" for r in results),
        "latency_total_s": round(sum(secs), 3),
        "latency_max_s": round(max(secs), 3) if secs else None,
        "startups_s": startups,
        "restarts": max(0, len(startups) - 1),
        "late": sum(t[3] == "late" for t in timing),
        "timeouts": sum(t[3] == "timeout" for t in timing),
        "crashes": sum(t[3] == "exited" for t in timing),
        "malformed": sum(t[3] == "malformed RESULT line" for t in timing),
        "storage_bytes": {"code": du(code), "models": du(models), "preprocess": du(pre_dir)},
        "profile": {
            "power_sensor": "VDD_IN" if monitor.rail else None,
            "idle_mem_mib": idle["mem_peak_mib"],
            "idle_power_w": idle["power_mean_w"],
            "startups": startup_profiles,
            "mem_peak_mib": max(peaks) if peaks else None,
            "energy_total_j": round(sum(energies), 1) if energies else None,
        },
    })
    log(f"{summary['answered_match']}/{len(rows)} match | latency {summary['latency_total_s']} s "
        f"(max {summary['latency_max_s']} s/image) | restarts {summary['restarts']}")
    prof = summary["profile"]
    log(f"memory peak {prof['mem_peak_mib']} MiB (idle {prof['idle_mem_mib']} MiB)"
        + (f" | energy {prof['energy_total_j']} J (idle {prof['idle_power_w']} W)" if monitor.rail
           else " | no power sensor (VDD_IN) on this machine"))

    # ---- 3. validate and score
    errors = validate_output.validate(results_path, used_meta)
    summary["valid"] = not errors
    print("VALID" if not errors else "INVALID:\n  " + "\n  ".join(errors))
    if args.ground_truth or "lat_gtruth" in all_cols:
        s = score.score(results_path, used_meta, args.ground_truth)
        score.print_report(s)
        summary["score"] = {k: v for k, v in s.items() if k != "per_image"}
        with open(os.path.join(out, "score.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    if unpacked:
        shutil.rmtree(unpacked, ignore_errors=True)
    log(f"run folder: {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
