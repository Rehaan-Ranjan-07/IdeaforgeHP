"""vast.ai runner: both pipelines (tile, relgap) on every dataset, with full observability.

    cd /workspace/ideaforge_vastai/code
    python vastai/run_all.py                                  # everything, in ORDER, resumable
    python vastai/run_all.py --only rajasthan_290:tile --n 5  # one run, first 5 frames (smoke)
    python vastai/run_all.py --report-only                    # rebuild REPORT.md + the results archive

Pipelines (fine stage of design_decisions/fine_stage_settings.md, sobel3, top 4 coarse peaks logged, 5 km search,
hashed map cache --map-cache: every map and copy is SHA-256 checked at the start of each run):
  tile   : coarse rank 1 -> precise check (+-60 m, 11 turns) -> +-250 m guarded re-check -> tilt + position refinement
           -> height sweep 10..50 C on that winner -> tile consensus refusal (answer iff >= 4/9 votes within 2 sigma)
  relgap : same winner / re-check / refinement, no height sweep; refused iff (s1 - s2) / s1 <= 0.227 (coarse scores)

Per run (<results>/<dataset>/<pipeline>/): pred.csv (one row per frame, ~70 columns), trace.jsonl (every stage of every
frame), run.log (console), run_info.json (command, settings, start / end, exit code, frame counts), evaluation/
(evaluate.py), then sigma / 2 x 2 tables (compare_runs.py).
Whole run: manifest.json (code hashes, library / CUDA / GPU / driver versions, data checks), pip_freeze.txt,
system/gpu.csv + system/host.csv (sampled every 10 s), runner.log, REPORT.md, report_summary.csv, and
/workspace/ideaforge_results.tar.gz (refreshed after every run, so it can be downloaded at any time).
A run that fails stops the runner (non-zero exit): the logs of that run are archived first, nothing is skipped silently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
TEST_SETS = ROOT / "data" / "test_sets"

RAJ_MAPS = ["rajasthan_map/tile_2684532111/BAND.base.tif", "rajasthan_map/tile_2684532121/BAND.base.relief.tif"]
DATASETS = {   # name: metadata csv, frames folder, map file(s), DEM folder (None = no DEM, metadata altitude)
    "rajasthan_290": dict(meta="rajasthan_290_frames_500_2000m.csv", images="rajasthan_290_frames", maps=RAJ_MAPS,
                          dem="rajasthan_dem"),
    "changsha_360": dict(meta="changsha_360_disc5km.csv", images="changsha_360_frames",
                         maps=["changsha_map/ref-007_0p6m.tif"], dem=None),
    "rajasthan_178": dict(meta="rajasthan_178_frames_100_500m.csv", images="rajasthan_210_frames", maps=RAJ_MAPS,
                          dem="rajasthan_dem"),
    "rajasthan_32": dict(meta="rajasthan_32_frames_2000plus.csv", images="rajasthan_210_frames", maps=RAJ_MAPS,
                         dem="rajasthan_dem"),
}
# --map-cache: windows read from the hashed pre-shrunk map copies (ppt.maps.cache), SHA-256 checked at the start of every run
COMMON = ["--area-radius", "5000", "--edge-ksize", "3", "--topk", "4", "--fine-stage", "rank1", "--map-cache", "--resume"]
PIPELINES = {"tile": ["--reject", "tile", "--height-temps", "10,20,30,40,50"],
             "relgap": ["--reject", "relgap", "--reject-thr", "0.227", "--height-temps", "none"]}
ORDER = [("rajasthan_290", "tile"), ("rajasthan_290", "relgap"), ("changsha_360", "tile"), ("changsha_360", "relgap"),
         ("rajasthan_178", "tile"), ("rajasthan_178", "relgap"), ("rajasthan_32", "tile"), ("rajasthan_32", "relgap")]
RULE = {"tile": "tile", "relgap": "relgap"}


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def sh(cmd):
    """Output of a shell command for the manifest ('' when the tool is missing)."""
    if shutil.which(cmd[0]) is None:
        return ""
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def sha256(path: Path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _cache_manifest(map_path: Path):
    sys.path.insert(0, str(CODE))
    from ppt.maps import cache
    return cache.manifest(map_path)


def check_inputs(inputs: Path, names):
    """Every frame of every selected dataset, its map(s) and DEM must exist. Returns the data part of the manifest."""
    import pandas as pd
    out, missing = {}, []
    for ds in names:
        d = DATASETS[ds]
        meta = pd.read_csv(TEST_SETS / d["meta"])
        img = inputs / d["images"]
        miss = [f for f in meta.filename if not (img / f).is_file()]
        maps = [inputs / m for m in d["maps"]]
        missing += [f"{ds}: {len(miss)} of {len(meta)} frames missing in {img} (e.g. {miss[:2]})"] if miss else []
        missing += [f"{ds}: map {m} missing" for m in maps if not m.is_file()]
        for mp in maps:
            if not (mp.parent / "map_cache" / f"{mp.stem}.cache.json").is_file():
                missing.append(f"{ds}: no map cache for {mp} (DATA_*_map_cache_x2x4x8.zip not unpacked?)")
        dem = inputs / d["dem"] if d["dem"] else None
        if dem is not None and not any(dem.glob("*.tif")):
            missing.append(f"{ds}: no DEM tiles in {dem}")
        out[ds] = dict(meta=d["meta"], meta_sha256=sha256(TEST_SETS / d["meta"]), frames=len(meta),
                       alt_m=[float(meta.alt.min()), float(meta.alt.max())], images=str(img),
                       maps={str(m): m.stat().st_size for m in maps if m.is_file()},
                       map_cache={str(mp): _cache_manifest(mp) for mp in maps if mp.is_file()},
                       dem=str(dem) if dem else None, dem_tiles=sorted(p.name for p in dem.glob("*.tif")) if dem else [])
    if missing:
        sys.exit("INPUT CHECK FAILED:\n  " + "\n  ".join(missing) + "\n(run vastai/setup.sh, which unpacks the DATA_*.zip)")
    return out


ENV_PROBE = r"""
import json, torch, numpy, cv2, rasterio, pyproj, scipy, pandas
cuda = torch.cuda.is_available()
print(json.dumps(dict(torch=torch.__version__, torch_cuda=torch.version.cuda, cuda_available=cuda,
                      gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else [],
                      numpy=numpy.__version__, cv2=cv2.__version__, rasterio=rasterio.__version__,
                      pyproj=pyproj.__version__, scipy=scipy.__version__, pandas=pandas.__version__)))
"""


def env_probe():
    """Library / CUDA versions, read in a short child process: the long-lived runner itself never loads torch,
    rasterio or cv2 (it only starts the runs, so a native-library problem cannot take the runner down)."""
    r = subprocess.run([sys.executable, "-c", ENV_PROBE], capture_output=True, text=True,
                       env=dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE"))
    if r.returncode != 0:
        sys.exit(f"environment check failed (exit {r.returncode}):\n{r.stderr}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def manifest(results: Path, inputs: Path, names, log):
    files = sorted(p for p in CODE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    code = {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
    env = env_probe()
    m = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), host=platform.node(), platform=platform.platform(),
             python=sys.version, cpu_count=os.cpu_count(), **env,
             nvidia_smi=sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.current",
                            "--format=csv"]) if env["cuda_available"] else "",
             mem=sh(["free", "-m"]), disk=sh(["df", "-h", str(results)]),
             code_sha256_all=hashlib.sha256("".join(code.values()).encode()).hexdigest(), code_files=code,
             datasets=check_inputs(inputs, names), common_flags=COMMON, pipelines=PIPELINES, order=ORDER,
             env={k: os.environ.get(k) for k in ("KMP_DUPLICATE_LIB_OK", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")})
    (results / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (results / "pip_freeze.txt").write_text(sh([sys.executable, "-m", "pip", "freeze"]), encoding="utf-8")
    log(f"manifest: torch {m['torch']} CUDA {m['torch_cuda']} available={m['cuda_available']} GPU {m['gpu']} | "
        f"code sha256 {m['code_sha256_all'][:12]}")
    if not m["cuda_available"]:
        log("NOTE: no CUDA device visible - the runs work on CPU but are several times slower")
    return m


GPU_QUERY = ("timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,"
             "power.draw,clocks.sm,clocks_throttle_reasons.active,pstate")


class Monitor:
    """GPU (nvidia-smi, only when the runs use CUDA) and host (load, memory, disk) samples every `every` s into
    <results>/system/. One short nvidia-smi call per sample from this thread: nothing is left running if the runner stops."""

    def __init__(self, results: Path, gpu: bool, every=10):
        self.dir = results / "system"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every, self.stop = every, threading.Event()
        self.gpu = bool(gpu) and shutil.which("nvidia-smi") is not None
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        host, gpu = self.dir / "host.csv", self.dir / "gpu.csv"
        if not host.is_file():
            host.write_text("time,load1,load5,mem_total_mb,mem_avail_mb,disk_free_gb,proc_rss_mb_children\n")
        if self.gpu and not gpu.is_file():
            gpu.write_text(GPU_QUERY + "\n")
        while not self.stop.is_set():
            load = os.getloadavg() if hasattr(os, "getloadavg") else (float("nan"),) * 3
            mt = ma = float("nan")
            if Path("/proc/meminfo").is_file():
                kv = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
                mt, ma = int(kv["MemTotal"].split()[0]) / 1024, int(kv["MemAvailable"].split()[0]) / 1024
            free = shutil.disk_usage(self.dir).free / 2**30
            rss = float("nan")
            if sys.platform != "win32":   # the resource module exists on Linux / macOS only
                import resource
                rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
            with open(host, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{load[0]:.2f},{load[1]:.2f},{mt:.0f},{ma:.0f},{free:.1f},{rss:.0f}\n")
            if self.gpu:
                r = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=30)
                with open(gpu, "a") as f:
                    f.write((r.stdout if r.returncode == 0 else f"nvidia-smi exit {r.returncode}: {r.stderr.strip()}").rstrip() + "\n")
            self.stop.wait(self.every)

    def close(self):
        self.stop.set()
        self.t.join(timeout=60)


def run_one(ds, pipe, inputs: Path, results: Path, n: int, log) -> int:
    d = DATASETS[ds]
    out = results / ds / pipe
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-X", "faulthandler", "-u", "scripts/run_frame.py", "--images", str(inputs / d["images"]),
           "--meta", str(TEST_SETS / d["meta"]), "--map", ",".join(str(inputs / m) for m in d["maps"]),
           "--out", str(out / "pred.csv"), "--trace", str(out / "trace.jsonl"), *COMMON, *PIPELINES[pipe]]
    if d["dem"]:
        cmd += ["--dem", str(inputs / d["dem"])]
    if n:
        cmd += ["--n", str(n)]
    info_path = out / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    info.update(dataset=ds, pipeline=pipe, rule=RULE[pipe], meta=str(TEST_SETS / d["meta"]), cmd=cmd,
                started=time.strftime("%Y-%m-%dT%H:%M:%S"), finished=None, exit_code=None, n_limit=n)
    info.setdefault("attempts", 0)
    info["attempts"] += 1
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"START {ds}/{pipe}: {' '.join(cmd)}")
    t0 = time.time()
    with open(out / "run.log", "a", encoding="utf-8") as rl:
        rl.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {info['attempts']}: {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONUNBUFFERED="1"))
        for line in p.stdout:
            rl.write(line)
            rl.flush()
            if line.startswith("  ") or "wrote" in line or "score" in line or "Error" in line or "Traceback" in line:
                print(f"    [{ds}/{pipe}] {line.rstrip()}", flush=True)
        code = p.wait()
    info.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), exit_code=code, wall_h=round((time.time() - t0) / 3600, 3))
    if (out / "pred.csv").is_file():
        import pandas as pd
        pr = pd.read_csv(out / "pred.csv")
        info.update(frames_done=len(pr), status_counts=pr.status.value_counts().to_dict())
    info_path.write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    log(f"END {ds}/{pipe}: exit {code}, {info['wall_h']} h, {info.get('status_counts')}")
    if code == 0:
        ev = subprocess.run([sys.executable, "scripts/evaluate.py", "--pred", str(out / "pred.csv"), "--meta",
                             str(TEST_SETS / d["meta"]), "--reject", RULE[pipe], "--out-dir", str(out / "evaluation")],
                            cwd=CODE, capture_output=True, text=True, env=dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE"))
        (out / "evaluation.txt").write_text(ev.stdout + ev.stderr, encoding="utf-8")
        if ev.returncode != 0:
            log(f"evaluate.py FAILED for {ds}/{pipe} (exit {ev.returncode}):\n{ev.stderr}")
            return ev.returncode
        log(f"evaluation {ds}/{pipe}:\n" + "\n".join(ev.stdout.splitlines()[:4]))
    return code


def report_and_pack(results: Path, archive: Path, log):
    r = subprocess.run([sys.executable, "vastai/compare_runs.py", "--results", str(results)], cwd=CODE,
                       capture_output=True, text=True, env=dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE"))
    (results / "compare_runs.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        log(f"compare_runs.py FAILED (exit {r.returncode}):\n{r.stderr[-3000:]}")
    tmp = archive.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as t:
        t.add(results, arcname=results.name)
    tmp.replace(archive)
    log(f"archive: {archive} ({archive.stat().st_size / 2**20:.1f} MB)")
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default="/workspace/inputs", help="unpacked DATA_*.zip folders (vastai/setup.sh)")
    ap.add_argument("--results", default="/workspace/results")
    ap.add_argument("--archive", default="/workspace/ideaforge_results.tar.gz")
    ap.add_argument("--only", default="", help="comma list of dataset[:pipeline], e.g. rajasthan_290:tile,changsha_360")
    ap.add_argument("--n", type=int, default=0, help="only the first n frames of each run (smoke test)")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    results, inputs, archive = Path(a.results), Path(a.inputs), Path(a.archive)
    results.mkdir(parents=True, exist_ok=True)
    log = Log(results / "runner.log")
    order = ORDER
    if a.only:
        want = [w.split(":") for w in a.only.split(",")]
        bad = [w[0] for w in want if w[0] not in DATASETS] + [w[1] for w in want if len(w) > 1 and w[1] not in PIPELINES]
        if bad:
            sys.exit(f"unknown dataset / pipeline: {bad}; datasets {list(DATASETS)}, pipelines {list(PIPELINES)}")
        order = [(d, p) for d, p in ORDER if any(w[0] == d and (len(w) == 1 or w[1] == p) for w in want)]
    if a.report_only:
        sys.exit(report_and_pack(results, archive, log))
    log(f"runner start: {len(order)} runs: {order} | inputs {inputs} | results {results} | n={a.n or 'all'}")
    m = manifest(results, inputs, sorted({d for d, _ in order}), log)
    mon = Monitor(results, gpu=m["cuda_available"])
    try:
        for ds, pipe in order:
            code = run_one(ds, pipe, inputs, results, a.n, log)
            report_and_pack(results, archive, log)
            if code != 0:
                log(f"STOPPED: {ds}/{pipe} failed with exit {code}; see {results / ds / pipe / 'run.log'}. "
                    f"Fix the cause and start the runner again (finished frames are kept, --resume continues).")
                sys.exit(code)
    finally:
        mon.close()
    log("runner done: all runs finished")


if __name__ == "__main__":
    main()
