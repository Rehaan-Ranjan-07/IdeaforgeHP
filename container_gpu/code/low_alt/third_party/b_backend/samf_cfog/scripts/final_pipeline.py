#!/usr/bin/env python
"""One entry point for the whole pipeline: write the config, check the models, build the tile indexes, learn the whitening, run, score.

Every step calls the modules in code/samf_cfog (python -m pipeline.<name>) from that folder, so paths you pass here may be relative to where you run this.

  python scripts/final_pipeline.py config  --out cfg.json --d1-ckpt D1.pth --configa-ckpt configA_ckpt_best.zip --restormer-ckpt restormer.pth \\
        --index-d1 idx_d1 --index-configa idx_configa [--models d1,configa] [--prep madcow|current] [--budget 8.5]
  python scripts/final_pipeline.py check   --config cfg.json                       # loads each model, embeds 16 random images (dim, ms/image)
  python scripts/final_pipeline.py offset  --meta frames.csv --out moved.csv       # moved start points (lat_sc, lon_sc), up to 5 km, seeded
  python scripts/final_pipeline.py index   --config cfg.json --map A.tif,B.tif --meta moved.csv      # tile index of every model (or --whole)
  python scripts/final_pipeline.py whiten  --config cfg.json                       # learn + cache the whitening of every index (also done on first load)
  python scripts/final_pipeline.py run     --config cfg.json --images dir --meta moved.csv --map A.tif,B.tif --out run1 [--alt-max 500] [--n 20]
  python scripts/final_pipeline.py score   --run run1 --meta moved.csv --map A.tif,B.tif         # truth is read only here
  python scripts/final_pipeline.py table   --run run1 --meta moved.csv --map A.tif,B.tif --name site   # per-height-band table

Resumable: `index` and `run` continue where they stopped.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code" / "samf_cfog"
if not CODE.exists():                                            # run from the Colab unzip of samf_cfog_code.zip
    CODE = HERE.parent
INPUT_PX = {"d1": 252, "configa": 224}

# The current pipeline (the default of pipeline/settings.py; variant `blocks_wide` of pipeline/variants.py adds the calibration log), written out in full so that the config file says what runs:
# 50 places (no adaptive K, no cut) + 25 vote hits -> cheap CFOG order -> first 50 checked (window = footprint + 0.4 x tile; headings +-12 deg and scales
# 0.88-1.12, steps derived per frame) -> block-binomial evidence test (5 x 5 blocks over the whole window, threshold log10(places / (1/3)) = 2.18)
# -> the CFOG position as found. log_all_crops only adds a calibration log (not in total_s) and does not change an answer.
CURRENT_PIPELINE = dict(block_grid=5, derived_eps=1.0 / 3.0, log_all_crops=False, max_checks=50, pool_mult=1.0, check_margin_frac=0.4,
                        check_rot_range=12.0, check_scale_range=0.12, check_tol_px=3.0, check_search="climb")


def absp(p):
    return str(Path(p).resolve()) if p else p


def run_mod(mod, *args):
    cmd = [sys.executable, "-m", mod, *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=CODE)
    if r.returncode:
        sys.exit(r.returncode)


def load_cfg(path):
    return json.load(open(path))


def model_cfg(cfg, model, workdir):
    """A config in which `model` is the only embedder, with its own index folder (used to build / check / whiten that index)."""
    c = dict(cfg)
    c.pop("retrieval_models", None)
    if model == "d1":
        c.update(embedder="d1", input_px=INPUT_PX["d1"], index_dir=cfg["index_dir"])
    else:
        c.update(embedder="configa", input_px=INPUT_PX["configa"], index_dir=cfg["index_configa"])
    p = Path(workdir) / f"cfg_{model}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(c, open(p, "w"), indent=1)
    return str(p.resolve())


def models_of(cfg):
    return list(cfg.get("retrieval_models") or ["d1"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    a = sp.add_parser("config")
    a.add_argument("--out", required=True)
    a.add_argument("--d1-ckpt", required=True)
    a.add_argument("--index-d1", required=True)
    a.add_argument("--configa-ckpt", default="")
    a.add_argument("--index-configa", default="")
    a.add_argument("--restormer-ckpt", default="")
    a.add_argument("--models", default="d1,configa", help="d1 | configa | d1,configa  (the retrieval models; two = tile scores averaged)")
    a.add_argument("--prep", default="madcow", choices=["madcow", "current"])
    a.add_argument("--device", default="cuda")
    a.add_argument("--budget", type=float, default=8.5, help="seconds after which no new place is checked (counted from the end of the preprocessing for madcow)")

    for name in ("check", "whiten"):
        b = sp.add_parser(name)
        b.add_argument("--config", required=True)
    c = sp.add_parser("offset")
    c.add_argument("--meta", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--offset-m", type=float, default=5000.0)
    c.add_argument("--seed", type=int, default=0)
    d = sp.add_parser("index")
    d.add_argument("--config", required=True)
    d.add_argument("--map", required=True)
    g = d.add_mutually_exclusive_group(required=True)
    g.add_argument("--meta")
    g.add_argument("--whole", action="store_true")
    d.add_argument("--max-size", type=float, default=640.0)
    d.add_argument("--only", help="build one model only: d1 | configa")
    e = sp.add_parser("run")
    e.add_argument("--config", required=True)
    e.add_argument("--images", required=True)
    e.add_argument("--meta", required=True)
    e.add_argument("--map", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--alt-max", type=float, default=0.0, help="run only frames below this altitude (m)")
    e.add_argument("--n", type=int, default=0, help="only n frames, spread over altitude (smoke test)")
    for name in ("score", "table"):
        s = sp.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--meta", required=True)
        s.add_argument("--map", required=True)
        s.add_argument("--name", default="")
    x = ap.parse_args()

    if x.cmd == "config":
        models = [m for m in x.models.split(",") if m]
        cfg = dict(samf_ckpt=absp(x.d1_ckpt), index_dir=absp(x.index_d1), radius_m=5000.0, device=x.device, batch=64,
                   whiten_dim=1024, whiten_sample=40000, time_budget_s=x.budget, **CURRENT_PIPELINE)
        if models != ["d1"]:
            cfg.update(retrieval_models=models, fusion="avgraw")
        if "configa" in models:
            if not (x.configa_ckpt and x.index_configa):
                sys.exit("configa needs --configa-ckpt and --index-configa")
            cfg.update(configa_ckpt=absp(x.configa_ckpt), index_configa=absp(x.index_configa))
        if x.prep == "madcow":
            if not x.restormer_ckpt:
                sys.exit("--prep madcow needs --restormer-ckpt (or use --prep current)")
            cfg.update(prep_mode="madcow", restormer_ckpt=absp(x.restormer_ckpt), wallis=True, budget_after_prep=True)
        json.dump(cfg, open(x.out, "w"), indent=1)
        print("written", x.out)
        print(json.dumps(cfg, indent=1))
        return

    if x.cmd == "offset":
        run_mod("pipeline.make_offset", "--meta", absp(x.meta), "--offset-m", x.offset_m, "--seed", x.seed, "--out", absp(x.out))
        return

    if x.cmd in ("check", "index", "whiten", "run"):
        x.config = absp(x.config)
        cfg = load_cfg(x.config)
        work = Path(x.config).parent / "_model_cfgs"

    if x.cmd == "check":
        for m in models_of(cfg):
            run_mod("pipeline.embedders", "--config", model_cfg(cfg, m, work), "--embedder", m)
    elif x.cmd == "index":
        for m in models_of(cfg):
            if x.only and x.only != m:
                continue
            args = ["--map", ",".join(absp(p) for p in x.map.split(",")), "--config", model_cfg(cfg, m, work), "--max-size", x.max_size]
            args += ["--whole"] if x.whole else ["--meta", absp(x.meta)]
            run_mod("pipeline.build_index", *args)
    elif x.cmd == "whiten":
        for m in models_of(cfg):
            mc = model_cfg(cfg, m, work)
            code = ("from pipeline.locate import Index; from pipeline.settings import PipeConfig; "
                    f"pc = PipeConfig.load(r'{mc}'); Index(pc.index_dir, pc)")
            print("+ whiten", m, flush=True)
            r = subprocess.run([sys.executable, "-c", code], cwd=CODE)
            if r.returncode:
                sys.exit(r.returncode)
    elif x.cmd == "run":
        import pandas as pd
        meta = absp(x.meta)
        if x.alt_max:
            d = pd.read_csv(meta)
            d = d[d.alt < x.alt_max]
            meta = str(Path(x.out).resolve().with_name(Path(x.out).name + "_meta_sel.csv"))
            d.to_csv(meta, index=False)
            print(len(d), "frames below", x.alt_max, "m ->", meta)
        args = ["--images", absp(x.images), "--meta", meta, "--map", ",".join(absp(p) for p in x.map.split(",")), "--config", x.config, "--out", absp(x.out)]
        if x.n:
            args += ["--n", x.n]
        run_mod("pipeline.final", *args)
    elif x.cmd == "score":
        run_mod("pipeline.score", "--run", absp(x.run), "--meta", absp(x.meta), "--map", ",".join(absp(p) for p in x.map.split(",")))
    elif x.cmd == "table":
        import shutil
        root = Path(x.run).resolve().with_name(Path(x.run).name + "_table")
        (root / "default").mkdir(parents=True, exist_ok=True)
        for f in ("predictions.csv", "candidates.jsonl"):
            shutil.copy(Path(x.run) / f, root / "default" / f)
        run_mod("pipeline.compare", "--root", root, "--meta", absp(x.meta), "--map", ",".join(absp(p) for p in x.map.split(",")), "--name", x.name)
        print("tables written to", root / "comparison.csv")


if __name__ == "__main__":
    main()
