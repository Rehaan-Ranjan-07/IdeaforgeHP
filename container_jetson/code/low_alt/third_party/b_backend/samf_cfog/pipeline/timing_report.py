"""Summarise the time of a run (predictions.csv written by pipeline.final): where the seconds go, how many places are
checked, how many frames hit the time budget. Run it on the Jetson after a run and send the printout with the files.

    python -m pipeline.timing_report --run <dir with predictions.csv>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STEPS = ("t_prep", "t_search", "t_vote", "t_order", "t_check", "t_decide")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    d = pd.read_csv(Path(a.run) / "predictions.csv")
    d = d[d.total_s.notna()].reset_index(drop=True)
    if not len(d):
        raise SystemExit("no frames")
    first, rest = d.iloc[0], d.iloc[1:] if len(d) > 1 else d
    print(f"{len(d)} frames")
    print(f"first frame (includes CUDA / library start-up): {first.total_s:.1f} s   | the rest: median {rest.total_s.median():.1f} s,"
          f" p90 {rest.total_s.quantile(.9):.1f} s, max {rest.total_s.max():.1f} s")
    print("\nmedian seconds per step (frames after the first):")
    for s in STEPS:
        if s in rest:
            print(f"  {s[2:]:8s} {rest[s].median():6.2f}   (p90 {rest[s].quantile(.9):.2f})")
    if "n_checked" in rest and "t_check" in rest:
        ok = rest[rest.n_checked > 0]
        per = (ok.t_check / ok.n_checked).median()
        print(f"\nplaces checked per frame: median {rest.n_checked.median():.0f} (max {rest.n_checked.max():.0f});"
              f" about {per:.2f} s per check")
    if "stop" in rest:
        st = rest.stop.astype(str)
        print("frames stopped by: early stop", int(st.str.startswith("early").sum()), "| time budget",
              int(st.str.startswith("time").sum()), "| all places checked", int((st == "all").sum()),
              "| give-up", int(st.str.startswith("giveup").sum()))
    if "status" in rest:
        print(f"answered: {(rest.status == 'ok').mean():.0%}")
    if "size_m" in rest:
        print("\nmedian seconds per frame by tile size (m):")
        print(rest.groupby("size_m").total_s.agg(["count", "median", "max"]).round(1).to_string())


if __name__ == "__main__":
    main()
