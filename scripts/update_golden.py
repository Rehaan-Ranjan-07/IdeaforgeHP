#!/usr/bin/env python3
"""Regenerate tests/golden/ and tests/golden/highalt/ from the CURRENT code of this repository.

The goldens pin the behaviour of the low-altitude code (tests/golden/README.md) and of the high-altitude code (tests/golden/highalt/README.md).
Regenerating them from the current code makes every
test pass by definition, so it must only be done when a behaviour change is INTENDED, and the PR must say what changed and why.

    python3 scripts/update_golden.py --accept-behaviour-change

Needs what requirements-ci.txt pins (numpy, OpenCV, scipy, pyproj, rasterio). Does not need the original packages, torch, weights or a map.
The high-altitude part runs the Locator on synthetic scenes on the CPU: about two minutes.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "code")]

WARNING = """
################################################################################
#  WARNING: this REWRITES the golden files in tests/golden/ and tests/golden/highalt/ from the current
#  code. That switches off the regression check for every difference it hides.
#  Only do it for an intended behaviour change, then:
#    - review the diff of tests/golden check that only what you meant moved,
#    - explain every changed golden file, and why, in the PR description.
################################################################################
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accept-behaviour-change", action="store_true", help="required: confirms the change in behaviour is intended")
    args = ap.parse_args(argv)
    print(WARNING, file=sys.stderr)
    if not args.accept_behaviour_change:
        print("Refusing to run without --accept-behaviour-change.", file=sys.stderr)
        return 2

    import goldenlib as G
    G.GOLDEN.mkdir(exist_ok=True)
    for area, data in G.compute(G.repo_mods()).items():
        G.dump(G.GOLDEN / f"{area}.json", data)
        print(f"wrote tests/golden/{area}.json")
    (G.GOLDEN / "serve_protocol.txt").write_text(G.protocol_transcript(G.load_run()), encoding="utf-8")
    print("wrote tests/golden/serve_protocol.txt")

    import goldenlib_high as H
    H.HIGH.mkdir(exist_ok=True)
    mods = H.load_mods()
    H.write_all(mods, H.HIGH, log=lambda area: print(f"wrote tests/golden/highalt/{area}.json", flush=True))
    print("Now review the diff of tests/golden and justify every change in the PR.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
