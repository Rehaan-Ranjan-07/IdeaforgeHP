"""E2: more matcher candidates at low altitude, plus the matcher call-saving knobs (low_alt 1.3.0). All off by default.

Ported from the 4 Dec 2026 low-altitude bundle (code_policy_patched/eval/x3_rerank.py; stage 1 saved each retrieval list's top
places there). E2: below `extra_max_alt_m` (metadata altitude, an input), when none of CFOG's top-10 gives a valid matcher
fit, also match the top `extra` places of every retrieval list (sq, sq2, vote, vote2), round-robin by list rank, skipping a
place within 0.5 tile of one already checked; same validity test, most inliers wins.

Knobs (speed.json "e2", env overrides, same names as the bundle):
    extra          GEOLOC_X3_EXTRA          places taken from every list; 0 = E2 off
    extra_max_alt_m GEOLOC_X3_EXTRA_MAX     altitude gate in metres (250)
    es             GEOLOC_X3_ES             stop matching CFOG candidates at the first valid fit with >= es inliers; 0 = off
    extra_floor    GEOLOC_X3_EXTRA_FLOOR    an E2 fit counts only with >= extra_floor inliers
    cap            GEOLOC_X3_CAP            at most cap matcher calls per frame (CFOG candidates + extras); 0 = no cap
    gate_psr       GEOLOC_X3_GATE_PSR       skip E2 when CFOG's best-peak psr is above this; 0 = no gate

Pure functions: locate.py only calls them, tests/low_alt/test_e2.py checks them without a GPU.
"""
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = dict(extra=0, extra_max_alt_m=250.0, es=0, extra_floor=0, cap=0, gate_psr=0.0)
ENV = dict(extra="GEOLOC_X3_EXTRA", extra_max_alt_m="GEOLOC_X3_EXTRA_MAX", es="GEOLOC_X3_ES",
           extra_floor="GEOLOC_X3_EXTRA_FLOOR", cap="GEOLOC_X3_CAP", gate_psr="GEOLOC_X3_GATE_PSR")


def settings(speed=None):
    """DEFAULTS, then speed.json "e2", then the environment; ints stay ints, the rest are floats."""
    if speed is None:
        try:
            with open(os.path.join(HERE, "speed.json"), encoding="utf-8") as fh:
                speed = json.load(fh)
        except OSError:
            speed = {}
    s = dict(DEFAULTS)
    s.update({k: v for k, v in (speed.get("e2") or {}).items() if k in DEFAULTS})
    for k, name in ENV.items():
        v = os.environ.get(name, "").strip()
        if v:
            s[k] = v
    return {k: (float(s[k]) if isinstance(DEFAULTS[k], float) else int(float(s[k]))) for k in DEFAULTS}


def keep_lists(sources, n):
    """{list name: [(centre_e, centre_n), ...]} of the top n of every retrieval list; sources = [(name, [place dicts]), ...]."""
    return {name: [(float(d["centre_e"]), float(d["centre_n"])) for d in L[:n]] for name, L in sources}


def extra_places(lists, seen, tile_side, n):
    """Yield (list rank j, list name, (centre_e, centre_n)): round-robin by rank, list names sorted within a rank, a place
    within 0.5 tile of one in `seen` skipped. `seen` (the CFOG places already matched) is extended with every yielded place."""
    for j in range(n):
        for name in sorted(lists):
            if j >= len(lists[name]):
                continue
            ce, cn = lists[name][j]
            if any(math.hypot(ce - a, cn - b) <= 0.5 * tile_side for a, b in seen):
                continue
            seen.append((ce, cn))
            yield j, name, (ce, cn)


def runs_extras(cfg, any_valid, alt_m, psr):
    """E2 applies: switched on, no valid fit yet, altitude below the gate, and CFOG's psr not above the optional gate."""
    if cfg["extra"] <= 0 or any_valid or not (alt_m < cfg["extra_max_alt_m"]):   # nan altitude: no extras
        return False
    return not (cfg["gate_psr"] and psr > cfg["gate_psr"])


def stop_after(cfg, fit):
    """Early stop (es): a valid fit with at least cfg["es"] inliers ends the CFOG-candidate loop."""
    return bool(cfg["es"]) and "centre_px" in fit and fit["inliers"] >= cfg["es"]


def cap_reached(cfg, n_calls):
    return bool(cfg["cap"]) and n_calls >= cfg["cap"]


def counts(cfg, inliers):
    """An E2 fit joins the valid ones only with at least extra_floor inliers."""
    return inliers >= cfg["extra_floor"]


def run_extras(cfg, sources, x3_list, tile_side, alt_m, psr, any_valid, n_main, probe, out_of_time=lambda: False, rank0=10):
    """The E2 loop. `probe(j, src, centre_e, centre_n)` reads the map window, matches and fits one place and returns
    dict(inliers=int, valid=bool[, matches, e, n]) with e / n already in the drone frame. Returns
    (fits to add to the valid ones, per-place log, n_extra, seconds in the extras, timed_out)."""
    fits, log, n_extra, t_extra = [], [], 0, 0.0
    if not runs_extras(cfg, any_valid, alt_m, psr):
        return fits, log, n_extra, t_extra, False
    seen = [(cd["centre_e"], cd["centre_n"]) for cd in x3_list]
    for j, src, (ce, cn) in extra_places(keep_lists(sources, cfg["extra"]), seen, tile_side, cfg["extra"]):
        if cap_reached(cfg, n_main + n_extra):
            break
        if out_of_time():
            return fits, log, n_extra, t_extra, True
        t0 = time.perf_counter()
        r = probe(j, src, ce, cn)
        t_extra += time.perf_counter() - t0
        n_extra += 1
        ent = dict(src=src, list_rank=j, inliers=int(r["inliers"]), valid=bool(r["valid"]))
        if r["valid"]:
            ent.update(e=r["e"], n=r["n"], matches=r["matches"])
            if counts(cfg, r["inliers"]):
                fits.append(dict(rank=rank0 + j, inliers=r["inliers"], matches=r["matches"], e=r["e"], n=r["n"]))
        log.append(ent)
    return fits, log, n_extra, t_extra, False
