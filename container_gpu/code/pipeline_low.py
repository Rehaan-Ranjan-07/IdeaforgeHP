"""Adapter between altitude_router.py and the low-altitude pipeline (low_alt.locate.Localizer).

The router calls load() once before READY, then localize_one(image_path, meta, state) for each row; it returns
(lat, lon, confidence), or None for no_match. Folders are set in low_alt/config.py (GEOLOC_MAP_DIR, GEOLOC_MODELS_DIR
and GEOLOC_PREPROCESS_DIR override the /data paths).

- Nothing heavy is imported at module import time (torch, cv2 and low_alt.locate are loaded inside load()), so READY
  is reached even if a dependency is missing.
- A start-up failure is logged to stderr and makes this pipeline answer no_match for every frame (state None).
- Output printed to stdout by the pipeline or its libraries is redirected to stderr, so stdout carries only READY and
  RESULT lines.
- The process is shared with high_alt: Localizer.load() sets environment variables that only low_alt reads and puts
  vendored folders on sys.path; high_alt imports only absolute `high_alt.*` names and reads none of those variables.
  No global torch thread, cuDNN or grad setting is changed (GEOLOC_TAD=off).
"""
import contextlib
import sys
import time
import traceback

__version__ = "1.1.0"


def _log(msg):
    print(f"[low_alt] {msg}", file=sys.stderr, flush=True)


def load():
    """Load the Localizer; return it, or None (logged) if start-up fails."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import low_alt
            from low_alt import locate
            _log(f"versions {low_alt.versions()}")
            return locate.Localizer().load()
    except Exception as e:  # noqa: BLE001
        print(f"[low_alt] LOAD FAILED, every low-altitude frame answers no_match: {type(e).__name__}: {e}\n"
              f"{traceback.format_exc()}", file=sys.stderr, flush=True)
        return None


def _parse_row(meta):
    """Apply low_alt.io.parse_row's conversions: numeric columns become float (blank or unparseable values become None);
    a missing required column raises ValueError."""
    from low_alt import io
    meta = dict(meta)
    for key in io.NUMERIC:
        if key in meta:
            try:
                meta[key] = float(meta[key])
            except (TypeError, ValueError):
                meta[key] = None
    missing = [k for k in io.REQUIRED if meta.get(k) is None]
    if missing:
        raise ValueError(f"row is missing required columns: {missing}")
    return meta


def localize_one(image_path, meta, state):
    """Return (lat, lon, confidence) for one frame, or None for no_match, and log a one-line summary to stderr."""
    if state is None:
        return None
    t0 = time.monotonic()
    name = meta.get("filename", image_path)
    with contextlib.redirect_stdout(sys.stderr):
        fix = state.localize_one(image_path, _parse_row(meta))
    secs = time.monotonic() - t0
    last = getattr(state, "last", None) or {}
    reason = last.get("reason", "rule declined" if fix is None else "")
    e0 = f" | e0 {last['e0']}" if last.get("e0") else ""
    st = last.get("cfog_stats") or {}
    split = " ".join(f"{k} {v:.2f}" for k, v in (last.get("seconds") or {}).items() if isinstance(v, (int, float)))
    cf = (f" | cfog windows {st.get('n_win', 0)} read {st.get('t_read', 0.0):.2f} s gpu {st.get('t_gpu', 0.0):.2f} s "
          f"[{st.get('src', '')}]") if st else ""
    _log(f"{name}: {'match p=%.3f' % fix.confidence if fix is not None else 'no_match (' + reason + ')'} in {secs:.1f} s"
         + ("  OVER BUDGET (> 30 s counts as no_match)" if secs > 30.0 else "") + (f" | s: {split}" if split else "") + e0 + cf)
    return None if fix is None else (fix.lat, fix.lon, fix.confidence)
