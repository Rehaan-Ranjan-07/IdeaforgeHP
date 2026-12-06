"""Parent-process client of B's worker (third_party/b_backend/worker.py; 2.1.0).

B is the second back-end; D is this package's own path (locate.py); E0 combines their answers (f2.e0).
BClient starts the worker once (before READY; its start-up loads B's two tile indexes and the map), then
    submit(request)      sends one frame's products (returns at once)
    collect(timeout_s)   returns the reply, or None if it does not arrive in time (the frame then has no B answer)
so that B can run while D works (GEOLOC_B_OVERLAP) or after it. Any failure disables B for the rest of the run, with a
log line; the frames then get D's answer alone (E0's "only D answers"). B's code is never imported into this process.
"""
import os
import pickle
import select
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.environ.get("GEOLOC_B_WORKER") or os.path.join(HERE, "third_party", "b_backend", "worker.py")


def _log(msg):
    print(f"[low_alt B] {msg}", file=sys.stderr, flush=True)


class BClient:
    """Client of B's worker: length-prefixed pickled messages over the worker's stdin and stdout."""

    def __init__(self, cfg_path, maps, start_timeout_s=540.0):
        """Start the worker and wait up to start_timeout_s for its ready message; raise RuntimeError otherwise."""
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",) and not k.startswith("GEOLOC_PREP")}
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen([sys.executable, WORKER, cfg_path, ",".join(maps)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, env=env, cwd=os.path.dirname(WORKER))
        self.pending = False
        self.dead = False
        first = self._read(time.monotonic() + start_timeout_s)
        if not first or not first.get("ready"):
            self.close()
            raise RuntimeError(f"B worker did not start: {(first or {}).get('error', 'no reply')}\n{(first or {}).get('trace', '')}")

    def _read_exact(self, n, deadline):
        """Read exactly n bytes from the worker; None on deadline, end of file or worker exit."""
        fd, buf = self.proc.stdout.fileno(), b""
        while len(buf) < n:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            r, _, _ = select.select([fd], [], [], min(left, 1.0))
            if not r:
                if self.proc.poll() is not None:
                    return None
                continue
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    def _read(self, deadline):
        """Read one length-prefixed pickled message, or None."""
        h = self._read_exact(4, deadline)
        if h is None:
            return None
        body = self._read_exact(struct.unpack(">I", h)[0], deadline)
        return None if body is None else pickle.loads(body)

    def submit(self, req):
        """Send one request; return False if B is disabled or the write fails."""
        if self.dead:
            return False
        try:
            if self.pending:                              # An uncollected reply (earlier timeout): drain it first.
                self._read(time.monotonic() + 40.0)
                self.pending = False
            b = pickle.dumps(req, protocol=4)
            self.proc.stdin.write(struct.pack(">I", len(b)) + b)
            self.proc.stdin.flush()
            self.pending = True
            return True
        except (BrokenPipeError, OSError) as e:
            self._fail(f"submit failed: {e}")
            return False

    def collect(self, timeout_s):
        """Return the pending reply, or None if it does not arrive within timeout_s; a worker exit disables B."""
        if self.dead or not self.pending:
            return None
        rep = self._read(time.monotonic() + max(timeout_s, 0.0))
        if rep is not None:
            self.pending = False
        elif self.proc.poll() is not None:
            self._fail("worker exited")
        return rep

    def _fail(self, why):
        """Disable B for the rest of the run and log the reason."""
        _log(f"DISABLED for the rest of the run: {why}")
        self.dead = True

    def close(self):
        """Kill the worker if it is still running."""
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:  # noqa: BLE001
            pass
