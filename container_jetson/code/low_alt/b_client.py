"""low_alt 2.1.0: parent side of B's worker (third_party/b_backend/worker.py).

BClient starts the worker once (before READY; its start-up loads B's two tile indexes and the map), then
    submit(request)      send one frame's products (returns at once)
    collect(timeout_s)   the reply, or None if it is not there in time (the frame then has no B answer)
so B can run while D works (GEOLOC_B_OVERLAP) or after it. Any failure disables B for the rest of the run, with a log line: the frames
then get D's answer alone (E0's "only D answers"). No import of B's code happens in this process.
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
    def __init__(self, cfg_path, maps, start_timeout_s=540.0):
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",) and not k.startswith("GEOLOC_PREP")}
        env["PYTHONUNBUFFERED"] = "1"
        if env.get("TORCH_HOME"):           # Config A's torch.hub.load writes hub/trusted_list; the models folder is read-only
            from .b_index import writable_torch_home
            env["TORCH_HOME"] = writable_torch_home(env["TORCH_HOME"])
        self.proc = subprocess.Popen([sys.executable, WORKER, cfg_path, ",".join(maps)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=None, env=env, cwd=os.path.dirname(WORKER))
        self.pending = False
        self.dead = False
        first = self._read(time.monotonic() + start_timeout_s)
        if not first or not first.get("ready"):
            self.close()
            raise RuntimeError(f"B worker did not start: {(first or {}).get('error', 'no reply')}\n{(first or {}).get('trace', '')}")

    def _read_exact(self, n, deadline):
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
        h = self._read_exact(4, deadline)
        if h is None:
            return None
        body = self._read_exact(struct.unpack(">I", h)[0], deadline)
        return None if body is None else pickle.loads(body)

    def submit(self, req):
        if self.dead:
            return False
        try:
            if self.pending:                              # a reply nobody collected (timeout): drop it before the next request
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
        if self.dead or not self.pending:
            return None
        rep = self._read(time.monotonic() + max(timeout_s, 0.0))
        if rep is not None:
            self.pending = False
        elif self.proc.poll() is not None:
            self._fail("worker exited")
        return rep

    def _fail(self, why):
        _log(f"DISABLED for the rest of the run: {why}")
        self.dead = True

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except Exception:  # noqa: BLE001
            pass
