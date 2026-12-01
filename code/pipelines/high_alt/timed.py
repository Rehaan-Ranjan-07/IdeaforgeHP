"""The source package's Locator plus the one thing serving adds: a guard for the 30 s per-image budget.

The package's Locator has no time limit of its own (localize_dense takes a `deadline`, but nothing sets it). Almost all of a frame's time is one
rank-1 chain (coarse search, precise check, height sweep, tile vote); a refused frame then pays up to three more chains, one per fallback candidate.
This subclass leaves a candidate out when the time left cannot cover a chain as long as everything the frame has already used. It touches nothing
else, only looks at this frame's own clock, and `begin` / `end` set and clear it for every frame, so nothing is carried from one frame to the next.
The threshold is an estimate to be tuned on the Jetson.
"""
import time

from pipelines.high_alt.ppt.search.locate import Locator


class TimedLocator(Locator):
    t_start = None
    deadline = None

    def begin(self, t_start, deadline):
        self.t_start, self.deadline = t_start, deadline

    def end(self):
        self.t_start = self.deadline = None

    def _try_fallback(self, img, m, fr, sampler, c, k, F0, coarse_gsd, frame_fn0, fine_m, tried):
        if self.deadline is not None and self.t_start is not None:
            now = time.perf_counter()
            if now + (now - self.t_start) > self.deadline:
                return dict(rank=k + 1, result="skipped_time_budget"), None
        return super()._try_fallback(img, m, fr, sampler, c, k, F0, coarse_gsd, frame_fn0, fine_m, tried)
