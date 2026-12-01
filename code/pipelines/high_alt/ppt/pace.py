"""Pacing of the coarse search's GPU work (a serving addition; not part of the source package).

The coarse search scores up to 36 templates against the whole search square, each with about ten FFTs of the full map grid and as many multiply-accumulates
over map spectra of the same size, all queued on the GPU without a pause. On the test Orin NX that sustained memory traffic resets the board about one
second into the loop. A plain 512 MB tensor copy in a loop, with none of our code, resets it in the same way, while a compute-only load of the same
length does not. The same frame, with the same code, answers correctly when the GPU is held to about half load.

A Pacer gives the GPU that pause: after each step it waits for the queued work, then sleeps so that the GPU has worked for `duty` of the wall time
(0.5 = it rests as long as it worked). It only waits and sleeps: no number that reaches an answer is touched, so answers are the same at every duty.
The cost is time: at 0.5 the scoring loop takes about twice as long.

`duty` is constants.json serve.coarse_gpu_duty, set once at start-up by the Localizer; 1.0 switches the pacing off (no synchronisation, no sleep), and
that is the default of this module, so scripts and tests that never call set_duty are not paced. A Pacer lives for one call of the loop it paces and
looks only at that call's own clock: nothing is carried from one frame to the next.
"""
from __future__ import annotations

import math
import time

MIN_DUTY = 0.05
PACE: dict = {"coarse_gpu_duty": 1.0}      # set once at start-up (set_duty); 1.0 = no pacing


def set_duty(value) -> float:
    """Set the share of the wall time the GPU may work in the paced loops (MIN_DUTY..1.0; 1.0 = no pacing). Returns the value set."""
    v = float(value)
    if not (math.isfinite(v) and MIN_DUTY <= v <= 1.0):
        raise ValueError(f"coarse_gpu_duty must be between {MIN_DUTY} and 1.0, got {value!r}")
    PACE["coarse_gpu_duty"] = v
    return v


class Pacer:
    """step() after a piece of GPU work: wait for it, then rest (1 - duty) / duty times as long as it took. Does nothing when duty is 1.0 or the
    work is not on the GPU. `sync`, `clock` and `sleep` are seams for the tests; by default torch.cuda.synchronize, time.perf_counter, time.sleep."""

    def __init__(self, on_gpu: bool, duty=None, sync=None, clock=time.perf_counter, sleep=time.sleep):
        d = float(PACE["coarse_gpu_duty"] if duty is None else duty)
        self.rest = (1.0 - d) / d if (on_gpu and MIN_DUTY <= d < 1.0) else 0.0
        self._sync, self._clock, self._sleep = sync, clock, sleep
        if self.rest and self._sync is None:
            import torch
            self._sync = torch.cuda.synchronize
        self._t = clock() if self.rest else 0.0

    def step(self) -> None:
        if not self.rest:
            return
        self._sync()
        busy = self._clock() - self._t
        if busy > 0:
            self._sleep(busy * self.rest)
        self._t = self._clock()
