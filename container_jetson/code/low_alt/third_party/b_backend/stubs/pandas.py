"""Stand-in for pandas (low_alt 2.1.0). The Jetson image deliberately has no pandas (requirements.txt: CLI-only), and two of B's modules the worker
imports (pipeline/build_index.py, pipelineB/ppt/relief.py) import it at the top for code paths the worker never runs (CSV / index-building CLIs).
`import pandas as pd` works, any attribute is a placeholder, and CALLING anything raises, so a path that really needs pandas fails loudly."""


class _Missing:
    def __init__(self, name):
        self._name = name

    def __getattr__(self, item):
        return _Missing(f"{self._name}.{item}")

    def __call__(self, *a, **k):
        raise ImportError(f"pandas is not installed in this image (stub): pandas.{self._name} was called")

    def __getitem__(self, item):
        return _Missing(f"{self._name}[{item!r}]")

    def __or__(self, other):
        return self

    __ror__ = __or__


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Missing(name)
