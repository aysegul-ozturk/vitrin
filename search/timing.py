"""Per-request stage timings without passing a timer through every call.

    with collect() as timings:       # in the API endpoint
        ...                          # code below calls stage("ann") etc.
    timings -> {"ann": 0.012, ...}   # seconds

Outside collect(), stage() costs nothing, so offline code (evaluation,
training) is unaffected.
"""
import time
from contextlib import contextmanager
from contextvars import ContextVar

_current: ContextVar = ContextVar("vitrin_timings", default=None)


@contextmanager
def collect():
    timings = {}
    token = _current.set(timings)
    try:
        yield timings
    finally:
        _current.reset(token)


@contextmanager
def stage(name):
    timings = _current.get()
    if timings is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start
