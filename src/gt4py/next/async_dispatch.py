# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""In-order asynchronous execution of compiled CPU programs.

Queued calls run in submission order on a single executor thread. By default that is a
dedicated worker thread. Inside `run_on_helper_thread` it is the calling thread instead, while
the Python code runs on a helper thread: this keeps the calling thread the only one starting
OpenMP parallel regions, which matters when it also runs OpenMP code of its own (e.g. a Fortran
host model), since every thread starting regions gets its own OpenMP thread team.

The queued callables must release the GIL while computing, otherwise nothing overlaps with the
submitting thread. Errors raised by a queued call are re-raised by the next `synchronize()`;
calls queued after a failing one are dropped.
"""

from __future__ import annotations

import atexit
import contextvars
import json
import queue
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, TypeVar

from gt4py.next import config


_R = TypeVar("_R")

_trace: list[tuple[str, int, str, str]] | None = [] if config.ASYNC_TRACE_FILE else None


def _record(event: str, label: str = "") -> None:
    if _trace is not None:
        _trace.append((event, time.perf_counter_ns(), threading.current_thread().name, label))


def write_trace() -> None:
    """Write the recorded trace to `GT4PY_ASYNC_TRACE_FILE`; also runs at interpreter exit."""
    if _trace and config.ASYNC_TRACE_FILE:
        with open(config.ASYNC_TRACE_FILE, "w") as f:
            for event, t_ns, thread, label in _trace:
                f.write(
                    json.dumps({"event": event, "t_ns": t_ns, "thread": thread, "label": label})
                    + "\n"
                )


_STOP = object()


class _Stream:
    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._cond = threading.Condition()
        #: Read without the lock on the hot path; only the GIL-atomic truthiness matters there.
        self.pending = 0
        self.error: BaseException | None = None
        self._executor: int | None = None
        self._picked_up = threading.Event()

    def submit(self, func: Callable[..., Any], *args: Any) -> None:
        if _trace is not None:
            _record("submit", _label(func, args))
        with self._cond:
            idle = self.pending == 0
            self.pending += 1
        if idle:
            self._picked_up.clear()
        self._queue.put((func, args))
        if idle:
            # An idle executor needs the GIL to start the call, which this thread would otherwise
            # keep for up to a whole switch interval: wait until the executor has the item.
            self._picked_up.wait()

    def execute(self) -> None:
        """Run queued calls on the current thread until `stop()` is reached."""
        self._executor = threading.get_ident()
        while True:
            item = self._queue.get()
            self._picked_up.set()
            if item is _STOP:
                return
            func, args = item
            try:
                if self.error is None:
                    if _trace is not None:
                        _record("start", _label(func, args))
                    func(*args)
                    if _trace is not None:
                        _record("end")
            except BaseException as error:
                self.error = error
            finally:
                del item, func, args  # release the buffers before reporting completion
                with self._cond:
                    self.pending -= 1
                    if self.pending == 0:
                        self._cond.notify_all()

    def stop(self) -> None:
        self._queue.put(_STOP)

    def synchronize(self) -> None:
        if threading.get_ident() == self._executor:
            # A queued call touching field data: everything before it has already run.
            return
        if _trace is not None:
            _record("sync_begin", f"pending={self.pending}")
        with self._cond:
            self._cond.wait_for(lambda: self.pending == 0)
            error, self.error = self.error, None
        if _trace is not None:
            _record("sync_end")
        if error is not None:
            raise error


def _label(func: Callable[..., Any], args: tuple[Any, ...]) -> str:
    target = getattr(args[0], "_sdfg", None) if args else None
    name = getattr(target, "name", None) or getattr(func, "__name__", None)
    return str(name if name is not None else func)


_worker_stream: _Stream | None = None
_worker_stream_lock = threading.Lock()
_current_stream: contextvars.ContextVar[_Stream | None] = contextvars.ContextVar(
    "_current_stream", default=None
)


def _stream() -> _Stream:
    if (stream := _current_stream.get()) is not None:
        return stream
    global _worker_stream
    if _worker_stream is None:
        with _worker_stream_lock:
            if _worker_stream is None:
                _worker_stream = _Stream()
                threading.Thread(
                    target=_worker_stream.execute, name="gt4py-async-dispatch", daemon=True
                ).start()
    return _worker_stream


def submit(func: Callable[..., Any], *args: Any) -> None:
    """Queue `func(*args)`; `args` must keep every buffer the call touches alive."""
    _stream().submit(func, *args)


def synchronize() -> None:
    """Block until all queued calls have finished and re-raise the first error among them."""
    stream = _current_stream.get() or _worker_stream
    if stream is not None and (stream.pending or stream.error is not None):
        stream.synchronize()


def run_on_helper_thread(func: Callable[..., _R], *args: Any, **kwargs: Any) -> _R:
    """
    Call `func` on a helper thread while the calling thread executes the programs it queues.

    Returns once `func` has returned and all calls it queued have finished. Exceptions of `func`
    and of the queued calls are re-raised here.
    """
    synchronize()
    stream = _Stream()
    context = contextvars.copy_context()
    context.run(_current_stream.set, stream)
    outcome: list[tuple[bool, Any]] = []

    def helper() -> None:
        try:
            outcome.append((True, context.run(func, *args, **kwargs)))
        except BaseException as error:
            outcome.append((False, error))
        finally:
            stream.stop()

    _record("helper_begin")
    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(config.ASYNC_SWITCH_INTERVAL_US * 1e-6)
    thread = threading.Thread(target=helper, name="gt4py-async-helper")
    try:
        thread.start()
        stream.execute()
        thread.join()
    finally:
        sys.setswitchinterval(switch_interval)
    _record("helper_end")
    stream._executor = None
    stream.synchronize()
    ((returned, result),) = outcome
    if not returned:
        raise result
    return result


atexit.register(write_trace)
atexit.register(synchronize)
