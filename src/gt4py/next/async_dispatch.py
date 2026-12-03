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
import queue
import threading
from collections.abc import Callable
from typing import Any, TypeVar


_R = TypeVar("_R")

_STOP = object()


class _Stream:
    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._cond = threading.Condition()
        #: Read without the lock on the hot path; only the GIL-atomic truthiness matters there.
        self.pending = 0
        self.error: BaseException | None = None
        self._executor: int | None = None

    def submit(self, func: Callable[..., Any], *args: Any) -> None:
        with self._cond:
            self.pending += 1
        self._queue.put((func, args))

    def execute(self) -> None:
        """Run queued calls on the current thread until `stop()` is reached."""
        self._executor = threading.get_ident()
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            func, args = item
            try:
                if self.error is None:
                    func(*args)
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
        with self._cond:
            self._cond.wait_for(lambda: self.pending == 0)
            error, self.error = self.error, None
        if error is not None:
            raise error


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

    thread = threading.Thread(target=helper, name="gt4py-async-helper")
    thread.start()
    stream.execute()
    thread.join()
    stream._executor = None
    stream.synchronize()
    ((returned, result),) = outcome
    if not returned:
        raise result
    return result


atexit.register(synchronize)
