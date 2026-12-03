# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""In-order asynchronous execution of compiled CPU programs on a single worker thread.

The worker thread is the only thread that executes compiled programs while the queue is in
use, so the OpenMP runtime keeps one team whose master is the worker. The callables must
release the GIL while computing, otherwise nothing overlaps with the submitting thread.

Errors raised by a queued call are re-raised by the next `synchronize()`; calls queued after a
failing one are dropped.
"""

from __future__ import annotations

import atexit
import queue
import threading
from collections.abc import Callable
from typing import Any


class _Stream:
    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[tuple[Callable[..., Any], tuple[Any, ...]]] = (
            queue.SimpleQueue()
        )
        self._cond = threading.Condition()
        #: Read without the lock on the hot path; only the GIL-atomic truthiness matters there.
        self.pending = 0
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="gt4py-async-dispatch", daemon=True)
        self._thread.start()

    def submit(self, func: Callable[..., Any], *args: Any) -> None:
        with self._cond:
            self.pending += 1
        self._queue.put((func, args))

    def _run(self) -> None:
        while True:
            func, args = self._queue.get()
            try:
                if self._error is None:
                    func(*args)
            except BaseException as error:
                self._error = error
            finally:
                del func, args  # release the buffers before reporting completion
                with self._cond:
                    self.pending -= 1
                    if self.pending == 0:
                        self._cond.notify_all()

    def synchronize(self) -> None:
        with self._cond:
            self._cond.wait_for(lambda: self.pending == 0)
            error, self._error = self._error, None
        if error is not None:
            raise error


_stream: _Stream | None = None
_stream_lock = threading.Lock()


def _get_stream() -> _Stream:
    global _stream
    if _stream is None:
        with _stream_lock:
            if _stream is None:
                _stream = _Stream()
    return _stream


def submit(func: Callable[..., Any], *args: Any) -> None:
    """Queue `func(*args)`; `args` must keep every buffer the call touches alive."""
    _get_stream().submit(func, *args)


def synchronize() -> None:
    """Block until all queued calls have finished and re-raise the first error among them."""
    if _stream is not None and (_stream.pending or _stream._error is not None):
        _stream.synchronize()


atexit.register(synchronize)
