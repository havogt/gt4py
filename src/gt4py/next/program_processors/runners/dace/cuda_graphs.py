# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Capture a sequence of dace GPU program calls as one CUDA graph."""

from __future__ import annotations

import threading
import types
import weakref
from typing import Any

from gt4py.next import config


_state = threading.local()


def capturing() -> bool:
    return getattr(_state, "capturing", False)


class GraphCapture:
    """Record the GPU work of the program calls made inside `with` as one CUDA graph.

    The calls inside the block only record their work; nothing runs on the GPU until `launch()`.
    Every `launch()` replays the recorded work with the arguments of the recorded calls: the same
    buffers, connectivities and scalar values. The block must only call gt4py programs of the dace
    GPU backend compiled with `config.CALL_PLANS_CUDA_GRAPHS`, and nothing that synchronizes with
    the host or uses another stream. A 0-d field argument on the GPU is read on the host at each
    call, so a program taking one can't be recorded.

    Example:
        graph = GraphCapture()
        with graph:
            program_a(x, y, offset_provider=offset_provider)
            program_b(y, z, offset_provider=offset_provider)
        graph.launch()  # also needed after the first recording
    """

    def __init__(self) -> None:
        self._exec: int | None = None

    def __enter__(self) -> GraphCapture:
        from cupy.cuda import runtime

        if not config.CALL_PLANS_CUDA_GRAPHS:
            raise RuntimeError("Graph capture needs 'config.CALL_PLANS_CUDA_GRAPHS'.")
        if capturing():
            raise RuntimeError("Graph captures can't be nested.")
        runtime.streamBeginCapture(runtime.streamPerThread, runtime.streamCaptureModeRelaxed)
        _state.capturing = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        from cupy.cuda import runtime

        _state.capturing = False
        try:
            graph = runtime.streamEndCapture(runtime.streamPerThread)
        except runtime.CUDARuntimeError:
            if exc_type is None:
                raise
            return  # the error that invalidated the capture propagates
        try:
            if exc_type is None:
                if self._exec is not None:
                    runtime.graphExecDestroy(self._exec)
                self._exec = runtime.graphInstantiate(graph)
                weakref.finalize(self, _destroy, self._exec)
        finally:
            runtime.graphDestroy(graph)

    def launch(self) -> None:
        from cupy.cuda import runtime

        if self._exec is None:
            raise RuntimeError("Nothing was captured.")
        runtime.graphLaunch(self._exec, runtime.streamPerThread)


def _destroy(graph_exec: Any) -> None:
    from cupy.cuda import runtime

    try:
        runtime.graphExecDestroy(graph_exec)
    except Exception:  # the CUDA context may be gone at exit
        pass
