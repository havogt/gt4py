# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import ctypes
import functools
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from gt4py._core import definitions as core_defs
from gt4py.next import common as gtx_common, config, utils as gtx_utils
from gt4py.next.instrumentation import metrics
from gt4py.next.otf import call_plan
from gt4py.next.program_processors.runners.dace import cuda_graphs, sdfg_callable
from gt4py.next.program_processors.runners.dace.workflow import common as gtx_wfdcommon


if TYPE_CHECKING:
    # Type-only: a top-level import would cycle with ``compilation``.
    from gt4py.next.program_processors.runners.dace.workflow.compilation import CompiledDaceProgram


class DaCeDecoratedProgram:
    """A compiled DaCe program wrapped as a GT4Py-callable ``ExecutableProgram``.

    On the first call the full SDFG argument vector is constructed via
    ``CompiledDaceProgram.construct_arguments``; subsequent calls only update
    the argument vector in place through the binding function generated for the
    program. External workspace memory (when the SDFG uses
    ``TransientMemoryMode.EXTERNAL``) is installed onto the underlying
    ``CompiledDaceProgram`` before the first call via `set_external_workspace`;
    its lifetime is owned by the caller, not by this wrapper.
    """

    def __init__(
        self,
        fun: CompiledDaceProgram,
        device_type: core_defs.DeviceType = core_defs.DeviceType.CPU,
    ) -> None:
        self._fun = fun
        self._device_type = device_type
        # Retrieve metrics level from GT4Py environment variable.
        self._collect_time = metrics.is_level_enabled(metrics.PERFORMANCE)
        self._collect_time_arg = np.array(
            [1], dtype=gtx_wfdcommon.SDFG_ARG_METRIC_COMPUTE_TIME_DTYPE.as_numpy_dtype()
        )
        # We use the callback function provided by the compiled program to update the SDFG arglist.
        self._update_sdfg_call_args = functools.partial(
            fun.update_sdfg_ctype_arglist, device_type, fun.sdfg_argtypes
        )

    def __call__(
        self,
        *args: Any,
        offset_provider: gtx_common.OffsetProvider,
        out: Any = None,
    ) -> Any:
        if out is not None:
            args = (*args, out)

        try:
            # Not the first call.
            #  We will only update the argument vector  for the normal call.
            # NOTE: If this is the first time then we will generate an exception because
            #   `fun.csdfg_args` is `None`
            # TODO(phimuell, edopao): Think about refactor the code such that the update
            #   of the argument vector is a Method of the `CompiledDaceProgram`.
            self._update_sdfg_call_args(args, self._fun.csdfg_argv, offset_provider)  # type: ignore[arg-type]  # Will error out in first call.

        except TypeError:
            # First call. Construct the initial argument vector of the `CompiledDaceProgram`.
            assert self._fun.csdfg_argv is None and self._fun.csdfg_init_argv is None
            flat_args: Sequence[Any] = gtx_utils.flatten_nested_tuple(args)
            this_call_args = sdfg_callable.get_sdfg_args(
                self._fun.sdfg_program.sdfg,
                offset_provider,
                *flat_args,
                filter_args=False,
            )
            this_call_args |= {
                gtx_wfdcommon.SDFG_ARG_METRIC_LEVEL: metrics.get_current_level(),
                gtx_wfdcommon.SDFG_ARG_METRIC_COMPUTE_TIME: self._collect_time_arg,
            }
            self._fun.construct_arguments(**this_call_args)

        # Perform the call to the SDFG.
        self._fun.fast_call()

        if self._collect_time:
            metrics.add_sample_to_current_source(
                metrics.COMPUTE_METRIC, self._collect_time_arg[0].item()
            )

    @functools.cached_property
    def _sdfg_arg_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self._fun.sdfg_program.sdfg.arglist())}

    def make_replay(
        self, patches: Sequence[call_plan.Patch]
    ) -> Callable[[tuple[Any, ...], dict[str, Any]], None] | None:
        """Snapshot the argument vector of the last call as a replay that only re-converts `patches`."""
        fun = self._fun
        if fun.csdfg_argv is None or self._collect_time:
            return None
        arg_index = self._sdfg_arg_index
        conversions = []
        for is_kw, src, name, kind in patches:
            if (i := arg_index.get(name)) is None:
                continue  # unused or demoted
            ctype = fun.sdfg_argtypes[i].dtype.as_ctypes()
            conversions.append((i, ctype, is_kw, src, kind == "zero_dim_field"))
        # The binding updates pointer arguments in place, so the vector must not share them.
        argv = [
            type(a)(a.value) if isinstance(a, ctypes._SimpleCData) else a for a in fun.csdfg_argv
        ]
        init_argv = fun.csdfg_init_argv
        fast_call = fun.sdfg_program.fast_call

        if config.CALL_PLANS_CUDA_GRAPHS and self._device_type == core_defs.DeviceType.CUDA:
            return _graph_replay(argv, init_argv, fast_call, conversions)

        def replay(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            for i, ctype, is_kw, src, zero_dim in conversions:
                value = kwargs[src] if is_kw else args[src]  # type: ignore[index]  # `src` is a str iff `is_kw`
                argv[i] = ctype(value.as_scalar() if zero_dim else value)
            fast_call(argv, init_argv, do_gpu_check=config.DEBUG)

        return replay

    def set_external_workspace(self, external_workspace: gtx_wfdcommon.ExternalWorkspace) -> None:
        """Set the external workspace for the underlying compiled program.

        This method should be called before the first call to the program.
        """
        self._fun.external_workspace = external_workspace


def _graph_replay(
    argv: list[Any], init_argv: Any, fast_call: Callable, conversions: list[tuple]
) -> Callable[[tuple[Any, ...], dict[str, Any]], None]:
    """Replay the call as a CUDA graph, captured once per set of scalar values.

    The code is compiled for the per-thread default stream (see `set_dace_config`), on which the
    graph is captured and launched. A program whose call can't be captured, e.g. because it
    synchronizes with the host, is replayed by plain calls.
    """
    from cupy.cuda import runtime

    stream = runtime.streamPerThread
    graphs: dict[tuple, int] = {}
    capturable = True

    def capture() -> int | None:
        nonlocal capturable
        runtime.streamBeginCapture(stream, runtime.streamCaptureModeRelaxed)
        try:
            fast_call(argv, init_argv, do_gpu_check=True)
        except Exception:
            capturable = False
        try:
            graph = runtime.streamEndCapture(stream)
        except runtime.CUDARuntimeError:
            capturable = False
            return None
        if not capturable:
            runtime.graphDestroy(graph)
            return None
        try:
            return runtime.graphInstantiate(graph)
        except runtime.CUDARuntimeError:
            capturable = False
            return None
        finally:
            runtime.graphDestroy(graph)

    def replay(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        for i, ctype, is_kw, src, zero_dim in conversions:
            value = kwargs[src] if is_kw else args[src]
            argv[i] = ctype(value.as_scalar() if zero_dim else value)
        if cuda_graphs.capturing():  # recorded into the enclosing graph
            fast_call(argv, init_argv, do_gpu_check=False)
            return
        values = tuple(argv[c[0]].value for c in conversions)
        if (graph := graphs.get(values)) is None:
            if capturable and len(graphs) < config.CALL_PLANS_CUDA_GRAPHS_MAX:
                graph = capture()
            if graph is None:
                fast_call(argv, init_argv, do_gpu_check=config.DEBUG)
                return
            graphs[values] = graph
        runtime.graphLaunch(graph, stream)

    weakref.finalize(replay, _destroy_graphs, graphs)
    return replay


def _destroy_graphs(graphs: dict[tuple, int]) -> None:
    from cupy.cuda import runtime

    for graph in graphs.values():
        try:
            runtime.graphExecDestroy(graph)
        except Exception:  # the CUDA context may be gone at exit
            pass
