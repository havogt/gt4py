# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import threading

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import async_dispatch, config, float64

from next_tests.integration_tests.cases_utils import IDim


def _backend(name: str):
    if name == "dace_cpu":
        dace_runners = pytest.importorskip("gt4py.next.program_processors.runners.dace")
        return dace_runners.run_dace_cpu
    return gtx.gtfn_cpu


@pytest.fixture
def async_enabled(monkeypatch):
    monkeypatch.setattr(config, "ASYNC_CPU_DISPATCH", True)
    yield
    async_dispatch.synchronize()


@pytest.mark.parametrize("backend_name", ["gtfn_cpu", "dace_cpu"])
def test_calls_are_deferred_and_ordered(async_enabled, backend_name):
    @gtx.field_operator
    def plus_one(a: gtx.Field[[IDim], float64]) -> gtx.Field[[IDim], float64]:
        return a + 1.0

    @gtx.program(backend=_backend(backend_name))
    def step(a: gtx.Field[[IDim], float64], out: gtx.Field[[IDim], float64]):
        plus_one(a, out=out)

    size = 1000
    a = gtx.zeros({IDim: size}, dtype=float64)
    b = gtx.zeros({IDim: size}, dtype=float64)
    step(a, b)  # compile and load outside the deferred region
    async_dispatch.synchronize()

    a_buffer, b_buffer = a.ndarray, b.ndarray
    release = threading.Event()
    async_dispatch.submit(release.wait)
    n_steps = 21
    try:
        for _ in range(n_steps):
            step(a, b)
            a, b = b, a

        # Nothing ran yet: the worker is blocked, and enqueueing never synchronized.
        assert async_dispatch._worker_stream.pending == n_steps + 1
        assert np.all(a_buffer == 0.0)
        assert np.all(b_buffer == 1.0)
    finally:
        release.set()

    np.testing.assert_array_equal(a.asnumpy(), np.full(size, float(n_steps)))
    assert async_dispatch._worker_stream.pending == 0


def test_error_is_raised_at_synchronize():
    def fail():
        raise ValueError("queued failure")

    ran_after_failure = []
    async_dispatch.submit(fail)
    async_dispatch.submit(ran_after_failure.append, 1)
    with pytest.raises(ValueError, match="queued failure"):
        async_dispatch.synchronize()
    assert ran_after_failure == []
    async_dispatch.synchronize()  # the error is reported once


@pytest.mark.parametrize("backend_name", ["gtfn_cpu", "dace_cpu"])
def test_run_on_helper_thread(async_enabled, backend_name):
    @gtx.field_operator
    def plus_one(a: gtx.Field[[IDim], float64]) -> gtx.Field[[IDim], float64]:
        return a + 1.0

    @gtx.program(backend=_backend(backend_name))
    def step(a: gtx.Field[[IDim], float64], out: gtx.Field[[IDim], float64]):
        plus_one(a, out=out)

    caller = threading.current_thread()
    executor_threads = []
    python_threads = []

    def granule(a, b, n_steps):
        python_threads.append(threading.current_thread())
        for _ in range(n_steps):
            async_dispatch.submit(lambda: executor_threads.append(threading.current_thread()))
            step(a, b)
            a, b = b, a
        return a

    size = 1000
    a = gtx.zeros({IDim: size}, dtype=float64)
    b = gtx.zeros({IDim: size}, dtype=float64)
    n_steps = 7
    result = async_dispatch.run_on_helper_thread(granule, a, b, n_steps)

    assert python_threads[0] is not caller
    assert len(executor_threads) == n_steps
    assert all(t is caller for t in executor_threads)
    assert async_dispatch._worker_stream is None or async_dispatch._worker_stream.pending == 0
    np.testing.assert_array_equal(result.asnumpy(), np.full(size, float(n_steps)))


def test_run_on_helper_thread_propagates_errors():
    def granule():
        async_dispatch.submit(lambda: None)
        raise KeyError("granule failure")

    with pytest.raises(KeyError, match="granule failure"):
        async_dispatch.run_on_helper_thread(granule)

    def failing_call():
        raise ValueError("queued failure")

    with pytest.raises(ValueError, match="queued failure"):
        async_dispatch.run_on_helper_thread(async_dispatch.submit, failing_call)


def test_queued_call_may_touch_field_data():
    field = gtx.zeros({IDim: 3}, dtype=float64)
    seen = []
    async_dispatch.submit(lambda: seen.append(field.asnumpy().sum()))
    async_dispatch.synchronize()

    def granule():
        async_dispatch.submit(lambda: seen.append(field.ndarray.sum()))

    async_dispatch.run_on_helper_thread(granule)
    assert seen == [0.0, 0.0]
