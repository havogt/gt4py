# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import gc
import weakref

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.next import astype, common, config, errors
from gt4py.next.instrumentation import hooks, metrics
from gt4py.next.otf import call_plan
from gt4py.next.program_processors.runners.dace import run_dace_cpu


IDim = gtx.Dimension("IDim")
Vertex = gtx.Dimension("Vertex")
Edge = gtx.Dimension("Edge")
E2VDim = gtx.Dimension("E2V", kind=gtx.DimensionKind.LOCAL)
E2V = gtx.FieldOffset("E2V", source=Vertex, target=(Edge, E2VDim))

SIZE = 7


@gtx.field_operator
def _axpy(
    a: gtx.Field[[IDim], gtx.float64], s: gtx.float64, z: gtx.Field[[], gtx.float64]
) -> gtx.Field[[IDim], gtx.float64]:
    return a * s + z


@gtx.program
def axpy(
    a: gtx.Field[[IDim], gtx.float64],
    s: gtx.float64,
    z: gtx.Field[[], gtx.float64],
    out: gtx.Field[[IDim], gtx.float64],
):
    _axpy(a, s, z, out=out)


@gtx.field_operator
def _scale(a: gtx.Field[[IDim], gtx.float64], n: gtx.int32) -> gtx.Field[[IDim], gtx.float64]:
    return a * astype(n, gtx.float64)


@gtx.program
def scale(a: gtx.Field[[IDim], gtx.float64], n: gtx.int32, out: gtx.Field[[IDim], gtx.float64]):
    _scale(a, n, out=out)


@gtx.field_operator
def _tuple_sum(
    t: tuple[gtx.Field[[IDim], gtx.float64], gtx.Field[[IDim], gtx.float64]],
) -> gtx.Field[[IDim], gtx.float64]:
    return t[0] + t[1]


@gtx.program
def tuple_sum(
    t: tuple[gtx.Field[[IDim], gtx.float64], gtx.Field[[IDim], gtx.float64]],
    out: gtx.Field[[IDim], gtx.float64],
):
    _tuple_sum(t, out=out)


@gtx.field_operator
def _e2v_sum(v: gtx.Field[[Vertex], gtx.float64]) -> gtx.Field[[Edge], gtx.float64]:
    return v(E2V[0]) + v(E2V[1])


@gtx.program
def e2v_sum(v: gtx.Field[[Vertex], gtx.float64], out: gtx.Field[[Edge], gtx.float64]):
    _e2v_sum(v, out=out)


@pytest.fixture
def stats(monkeypatch):
    monkeypatch.setattr(config, "CALL_PLANS", True)
    stats = dict.fromkeys(call_plan.stats, 0)
    monkeypatch.setattr(call_plan, "stats", stats)
    return stats


@pytest.fixture
def testee(stats):
    return axpy.with_backend(run_dace_cpu)


def field(values):
    return gtx.as_field([IDim], np.asarray(values, dtype=np.float64))


def zero_dim(value):
    return gtx.as_field([], np.array(value, dtype=np.float64))


def call_axpy(testee, a, s, z, out):
    testee(a, s, z, out, offset_provider={})
    np.testing.assert_array_equal(out.asnumpy(), a.asnumpy() * s + z.as_scalar())


def test_hit_and_scalar_changes(testee, stats):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    assert stats["plans"] == 1
    call_axpy(testee, a, 3.0, zero_dim(5.0), out)
    call_axpy(testee, a, -1.0, zero_dim(0.5), out)
    assert stats["hits"] == 2
    assert stats["plans"] == 1


def test_buffer_written_between_calls(testee, stats):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    a.ndarray[:] = 10.0
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    assert stats["hits"] == 1


def test_fresh_buffers(testee, stats):
    call_axpy(testee, field(np.arange(SIZE)), 2.0, zero_dim(1.0), field(np.zeros(SIZE)))
    a, out = field(np.arange(SIZE) + 3), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    assert stats["hits"] == 0
    assert stats["plans"] == 2
    call_axpy(testee, a, 4.0, zero_dim(2.0), out)
    assert stats["hits"] == 1


def test_new_wrapper_around_same_buffer(testee, stats):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    a2, out2 = (common._field(f.ndarray, domain=f.domain) for f in (a, out))
    call_axpy(testee, a2, 3.0, zero_dim(1.0), out2)
    assert stats["hits"] == 1


def test_static_scalar_variants(stats):
    testee = scale.with_backend(run_dace_cpu).with_static_params("n")
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    for n in (2, 3, 2, 3):
        testee(a, gtx.int32(n), out, offset_provider={})
        np.testing.assert_array_equal(out.asnumpy(), a.asnumpy() * n)
    assert stats["plans"] == 2
    assert stats["hits"] == 2


def test_offset_provider_updated_in_place(stats):
    testee = e2v_sum.with_backend(run_dace_cpu)
    v = gtx.as_field([Vertex], np.arange(4, dtype=np.float64) * 10)
    out = gtx.as_field([Edge], np.zeros(3))

    def e2v(table):
        return gtx.as_connectivity(
            [Edge, E2VDim], codomain=Vertex, data=np.asarray(table, dtype=gtx.IndexType)
        )

    def call_and_check(table):
        testee(v, out, offset_provider=offset_provider)
        np.testing.assert_array_equal(out.asnumpy(), v.asnumpy()[np.asarray(table)].sum(axis=1))

    table1, table2 = [[0, 1], [1, 2], [2, 3]], [[3, 3], [0, 0], [1, 3]]
    offset_provider = {"E2V": e2v(table1)}
    call_and_check(table1)
    call_and_check(table1)
    assert stats["hits"] == 1
    offset_provider["E2V"] = e2v(table2)
    call_and_check(table2)
    call_and_check(table2)
    assert stats["hits"] == 2


def test_disabled_by_metrics(testee, stats, monkeypatch):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    monkeypatch.setattr(metrics, "is_any_level_enabled", lambda: True)
    call_axpy(testee, a, 3.0, zero_dim(1.0), out)
    assert stats["hits"] == 0


def test_disabled_by_hooks(testee, stats):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    calls = []

    @contextlib.contextmanager
    def hook(program, args, offset_provider, enable_jit, kwargs):
        calls.append(program)
        yield

    hooks.program_call_context.register(hook, name="call_plans_test")
    try:
        call_axpy(testee, a, 3.0, zero_dim(1.0), out)
    finally:
        hooks.program_call_context.remove("call_plans_test")
    assert stats["hits"] == 0
    assert calls
    call_axpy(testee, a, 4.0, zero_dim(1.0), out)
    assert stats["hits"] == 1


def test_disabled_after_misses(testee, stats, monkeypatch):
    monkeypatch.setattr(config, "CALL_PLANS_MAX", 1)
    for i in range(5):
        call_axpy(testee, field(np.arange(SIZE) + i), 2.0, zero_dim(1.0), field(np.zeros(SIZE)))
    assert testee._compiled_programs.call_plans.disabled
    assert stats["plans"] == 4
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    assert stats["hits"] == 0


def test_kwargs(testee, stats):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    for s, z in ((2.0, 1.0), (3.0, 4.0)):
        testee(a, s=s, z=zero_dim(z), out=out, offset_provider={})
        np.testing.assert_array_equal(out.asnumpy(), a.asnumpy() * s + z)
    assert stats["hits"] == 1


def test_tuple_argument(stats):
    testee = tuple_sum.with_backend(run_dace_cpu)
    a, b, out = field(np.arange(SIZE)), field(np.ones(SIZE)), field(np.zeros(SIZE))
    testee((a, b), out, offset_provider={})
    b.ndarray[:] = 5.0
    testee((a, b), out, offset_provider={})
    np.testing.assert_array_equal(out.asnumpy(), a.asnumpy() + 5.0)
    assert stats["hits"] == 1
    c = field(np.full(SIZE, 7.0))
    testee((a, c), out, offset_provider={})
    np.testing.assert_array_equal(out.asnumpy(), a.asnumpy() + 7.0)
    assert stats["hits"] == 1


@pytest.mark.skipif(not __debug__, reason="arguments are validated only in debug mode")
def test_scalar_of_other_type_is_validated(testee, stats):
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    with pytest.raises(errors.DSLError):
        testee(a, 3, zero_dim(1.0), out, offset_provider={})
    assert stats["hits"] == 0


def test_plan_holds_no_arguments(testee, stats):
    # dace keeps the buffers of the call that constructs the argument vector
    call_axpy(testee, field(np.arange(SIZE)), 2.0, zero_dim(1.0), field(np.zeros(SIZE)))
    a, out = field(np.arange(SIZE)), field(np.zeros(SIZE))
    call_axpy(testee, a, 2.0, zero_dim(1.0), out)
    assert len(testee._compiled_programs.call_plans.plans) == 1
    buffer = weakref.ref(a.ndarray)
    del a
    gc.collect()
    assert buffer() is None
    assert not testee._compiled_programs.call_plans.plans


def _graph_counts(program):
    counts = []
    for replay, _ in program._compiled_programs.call_plans.plans.values():
        cells = zip(replay.__code__.co_freevars, replay.__closure__ or ())
        counts.append(next((len(c.cell_contents) for n, c in cells if n == "graphs"), None))
    return counts


@pytest.mark.requires_gpu
def test_cuda_graphs(stats, monkeypatch):
    cp = pytest.importorskip("cupy")
    from gt4py.next.program_processors.runners.dace import run_dace_gpu

    monkeypatch.setattr(config, "CALL_PLANS_CUDA_GRAPHS", True)
    monkeypatch.setattr(config, "CALL_PLANS_CUDA_GRAPHS_MAX", 2)
    testee = axpy.with_backend(run_dace_gpu)
    a = gtx.as_field([IDim], cp.arange(SIZE, dtype=np.float64))
    out = gtx.as_field([IDim], cp.zeros(SIZE))
    for s, z in ((2.0, 1.0), (3.0, 1.0), (2.0, 4.0), (5.0, 1.0), (2.0, 1.0)):
        testee(a, s, gtx.as_field([], cp.array(z)), out, offset_provider={})
        np.testing.assert_array_equal(out.asnumpy(), a.asnumpy() * s + z)
    a.ndarray[:] = 10.0
    testee(a, 2.0, gtx.as_field([], cp.array(1.0)), out, offset_provider={})
    np.testing.assert_array_equal(out.asnumpy(), 21.0)
    assert stats["hits"] == 5
    assert _graph_counts(testee) == [2]


@pytest.mark.requires_gpu
def test_graph_capture_of_a_call_sequence(stats, monkeypatch):
    cp = pytest.importorskip("cupy")
    from gt4py.next.program_processors.runners.dace import run_dace_gpu
    from gt4py.next.program_processors.runners.dace.cuda_graphs import GraphCapture

    monkeypatch.setattr(config, "CALL_PLANS_CUDA_GRAPHS", True)
    testee = tuple_sum.with_backend(run_dace_gpu)
    a = gtx.as_field([IDim], cp.arange(SIZE, dtype=np.float64))
    b, c = (gtx.as_field([IDim], cp.zeros(SIZE)) for _ in range(2))

    def sequence():
        testee((a, a), b, offset_provider={})
        testee((b, a), c, offset_provider={})

    sequence()  # the first call of a signature builds its plan
    c.ndarray[:] = 0.0
    graph = GraphCapture()
    with graph:
        sequence()
    np.testing.assert_array_equal(c.asnumpy(), 0.0)  # recorded, not run
    graph.launch()
    np.testing.assert_array_equal(c.asnumpy(), np.arange(SIZE) * 3)
    a.ndarray[:] = 1.0
    graph.launch()
    np.testing.assert_array_equal(c.asnumpy(), 3.0)
    with pytest.raises(RuntimeError, match="nested"):
        with graph:
            with GraphCapture():
                pass
