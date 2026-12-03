# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Blocked (nproma) field arguments on dace_cpu, verified against the same program on ordinary fields."""

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.next import neighbor_sum
from gt4py.next.program_processors.runners import gtfn
from gt4py.next.program_processors.runners.dace import make_dace_backend


Cell = gtx.Dimension("Cell")
Edge = gtx.Dimension("Edge")
K = gtx.Dimension("K", kind=gtx.DimensionKind.VERTICAL)
C2EDim = gtx.Dimension("C2E", kind=gtx.DimensionKind.LOCAL)
E2CDim = gtx.Dimension("E2C", kind=gtx.DimensionKind.LOCAL)
C2E = gtx.FieldOffset("C2E", source=Edge, target=(Cell, C2EDim))
E2C = gtx.FieldOffset("E2C", source=Cell, target=(Edge, E2CDim))


@gtx.field_operator
def _cell_part(
    vn: gtx.Field[[Edge, K], float],
    geofac: gtx.Field[[Cell, C2EDim], float],
    w: gtx.Field[[Cell, K], float],
    area: gtx.Field[[Cell], float],
) -> gtx.Field[[Cell, K], float]:
    div = neighbor_sum(vn(C2E) * geofac, axis=C2EDim)
    return div * area + (w(K + 1) - w)


@gtx.field_operator
def _edge_part(
    vn: gtx.Field[[Edge, K], float], c: gtx.Field[[Cell, K], float]
) -> gtx.Field[[Edge, K], float]:
    return vn + 0.5 * (c(E2C[1]) - c(E2C[0]))


@gtx.scan_operator(axis=K, forward=True, init=0.0)
def _acc(state: float, x: float) -> float:
    return 0.5 * state + x


@gtx.field_operator
def _scan_part(
    c: gtx.Field[[Cell, K], float], w: gtx.Field[[Cell, K], float]
) -> gtx.Field[[Cell, K], float]:
    return _acc(c + w(K - 1))


@gtx.field_operator
def _copy(a: gtx.Field[[Edge, K], float]) -> gtx.Field[[Edge, K], float]:
    return a


@gtx.program
def testee(
    vn: gtx.Field[[Edge, K], float],
    geofac: gtx.Field[[Cell, C2EDim], float],
    w: gtx.Field[[Cell, K], float],
    area: gtx.Field[[Cell], float],
    c_out: gtx.Field[[Cell, K], float],
    vn_out: gtx.Field[[Edge, K], float],
    s_out: gtx.Field[[Cell, K], float],
    vn_copy: gtx.Field[[Edge, K], float],
    c_start: gtx.int32,
    c_end: gtx.int32,
    e_start: gtx.int32,
    e_end: gtx.int32,
    nlev: gtx.int32,
):
    _cell_part(vn, geofac, w, area, out=c_out, domain={Cell: (c_start, c_end), K: (0, nlev - 1)})
    _edge_part(vn, c_out, out=vn_out, domain={Edge: (e_start, e_end), K: (0, nlev - 1)})
    _scan_part(c_out, w, out=s_out, domain={Cell: (c_start, c_end), K: (1, nlev - 1)})
    _copy(vn, out=vn_copy, domain={Edge: (e_start, e_end), K: (0, nlev)})


DIMS = {
    "vn": [Edge, K],
    "geofac": [Cell, C2EDim],
    "w": [Cell, K],
    "area": [Cell],
    "c_out": [Cell, K],
    "vn_out": [Edge, K],
    "s_out": [Cell, K],
    "vn_copy": [Edge, K],
}
OUTPUTS = ("c_out", "vn_out", "s_out", "vn_copy")


def _to_blocked(a: np.ndarray, block_size: int) -> np.ndarray:
    n, nlev = a.shape
    buf = np.full((block_size, nlev, -(-n // block_size)), np.nan, order="F")
    h = np.arange(n)
    buf[h % block_size, :, h // block_size] = a
    return buf


@pytest.fixture(
    params=[False, pytest.param(True, marks=pytest.mark.requires_gpu)], ids=["CPU", "GPU"]
)
def gpu(request):
    return request.param


def _xp(gpu: bool):
    if gpu:
        import cupy as cp

        return cp
    return np


@pytest.mark.parametrize("block_size", [1, 8, 32])
@pytest.mark.parametrize(
    "blocked", [("vn", "w", *OUTPUTS), ("vn", "s_out"), ("w", "c_out", "vn_out", "vn_copy")]
)
def test_blocked_fields(block_size, blocked, gpu):
    n_cells, n_lev = 100, 7
    n_edges = 3 * n_cells // 2
    rng = np.random.default_rng(0)
    c2e = rng.integers(0, n_edges, size=(n_cells, 3), dtype=np.int32)
    e2c = rng.integers(0, n_cells, size=(n_edges, 2), dtype=np.int32)
    xp = _xp(gpu)
    offset_provider = {
        "C2E": gtx.as_connectivity([Cell, C2EDim], Edge, xp.asarray(c2e)),
        "E2C": gtx.as_connectivity([Edge, E2CDim], Cell, xp.asarray(e2c)),
    }
    sizes = {Cell: n_cells, Edge: n_edges, K: n_lev, C2EDim: 3}
    data = {k: rng.random(tuple(sizes[d] for d in dims)) for k, dims in DIMS.items()}
    scalars = (3, n_cells - 5, 7, n_edges - 2, n_lev)

    program = testee.with_backend(
        make_dace_backend(gpu=gpu, unstructured_horizontal_has_unit_stride=True)
    ).with_compilation_options(blocked_fields=True, enable_jit=True)

    reference = {k: gtx.as_field(DIMS[k], xp.asarray(v)) for k, v in data.items()}
    program(*reference.values(), *scalars, offset_provider=offset_provider)

    args = {
        k: gtx.as_blocked_field(
            {DIMS[k][0]: v.shape[0], K: n_lev},
            xp.asfortranarray(xp.asarray(_to_blocked(v, block_size))),
        )
        if k in blocked
        else gtx.as_field(DIMS[k], xp.asarray(v))
        for k, v in data.items()
    }
    for _ in range(2):  # the first call constructs the SDFG arguments, the second uses fast-call
        program(*args.values(), *scalars, offset_provider=offset_provider)
        for k in OUTPUTS:
            np.testing.assert_allclose(
                args[k].asnumpy(), reference[k].asnumpy(), rtol=1e-14, atol=1e-14
            )

    for k in set(blocked) & set(OUTPUTS):
        buf = args[k].ndarray.get() if gpu else args[k].ndarray
        padding = buf.transpose(2, 0, 1).reshape(-1, n_lev)[data[k].shape[0] :]
        assert np.all(np.isnan(padding))


def test_as_blocked_field():
    buf = np.asfortranarray(np.arange(4 * 3 * 2, dtype=float).reshape(4, 3, 2))
    field = gtx.as_blocked_field({Cell: 7, K: 3}, buf)
    assert field.domain == gtx.domain({Cell: 7, K: 3})
    assert field.ndarray is buf
    expected = np.stack([buf[h % 4, :, h // 4] for h in range(7)])
    np.testing.assert_array_equal(field.asnumpy(), expected)

    with pytest.raises(ValueError):
        gtx.as_blocked_field({Cell: 9, K: 3}, buf)
    with pytest.raises(NotImplementedError):
        field + field


def test_gtfn_rejects_blocked_fields():
    @gtx.field_operator
    def _identity(a: gtx.Field[[Cell, K], float]) -> gtx.Field[[Cell, K], float]:
        return a

    @gtx.program
    def identity(a: gtx.Field[[Cell, K], float], b: gtx.Field[[Cell, K], float]):
        _identity(a, out=b)

    buf = np.zeros((4, 3, 2), order="F")
    a = gtx.as_blocked_field({Cell: 8, K: 3}, buf)
    b = gtx.as_blocked_field({Cell: 8, K: 3}, buf.copy(order="F"))
    program = identity.with_backend(gtfn.run_gtfn).with_compilation_options(
        blocked_fields=True, enable_jit=True
    )
    with pytest.raises(NotImplementedError):
        program(a, b, offset_provider={})


@gtx.field_operator
def _increment(
    vn: gtx.Field[[Edge, K], float], incr: gtx.Field[[Edge, K], float], active: bool
) -> gtx.Field[[Edge, K], float]:
    return vn + incr if active else vn


@gtx.program
def increment(
    vn: gtx.Field[[Edge, K], float],
    incr: gtx.Field[[Edge, K], float],
    out: gtx.Field[[Edge, K], float],
    active: bool,
):
    _increment(vn, incr, active, out=out)


def test_blocked_fields_per_call_and_unused():
    """The layout of a parameter may change between calls, also where a static argument makes it unused."""
    n, n_lev, block_size = 40, 5, 8
    rng = np.random.default_rng(0)
    vn, incr = rng.random((n, n_lev)), rng.random((n, n_lev))
    program = (
        increment.with_backend(
            make_dace_backend(gpu=False, unstructured_horizontal_has_unit_stride=True)
        )
        .with_compilation_options(blocked_fields=True, enable_jit=True)
        .compile(active=[False, True], offset_provider={})
    )

    def blocked(a):
        return gtx.as_blocked_field({Edge: n, K: n_lev}, _to_blocked(a, block_size))

    for incr_blocked, active in [
        (False, True),
        (True, True),
        (True, False),
        (True, False),
        (False, True),
        (True, True),
    ]:
        out = blocked(np.zeros((n, n_lev)))
        incr_field = blocked(incr) if incr_blocked else gtx.as_field([Edge, K], incr.copy())
        program(blocked(vn), incr_field, out, active, offset_provider={})
        np.testing.assert_allclose(out.asnumpy(), vn + incr if active else vn)


def test_precompile_blocked_variant():
    n, n_lev, block_size = 40, 5, 8
    rng = np.random.default_rng(0)
    vn, incr = rng.random((n, n_lev)), rng.random((n, n_lev))
    program = (
        increment.with_backend(
            make_dace_backend(gpu=False, unstructured_horizontal_has_unit_stride=True)
        )
        .with_compilation_options(blocked_fields=True, enable_jit=False)
        .compile(
            active=[True],
            offset_provider={},
            field_block_sizes={"vn": block_size, "incr": block_size, "out": block_size},
        )
    )

    def blocked(a):
        return gtx.as_blocked_field({Edge: n, K: n_lev}, _to_blocked(a, block_size))

    out = blocked(np.zeros((n, n_lev)))
    program(blocked(vn), blocked(incr), out, True, offset_provider={})
    np.testing.assert_allclose(out.asnumpy(), vn + incr)

    with pytest.raises(RuntimeError, match="No program compiled"):
        program(blocked(vn), gtx.as_field([Edge, K], incr), out, True, offset_provider={})
