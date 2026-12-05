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
from gt4py.next import config, errors, neighbor_sum
from gt4py.next.instrumentation import hooks
from gt4py.next.otf import runners
from gt4py.next.program_processors.runners import gtfn
from gt4py.next.program_processors.runners.dace import make_dace_backend
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations
from gt4py.next.program_processors.runners.dace.transformations import blocked_layout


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
    _check_blocked_fields(block_size, blocked, gpu)


@pytest.mark.parametrize("block_size", [4, 32])
def test_fused_block_loops(block_size, monkeypatch, request):
    monkeypatch.setenv("GT4PY_DACE_BLOCK_LOOP_FUSION", "1")
    # translate in this process, where `_merge_tiles` is patched
    monkeypatch.setattr(config, "BUILD_JOBS_MODE", config.BuildJobsMode.SERIAL)
    runners.reset_default_runner()
    request.addfinalizer(runners.reset_default_runner)
    merged = []
    merge_tiles = blocked_layout._merge_tiles
    monkeypatch.setattr(
        blocked_layout, "_merge_tiles", lambda *args: merged.append(args) or merge_tiles(*args)
    )
    _check_blocked_fields(block_size, ("vn", "w", *OUTPUTS), gpu=False)
    assert merged


@pytest.mark.parametrize("block_size", [4, 32])
def test_interchanged_block_scans(block_size, monkeypatch, request):
    monkeypatch.setenv("GT4PY_DACE_BLOCK_SCAN_INTERCHANGE", "1")
    # translate in this process, where the pass is patched
    monkeypatch.setattr(config, "BUILD_JOBS_MODE", config.BuildJobsMode.SERIAL)
    runners.reset_default_runner()
    request.addfinalizer(runners.reset_default_runner)
    counts = []
    interchange = gtx_transformations.gt_interchange_block_scans
    monkeypatch.setattr(
        gtx_transformations,
        "gt_interchange_block_scans",
        lambda sdfg: counts.append(interchange(sdfg)) or counts[-1],
    )
    _check_blocked_fields(block_size, ("vn", "w", *OUTPUTS), gpu=False)
    assert sum(counts) > 0


def _check_blocked_fields(block_size, blocked, gpu):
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


@gtx.field_operator
def _combine(
    vn: gtx.Field[[Edge, K], float],
    t: tuple[gtx.Field[[Edge, K], float], gtx.Field[[Edge, K], float]],
    length: gtx.Field[[Edge], float],
) -> gtx.Field[[Edge, K], float]:
    return vn + t[0] * length - t[1]


@gtx.program
def combine(
    vn: gtx.Field[[Edge, K], float],
    t: tuple[gtx.Field[[Edge, K], float], gtx.Field[[Edge, K], float]],
    length: gtx.Field[[Edge], float],
    out: gtx.Field[[Edge, K], float],
):
    _combine(vn, t, length, out=out)


_N, _N_LEV, _P = 40, 5, 8
_ALL_BLOCKED = {"vn": _P, "t[0]": _P, "t[1]": _P, "out": _P}
_MIXED = {"vn": np.int32(_P), "t[1]": _P, "out": None}


def _combine_program(**options):
    return combine.with_backend(
        make_dace_backend(gpu=False, unstructured_horizontal_has_unit_stride=True)
    ).with_compilation_options(**options)


def _call_combine(program, layout):
    rng = np.random.default_rng(0)
    data = {k: rng.random((_N, _N_LEV)) for k in ("vn", "t[0]", "t[1]")}
    length = rng.random(_N)

    def field(k, a):
        if layout.get(k) is None:
            return gtx.as_field([Edge, K], a)
        return gtx.as_blocked_field({Edge: _N, K: _N_LEV}, _to_blocked(a, layout[k]))

    out = field("out", np.zeros((_N, _N_LEV)))
    program(
        field("vn", data["vn"]),
        (field("t[0]", data["t[0]"]), field("t[1]", data["t[1]"])),
        gtx.as_field([Edge], length),
        out,
        offset_provider={},
    )
    np.testing.assert_allclose(
        out.asnumpy(), data["vn"] + data["t[0]"] * length[:, None] - data["t[1]"]
    )


def test_precompile_blocked_variants():
    program = _combine_program(blocked_fields=True, enable_jit=False).compile(
        offset_provider={},
        # `{"vn": None}` is the same layout as `{}`, compiled once
        field_layouts=[_ALL_BLOCKED, _MIXED, {}, {"vn": None}],
    )
    for layout in (_ALL_BLOCKED, _MIXED, {}):
        _call_combine(program, layout)
    with pytest.raises(RuntimeError, match="No program compiled"):
        _call_combine(program, {"vn": _P})


def test_precompiled_blocked_variant_matches_call():
    variants = []

    def count_variants(program_pool, key, backend, argument_descriptors, offset_provider):
        variants.append(key)

    hooks.compile_variant_hook.register(count_variants)
    try:
        program = _combine_program(blocked_fields=True, enable_jit=True).compile(
            offset_provider={}, field_layouts=_MIXED
        )
        assert len(variants) == 1
        _call_combine(program, _MIXED)
        assert len(variants) == 1
        _call_combine(program, _ALL_BLOCKED)
        assert len(variants) == 2
    finally:
        hooks.compile_variant_hook.remove(count_variants)


@pytest.mark.parametrize(
    "options, field_layouts, error, match",
    [
        ({"blocked_fields": True}, {"w": _P}, ValueError, "No field parameters"),
        ({"blocked_fields": True}, {"length": _P}, errors.DSLTypeError, "horizontal, vertical"),
        ({}, {"vn": _P}, ValueError, "blocked_fields"),
    ],
)
def test_precompile_blocked_variant_errors(options, field_layouts, error, match):
    program = _combine_program(enable_jit=False, **options)
    with pytest.raises(error, match=match):
        program.compile(offset_provider={}, field_layouts=field_layouts)
