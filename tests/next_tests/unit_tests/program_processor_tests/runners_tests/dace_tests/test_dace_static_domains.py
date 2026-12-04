# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""With `static_domains`, the domain ranges of field arguments are compile-time constants."""

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.next.program_processors.runners.dace import make_dace_backend, sdfg_args


IDim = gtx.Dimension("IDim")
KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)


@gtx.field_operator
def _combine(
    a: gtx.Field[[IDim, KDim], float],
    t: tuple[gtx.Field[[IDim, KDim], float], gtx.Field[[IDim, KDim], float]],
) -> gtx.Field[[IDim, KDim], float]:
    return a + t[0] - t[1]


@gtx.program
def combine(
    a: gtx.Field[[IDim, KDim], float],
    t: tuple[gtx.Field[[IDim, KDim], float], gtx.Field[[IDim, KDim], float]],
    out: gtx.Field[[IDim, KDim], float],
    k_start: gtx.int32,
):
    _combine(a, t, out=out, domain={IDim: (2, 7), KDim: (k_start, 4)})


_RANGE_SYMBOLS = {
    f(name, dim).name
    for name in ("a", "t_0", "t_1", "out")
    for dim in (IDim, KDim)
    for f in (sdfg_args.range_start_symbol, sdfg_args.range_stop_symbol)
}


@pytest.mark.parametrize("static_domains", [False, True])
def test_static_domains_fold_range_symbols(static_domains):
    program = combine.with_backend(make_dace_backend(gpu=False)).with_compilation_options(
        static_domains=static_domains, enable_jit=True
    )
    rng = np.random.default_rng(0)
    # two calls whose domains differ only in the origin and the K size must not share a binary
    # each domain twice: the first call of a variant constructs its arguments, later ones update them
    for origin, n_lev in [((0, 0), 4), ((0, 0), 4), ((1, 0), 4), ((1, 0), 5), ((1, 0), 4)]:
        domain = {IDim: range(origin[0], origin[0] + 8), KDim: range(origin[1], origin[1] + n_lev)}
        data = [rng.random((8, n_lev)) for _ in range(3)]
        a, t0, t1 = (gtx.as_field(domain, d) for d in data)
        out = gtx.as_field(domain, np.zeros((8, n_lev)))
        program(a, (t0, t1), out, 1, offset_provider={})
        ref = np.zeros((8, n_lev))
        i = slice(2 - origin[0], 7 - origin[0])
        ref[i, 1:4] = (data[0] + data[1] - data[2])[i, 1:4]
        np.testing.assert_allclose(out.asnumpy(), ref)

    compiled = list(program._compiled_programs.compiled_programs.values())
    assert len(compiled) == (3 if static_domains else 1)
    for c in compiled:
        range_args = _RANGE_SYMBOLS & set(c._fun.sdfg_program.sdfg.arglist())
        assert bool(range_args) != static_domains, range_args


def test_static_domains_blocked_fields():
    n, n_lev, block_size = 20, 4, 8
    program = combine.with_backend(
        make_dace_backend(gpu=False, unstructured_horizontal_has_unit_stride=True)
    ).with_compilation_options(static_domains=True, blocked_fields=True, enable_jit=True)
    rng = np.random.default_rng(0)

    def blocked(a):
        buf = np.zeros((block_size, n_lev, -(-n // block_size)), order="F")
        h = np.arange(n)
        buf[h % block_size, :, h // block_size] = a
        return gtx.as_blocked_field({IDim: n, KDim: n_lev}, buf)

    for _ in range(2):
        data = [rng.random((n, n_lev)) for _ in range(3)]
        a, t0, t1 = (blocked(d) for d in data)
        out = blocked(np.zeros((n, n_lev)))
        program(a, (t0, t1), out, 1, offset_provider={})
        ref = np.zeros((n, n_lev))
        ref[2:7, 1:4] = (data[0] + data[1] - data[2])[2:7, 1:4]
        np.testing.assert_allclose(out.asnumpy(), ref)
