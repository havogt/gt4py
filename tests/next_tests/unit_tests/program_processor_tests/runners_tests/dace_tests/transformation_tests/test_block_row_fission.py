# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

dace = pytest.importorskip("dace")

from dace.sdfg import nodes as dace_nodes

from gt4py.next.program_processors.runners.dace import (
    transformations as gtx_transformations,
)

from . import util


def _make_sdfg(shared: bool, seven: bool = True) -> dace.SDFG:
    """A block loop over `i` whose inner `(k, i)` map writes `b = 2a`, `c = 3a` and `d = 7`.

    With `shared`, `b` and `c` come from one intermediate. `d` reads no input, and is only
    written with `seven`.
    """
    sdfg = dace.SDFG(util.unique_name("block_row_fission"))
    state = sdfg.add_state(is_start_block=True)
    names = "abcd" if seven else "abc"
    for name in names:
        sdfg.add_array(name, shape=(64, 5), dtype=dace.float64, transient=False)
    sdfg.add_scalar("tmp", dtype=dace.float64, transient=True)

    a, b, c = (state.add_access(name) for name in "abc")
    bme, bmx = state.add_map("blk", ndrange={"__blk_i": "0:64:32"})
    me, mx = state.add_map("inner", ndrange={"k": "0:5", "i": "__blk_i:__blk_i+32"})
    if shared:
        t0 = state.add_tasklet("t0", {"__in"}, {"__out"}, "__out = __in")
        tmp = state.add_access("tmp")
        state.add_memlet_path(a, bme, me, t0, dst_conn="__in", memlet=dace.Memlet("a[i, k]"))
        state.add_edge(t0, "__out", tmp, None, dace.Memlet("tmp[0]"))
        sources = [(tmp, None, "tmp[0]")] * 2
    else:
        sources = [(a, me, "a[i, k]")] * 2
    for (src, through, subset), out, factor in zip(sources, (b, c), (2.0, 3.0)):
        t = state.add_tasklet(
            f"times_{factor:.0f}", {"__in"}, {"__out"}, f"__out = {factor} * __in"
        )
        if through is None:
            state.add_edge(src, None, t, "__in", dace.Memlet(subset))
        else:
            state.add_memlet_path(src, bme, through, t, dst_conn="__in", memlet=dace.Memlet(subset))
        state.add_memlet_path(
            t, mx, bmx, out, src_conn="__out", memlet=dace.Memlet(f"{out.data}[i, k]")
        )
    if seven:
        t = state.add_tasklet("seven", {}, {"__out"}, "__out = 7.0")
        state.add_nedge(bme, me, dace.Memlet())
        state.add_nedge(me, t, dace.Memlet())
        d = state.add_access("d")
        state.add_memlet_path(t, mx, bmx, d, src_conn="__out", memlet=dace.Memlet("d[i, k]"))
    sdfg.validate()
    return sdfg


def _inner_maps(sdfg: dace.SDFG) -> list[dace_nodes.Map]:
    (state,) = sdfg.states()
    return [
        n.map
        for n in state.nodes()
        if isinstance(n, dace_nodes.MapEntry) and not n.map.params[0].startswith("__blk")
    ]


@pytest.mark.parametrize("per_level", [False, True])
def test_split_block_rows_by_output(per_level: bool):
    sdfg = _make_sdfg(shared=False)
    assert gtx_transformations.gt_split_block_rows_by_output(sdfg, per_level=per_level) == 2
    sdfg.validate()
    params = sorted(tuple(m.params) for m in _inner_maps(sdfg))
    if per_level:
        assert params == [("i",), ("i",), ("i",), ("k",)]
    else:
        assert params == [("k", "i"), ("k", "i"), ("k", "i")]

    a = np.random.rand(64, 5)
    b, c, d = np.zeros_like(a), np.zeros_like(a), np.zeros_like(a)
    sdfg(a=a, b=b, c=c, d=d)
    assert np.array_equal(b, 2.0 * a)
    assert np.array_equal(c, 3.0 * a)
    assert np.array_equal(d, np.full_like(a, 7.0))


@pytest.mark.parametrize("cut_shared", [False, True])
def test_split_block_rows_keeps_shared_dataflow(cut_shared: bool):
    sdfg = _make_sdfg(shared=True)
    assert (
        gtx_transformations.gt_split_block_rows_by_output(
            sdfg, per_level=False, cut_shared=cut_shared
        )
        == 1
    )
    assert len(_inner_maps(sdfg)) == 2
    assert "tmp_row" not in sdfg.arrays


@pytest.mark.parametrize("per_level", [False, True])
def test_split_block_rows_cuts_shared_scalar(per_level: bool):
    sdfg = _make_sdfg(shared=True, seven=False)
    assert (
        gtx_transformations.gt_split_block_rows_by_output(
            sdfg, per_level=per_level, cut_shared=True
        )
        == 2
    )
    sdfg.validate()
    params = sorted(tuple(m.params) for m in _inner_maps(sdfg))
    if per_level:
        assert params == [("i",)] * 3 + [("k",)]
        assert sdfg.arrays["tmp_row"].shape == (32,)
    else:
        assert params == [("k", "i")] * 3
        assert sdfg.arrays["tmp_row"].shape == (5, 32)

    a = np.random.rand(64, 5)
    b, c = np.zeros_like(a), np.zeros_like(a)
    # as in gt4py's dace configuration, which emits access node copies as such
    with dace.config.temporary_config():
        dace.Config.set("compiler.cpu.explicit_copy", value=False)
        sdfg(a=a, b=b, c=c)
    assert np.array_equal(b, 2.0 * a)
    assert np.array_equal(c, 3.0 * a)
