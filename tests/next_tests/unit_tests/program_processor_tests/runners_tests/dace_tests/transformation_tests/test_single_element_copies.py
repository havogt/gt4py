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


def _make_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG(util.unique_name("single_element_copies"))
    state = sdfg.add_state(is_start_block=True)
    sdfg.add_array("a", shape=(10,), dtype=dace.float64, transient=False)
    sdfg.add_array("b", shape=(10,), dtype=dace.float64, transient=False)
    sdfg.add_array("c", shape=(10,), dtype=dace.float64, transient=False)
    sdfg.add_scalar("tmp", dtype=dace.float64, transient=True)
    sdfg.add_array("loc", shape=(1,), dtype=dace.float64, transient=True)

    me, mx = state.add_map("m", ndrange={"__i": "0:10"})
    tasklet = state.add_tasklet("double", {"__in"}, {"__out"}, "__out = 2.0 * __in")
    tmp, loc = state.add_access("tmp"), state.add_access("loc")
    state.add_memlet_path(
        state.add_access("a"), me, tasklet, dst_conn="__in", memlet=dace.Memlet("a[__i]")
    )
    state.add_edge(tasklet, "__out", tmp, None, dace.Memlet("tmp[0]"))
    # through the map exit
    state.add_memlet_path(
        tmp, mx, state.add_access("b"), memlet=dace.Memlet(data="b", subset="__i", other_subset="0")
    )
    # between two access nodes, then through the map exit
    state.add_edge(tmp, None, loc, None, dace.Memlet("loc[0]"))
    state.add_memlet_path(
        loc, mx, state.add_access("c"), memlet=dace.Memlet(data="c", subset="__i", other_subset="0")
    )
    sdfg.validate()
    return sdfg


def _copies(sdfg: dace.SDFG) -> int:
    return sum(
        isinstance(e.src, dace_nodes.AccessNode)
        and isinstance(e.dst, (dace_nodes.AccessNode, dace_nodes.MapExit))
        for state in sdfg.states()
        for e in state.edges()
    )


def _code(sdfg: dace.SDFG) -> str:
    return "\n".join(c.clean_code for c in sdfg.generate_code())


def test_single_element_copies_to_tasklets():
    # as in gt4py's dace configuration: dace itself would otherwise lift the copies
    with dace.config.temporary_config():
        dace.Config.set("compiler.cpu.explicit_copy", value=False)
        sdfg = _make_sdfg()
        assert "CopyND" in _code(sdfg)
        assert _copies(sdfg) == 3

        assert gtx_transformations.gt_single_element_copies_to_tasklets(sdfg) == 3
        sdfg.validate()
        assert _copies(sdfg) == 0
        assert "CopyND" not in _code(sdfg)

        a = np.arange(10, dtype=np.float64)
        b, c = np.zeros(10), np.zeros(10)
        sdfg(a=a, b=b, c=c)
    assert np.array_equal(b, 2.0 * a)
    assert np.array_equal(c, 2.0 * a)
