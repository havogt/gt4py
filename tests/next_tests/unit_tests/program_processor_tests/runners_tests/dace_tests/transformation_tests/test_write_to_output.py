# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import dataclasses
from collections.abc import Callable

import dace
import numpy as np
import pytest
from dace.sdfg import nodes as dace_nodes, state as dace_state

from gt4py.next.program_processors.runners.dace import (
    library_nodes,
    transformations as gtx_transformations,
)

from . import test_halo_exchange_in_place as in_place_tests


_OUT_SHAPE = ("-c0 + c1", "-k0 + k1")
_OUT_SUBSET = "-c0:4 - c0, 1 - k0:4 - k0"


@dataclasses.dataclass
class _Fixture:
    sdfg: dace.SDFG
    compute: dace.SDFGState
    copy: dace.SDFGState
    consume: dace.SDFGState

    def node(self, state: dace.SDFGState, data: str) -> dace_nodes.AccessNode:
        (node,) = [node for node in state.data_nodes() if node.data == data]
        return node

    @property
    def copy_memlet(self) -> dace.Memlet:
        (edge,) = self.copy.in_edges(self.node(self.copy, "out"))
        return edge.data


def _add_map(
    state: dace.SDFGState,
    src: dace_nodes.AccessNode | str,
    dst: dace_nodes.AccessNode | str,
    src_index: str = "i, k",
    dst_index: str = "i, k",
    ranges: str = "0:4, 0:3",
    code: str = "y = x + 1",
) -> tuple[dace_nodes.AccessNode, dace_nodes.AccessNode]:
    src = state.add_access(src) if isinstance(src, str) else src
    dst = state.add_access(dst) if isinstance(dst, str) else dst
    state.add_mapped_tasklet(
        f"{src.data}_to_{dst.data}",
        map_ranges=dict(zip(("i", "k"), ranges.split(","))),
        inputs={"x": dace.Memlet(f"{src.data}[{src_index}]")},
        code=code,
        outputs={"y": dace.Memlet(f"{dst.data}[{dst_index}]")},
        input_nodes={src.data: src},
        output_nodes={dst.data: dst},
        external_edges=True,
    )
    return src, dst


def _make_sdfg() -> _Fixture:
    """`tmp` is computed, copied into the middle of `out` and also read in the last two states."""
    sdfg = dace.SDFG("write_to_output_test")
    for symbol in ("c0", "c1", "k0", "k1", "out_stride"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("source", (4, 3), dace.float64)
    sdfg.add_array("tmp", (4, 3), dace.float64, transient=True)
    sdfg.add_array(
        "out",
        _OUT_SHAPE,
        dace.float64,
        strides=(1, dace.symbolic.pystr_to_symbolic("out_stride")),
        total_size=dace.symbolic.pystr_to_symbolic("out_stride * (-k0 + k1)"),
    )
    for name in ("result_tmp", "result_out", "result_late"):
        sdfg.add_array(name, (4, 3), dace.float64)

    compute = sdfg.add_state("compute", is_start_block=True)
    _add_map(compute, "source", "tmp")

    copy_state = sdfg.add_state_after(compute, "copy")
    tmp = copy_state.add_access("tmp")
    copy_state.add_nedge(
        tmp,
        copy_state.add_access("out"),
        dace.Memlet(f"tmp[0:4, 0:3] -> [{_OUT_SUBSET}]"),
    )
    _add_map(copy_state, tmp, "result_tmp")

    consume = sdfg.add_state_after(copy_state, "consume")
    _add_map(consume, "out", "result_out", src_index="i - c0, k + 1 - k0")
    _add_map(consume, "tmp", "result_late")
    sdfg.validate()
    return _Fixture(sdfg, compute, copy_state, consume)


def _arguments(sdfg: dace.SDFG) -> dict[str, np.ndarray]:
    values = {"c0": -1, "c1": 5, "k0": -2, "k1": 4, "out_stride": 7}
    arguments = {name: np.int64(value) for name, value in values.items() if name in sdfg.symbols}
    for i, (name, desc) in enumerate(sdfg.arrays.items()):
        if desc.transient:
            continue
        size = int(dace.symbolic.evaluate(desc.total_size, values))
        arguments[name] = np.arange(size, dtype=np.float64) + 1000 * i
    return arguments


def _transform_and_compare(sdfg: dace.SDFG, tmp_path, expected: int = 1) -> None:
    if any(isinstance(n, library_nodes.HaloExchange) for n, _ in sdfg.all_nodes_recursive()):
        library_nodes.add_halo_exchange_function(sdfg)
    else:  # Ignored by the SDFG, but always passed.
        sdfg.add_symbol(library_nodes.HALO_EXCHANGE_FUNCTION, dace.int64)
    original = copy.deepcopy(sdfg)
    assert gtx_transformations.gt_write_to_output(sdfg) == expected
    for state in sdfg.states():
        assert all(state.degree(node) != 0 for node in state.data_nodes())
    arguments = _arguments(original)
    before = in_place_tests._run_sdfg(original, arguments, tmp_path / "before")
    after = in_place_tests._run_sdfg(sdfg, arguments, tmp_path / "after")
    assert any(not np.array_equal(before[name], arguments[name]) for name in arguments)
    for name in arguments:
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)


def test_symbolic_origin_and_several_states(tmp_path) -> None:
    fixture = _make_sdfg()
    _transform_and_compare(fixture.sdfg, tmp_path)

    assert "tmp" not in fixture.sdfg.arrays
    (write,) = fixture.compute.in_edges(fixture.node(fixture.compute, "out"))
    assert str(write.data.dst_subset) == "-c0:4 - c0, 1 - k0:4 - k0"
    assert fixture.copy.in_degree(fixture.node(fixture.copy, "out")) == 0


def test_disjoint_writes_and_reads(tmp_path) -> None:
    fixture = _make_sdfg()
    sdfg = fixture.sdfg
    sdfg.add_array("border", (4,), dace.float64)
    sdfg.add_array("old_border", (4,), dace.float64)
    out = fixture.node(fixture.copy, "out")
    fixture.copy.add_nedge(
        fixture.copy.add_access("border"), out, dace.Memlet("border[0:4] -> [-c0:4 - c0, -k0]")
    )
    fixture.compute.add_nedge(
        fixture.compute.add_access("out"),
        fixture.compute.add_access("old_border"),
        dace.Memlet("out[-c0:4 - c0, -k0] -> [0:4]"),
    )
    fixture.consume.add_nedge(
        fixture.consume.add_access("border"),
        fixture.consume.add_access("out"),
        dace.Memlet("border[0:4] -> [-c0:4 - c0, 4 - k0 - 5]"),
    )
    _transform_and_compare(sdfg, tmp_path)


def test_control_flow_before_and_after_copy(tmp_path) -> None:
    fixture = _make_sdfg()
    sdfg = fixture.sdfg
    sdfg.add_array("late", (4, 3), dace.float64)
    before = dace_state.LoopRegion("before", "it < 2", "it", "it = 0", "it = it + 1")
    after = dace_state.LoopRegion("after", "jt < 2", "jt", "jt = 0", "jt = jt + 1")
    (edge,) = sdfg.in_edges(fixture.copy)
    sdfg.remove_edge(edge)
    sdfg.add_edge(fixture.compute, before, dace.InterstateEdge())
    sdfg.add_edge(before, fixture.copy, dace.InterstateEdge())
    sdfg.add_edge(fixture.consume, after, dace.InterstateEdge())
    _add_map(before.add_state("write", is_start_block=True), "source", "tmp", code="y = x + it")
    _add_map(after.add_state("read", is_start_block=True), "tmp", "late", code="y = x + jt")
    _transform_and_compare(sdfg, tmp_path)


def test_copy_and_readers_of_output_in_one_state(tmp_path) -> None:
    fixture = _make_sdfg()
    sdfg, state = fixture.sdfg, fixture.compute
    sdfg.remove_node(fixture.copy)
    sdfg.remove_node(fixture.consume)
    out = state.add_access("out")
    tmp = fixture.node(state, "tmp")
    state.add_nedge(tmp, out, dace.Memlet(f"tmp[0:4, 0:3] -> [{_OUT_SUBSET}]"))
    _add_map(state, tmp, "result_tmp")
    _add_map(state, out, "result_out", src_index="i - c0, k + 1 - k0")
    sdfg.remove_data("result_late")
    _transform_and_compare(sdfg, tmp_path)

    (node,) = [node for node in state.data_nodes() if node.data == "out"]
    assert node is out
    assert state.in_degree(node) == 1 and state.out_degree(node) == 2


def test_other_path_to_output(tmp_path) -> None:
    fixture = _make_sdfg()
    state = fixture.copy
    tmp, out = fixture.node(state, "tmp"), fixture.node(state, "out")
    _add_map(state, tmp, out, dst_index="i - c0, k - k0", ranges="0:4, 0:1")
    _transform_and_compare(fixture.sdfg, tmp_path)

    nodes = [node for node in state.data_nodes() if node.data == "out"]
    assert len(nodes) == 2
    assert dace.sdfg.utils.dfs_topological_sort(state)


def test_exchange_stays_in_place(tmp_path) -> None:
    fixture = _make_sdfg()
    state, tmp = fixture.compute, fixture.node(fixture.compute, "tmp")
    exchange = library_nodes.HaloExchange(
        "exchange",
        exchange_id=0,
        extent=[["C2E"]],
        dims=[["Cell", "K"]],
        owned_offsets=[(1, 0)],
    )
    state.add_node(exchange)
    state.add_edge(tmp, None, exchange, exchange.input_conn(0), dace.Memlet("tmp[1:3, 0:3]"))
    state.add_edge(
        exchange,
        exchange.output_conn(0),
        state.add_access("tmp"),
        None,
        dace.Memlet("tmp[0:4, 0:3]"),
    )
    _transform_and_compare(fixture.sdfg, tmp_path)

    ((in_edge, out_edge),) = exchange.field_edges(state)
    assert in_edge.data.data == out_edge.data.data == "out"
    assert str(in_edge.data.src_subset) == "1 - c0:3 - c0, 1 - k0:4 - k0"
    assert str(out_edge.data.dst_subset) == "-c0:4 - c0, 1 - k0:4 - k0"
    assert library_nodes.halo_exchange._is_in_place(in_edge, out_edge, exchange.owned_offsets)


def _add_nested(
    state: dace.SDFGState, src: dace_nodes.AccessNode, dst: dace_nodes.AccessNode, in_map: bool
) -> dace_nodes.NestedSDFG:
    sdfg = state.sdfg
    nsdfg = dace.SDFG(f"nested_{src.data}_{dst.data}")
    for name, node in (("a", src), ("b", dst)):
        desc = copy.deepcopy(node.desc(sdfg))
        desc.transient = False
        nsdfg.add_datadesc(name, desc)
    inner = nsdfg.add_state()
    if not in_map:
        _add_map(inner, "a", "b", code="y = 2 * x")
        nested = state.add_nested_sdfg(nsdfg, {"a"}, {"b"})
        state.add_edge(src, None, nested, "a", dace.Memlet(f"{src.data}[0:4, 0:3]"))
        state.add_edge(nested, "b", dst, None, dace.Memlet(f"{dst.data}[0:4, 0:3]"))
        return nested

    for param in ("i", "k"):
        nsdfg.add_symbol(param, dace.int64)
    inner.add_nedge(inner.add_access("a"), inner.add_access("b"), dace.Memlet("a[i, k] -> [i, k]"))
    entry, map_exit = state.add_map("nested", {"i": "0:4", "k": "0:3"})
    nested = state.add_nested_sdfg(nsdfg, {"a"}, {"b"}, symbol_mapping={"i": "i", "k": "k"})
    state.add_memlet_path(src, entry, nested, dst_conn="a", memlet=dace.Memlet(f"{src.data}[i, k]"))
    state.add_memlet_path(
        nested, map_exit, dst, src_conn="b", memlet=dace.Memlet(f"{dst.data}[i, k]")
    )
    return nested


@pytest.mark.parametrize("in_map", [False, True])
def test_nested_sdfgs(in_map: bool, tmp_path) -> None:
    fixture = _make_sdfg()
    sdfg, state = fixture.sdfg, fixture.compute
    for node in state.nodes():
        state.remove_node(node)
    writer = _add_nested(state, state.add_access("source"), state.add_access("tmp"), in_map)
    sdfg.add_array("result_nested", (4, 3), dace.float64)
    reader = _add_nested(
        fixture.copy,
        fixture.node(fixture.copy, "tmp"),
        fixture.copy.add_access("result_nested"),
        in_map,
    )
    sdfg.validate()
    _transform_and_compare(sdfg, tmp_path)

    for nested, connector in ((writer, "b"), (reader, "a")):
        assert nested.sdfg.arrays[connector].strides == sdfg.arrays["out"].strides


def test_several_copies(tmp_path) -> None:
    fixture = _make_sdfg()
    sdfg, state = fixture.sdfg, fixture.copy
    # The name comes first in the order, but `tmp` can not be replaced by it.
    sdfg.add_array("another", (4, 3), dace.float64)
    state.add_nedge(
        fixture.node(state, "tmp"),
        state.add_access("another"),
        dace.Memlet("tmp[0:4, 0:3] -> [0:4, 0:3]"),
    )
    _add_map(fixture.compute, "another", "result_out")
    _transform_and_compare(sdfg, tmp_path)

    (edge,) = state.in_edges(fixture.node(state, "another"))
    assert edge.src.data == "out"
    assert str(edge.data.src_subset) == "-c0:4 - c0, 1 - k0:4 - k0"


# Each function makes the replacement illegal, or impossible to prove.


def _partial_copy(fixture: _Fixture) -> None:
    fixture.sdfg.arrays["tmp"].set_shape((5, 3))


def _unknown_size(fixture: _Fixture) -> None:
    fixture.sdfg.add_symbol("n", dace.int64)
    fixture.sdfg.arrays["tmp"].set_shape((dace.symbolic.pystr_to_symbolic("n"), 3))


def _reshaping_copy(fixture: _Fixture) -> None:
    fixture.copy_memlet.dst_subset = dace.subsets.Range.from_string("-c0:3 - c0, -k0:4 - k0")


def _copy_in_map(fixture: _Fixture) -> None:
    state = fixture.copy
    for node in state.nodes():
        state.remove_node(node)
    entry, map_exit = state.add_map("scope", {"p": "0:1"})
    tmp, out = state.add_access("tmp"), state.add_access("out")
    memlet = dace.Memlet(f"tmp[0:4, 0:3] -> [{_OUT_SUBSET}]")
    state.add_nedge(entry, tmp, dace.Memlet())
    state.add_nedge(tmp, out, memlet)
    state.add_nedge(out, map_exit, dace.Memlet())


def _strided_copy(fixture: _Fixture) -> None:
    fixture.copy_memlet.dst_subset = dace.subsets.Range.from_string("-c0:8 - c0:2, 1 - k0:4 - k0")


def _copy_with_wcr(fixture: _Fixture) -> None:
    fixture.copy_memlet.wcr = "lambda old, new: old + new"


def _dynamic_copy(fixture: _Fixture) -> None:
    fixture.copy_memlet.dynamic = True


def _copy_out_of_bounds(fixture: _Fixture) -> None:
    fixture.copy_memlet.allow_oob = True


def _different_dtype(fixture: _Fixture) -> None:
    fixture.sdfg.arrays["tmp"].dtype = dace.float32


def _different_storage(fixture: _Fixture) -> None:
    fixture.sdfg.arrays["tmp"].storage = dace.StorageType.CPU_Heap


def _different_number_of_dimensions(fixture: _Fixture) -> None:
    fixture.sdfg.arrays["out"].set_shape((*fixture.sdfg.arrays["out"].shape, 1), (1, 7, 42))
    fixture.copy_memlet.dst_subset = dace.subsets.Range.from_string(f"{_OUT_SUBSET}, 0")


def _output_is_view(fixture: _Fixture) -> None:
    desc = fixture.sdfg.arrays["out"]
    fixture.sdfg.arrays["out"] = dace.data.ArrayView(
        desc.dtype, desc.shape, strides=desc.strides, total_size=desc.total_size
    )


def _persistent_transient(fixture: _Fixture) -> None:
    fixture.sdfg.arrays["tmp"].lifetime = dace.AllocationLifetime.Persistent


def _use_on_interstate_edge(data: str) -> Callable[[_Fixture], None]:
    def modify(fixture: _Fixture) -> None:
        (edge,) = fixture.sdfg.in_edges(fixture.consume)
        edge.data.assignments["value"] = f"{data}[0, 0]"

    modify.__name__ = f"_{data}_on_interstate_edge"
    return modify


def _conditional_copy(fixture: _Fixture) -> None:
    (edge,) = fixture.sdfg.in_edges(fixture.copy)
    fixture.sdfg.remove_edge(edge)
    fixture.sdfg.add_edge(fixture.compute, fixture.copy, dace.InterstateEdge(condition="c0 < k0"))


def _branches(fixture: _Fixture) -> None:
    fixture.sdfg.add_edge(
        fixture.compute, fixture.sdfg.add_state("other_branch"), dace.InterstateEdge()
    )


def _early_return(fixture: _Fixture) -> None:
    sdfg = fixture.sdfg
    (edge,) = sdfg.in_edges(fixture.copy)
    sdfg.remove_edge(edge)
    conditional = dace_state.ConditionalBlock("maybe_return", sdfg)
    sdfg.add_node(conditional)
    region = dace_state.ControlFlowRegion("return_region", sdfg)
    region.add_state("before_return", is_start_block=True)
    region.add_edge(region.start_block, dace_state.ReturnBlock("leave"), dace.InterstateEdge())
    conditional.add_branch(dace.properties.CodeBlock("c0 < k0"), region)
    sdfg.add_edge(fixture.compute, conditional, dace.InterstateEdge())
    sdfg.add_edge(conditional, fixture.copy, dace.InterstateEdge())


def _written_in_loop(fixture: _Fixture) -> None:
    loop = dace_state.LoopRegion("loop", "it < 2", "it", "it = 0", "it = it + 1")
    fixture.sdfg.add_node(loop)
    fixture.sdfg.add_edge(fixture.consume, loop, dace.InterstateEdge())
    _add_map(loop.add_state("body", is_start_block=True), "source", "tmp")


def _written_after_copy(fixture: _Fixture) -> None:
    for node in fixture.consume.nodes():
        fixture.consume.remove_node(node)
    _add_map(fixture.consume, "source", "tmp")


def _written_independent_of_copy(fixture: _Fixture) -> None:
    _add_map(fixture.copy, "source", "tmp")


def _output_overwritten(fixture: _Fixture) -> None:
    _add_map(fixture.consume, "source", "out", dst_index="i - c0, k - k0", ranges="0:4, 0:2")


def _output_written_by_copy_state(fixture: _Fixture) -> None:
    out = fixture.node(fixture.copy, "out")
    _add_map(fixture.copy, "source", out, dst_index="i - c0, 3 - k0", ranges="0:4, 0:1")


def _output_written_at_unknown_position(fixture: _Fixture) -> None:
    fixture.sdfg.add_symbol("n", dace.int64)
    _add_map(fixture.compute, "source", "out", dst_index="i - c0, n - k0", ranges="0:4, 0:1")


def _symbol_of_output_changes(fixture: _Fixture) -> None:
    (edge,) = fixture.sdfg.in_edges(fixture.copy)
    edge.data.assignments["k0"] = "k0 - 1"


def _output_read_before(fixture: _Fixture) -> None:
    state = fixture.sdfg.add_state_before(fixture.compute, "before", is_start_block=True)
    fixture.sdfg.add_array("old", (4, 3), dace.float64)
    _add_map(state, "out", "old", src_index="i - c0, k + 1 - k0")


def _output_read_by_producer(fixture: _Fixture) -> None:
    for node in fixture.compute.nodes():
        fixture.compute.remove_node(node)
    _add_map(fixture.compute, "out", "tmp", src_index="i - c0, k + 1 - k0")


def _output_read_independent_of_copy(fixture: _Fixture) -> None:
    fixture.sdfg.add_array("old", (4, 3), dace.float64)
    _add_map(fixture.copy, "out", "old", src_index="i - c0, k + 1 - k0")


def _second_copy_to_same_output(fixture: _Fixture) -> None:
    fixture.copy.add_nedge(
        fixture.node(fixture.copy, "tmp"),
        fixture.node(fixture.copy, "out"),
        dace.Memlet("tmp[0:4, 0] -> [-c0:4 - c0, -k0]"),
    )


def _initialized_with_zero(fixture: _Fixture) -> None:
    fixture.node(fixture.compute, "tmp").setzero = True


def _written_with_wcr(fixture: _Fixture) -> None:
    (edge,) = fixture.compute.in_edges(fixture.node(fixture.compute, "tmp"))
    edge.data.wcr = "lambda old, new: old + new"


def _read_through_view(fixture: _Fixture) -> None:
    fixture.sdfg.add_view("tmp_view", (12,), dace.float64)
    fixture.copy.add_edge(
        fixture.node(fixture.copy, "tmp"),
        None,
        fixture.copy.add_access("tmp_view"),
        "views",
        dace.Memlet("tmp[0:4, 0:3] -> [0:12]"),
    )


def _read_by_unknown_node(fixture: _Fixture) -> None:
    node = dace_nodes.LibraryNode("unknown")
    fixture.copy.add_node(node)
    fixture.copy.add_edge(
        fixture.node(fixture.copy, "tmp"), None, node, None, dace.Memlet("tmp[0:4, 0:3]")
    )


def _exchanged_into_output(fixture: _Fixture) -> None:
    exchange = library_nodes.HaloExchange(
        "exchange", 0, extent=[["C2E"]], dims=[["Cell", "K"]], owned_offsets=[(0, 0)]
    )
    state = fixture.copy
    state.add_node(exchange)
    state.add_edge(
        fixture.node(state, "tmp"),
        None,
        exchange,
        exchange.input_conn(0),
        dace.Memlet("tmp[0:4, 0:1]"),
    )
    state.add_edge(
        exchange,
        exchange.output_conn(0),
        state.add_access("out"),
        None,
        dace.Memlet("out[-c0:4 - c0, -k0]"),
    )


def _nested_connector_for_both_directions(fixture: _Fixture) -> None:
    state = fixture.compute
    nsdfg = dace.SDFG("nested")
    nsdfg.add_array("a", (4, 3), dace.float64)
    _add_map(nsdfg.add_state(), "a", "a")
    nested = state.add_nested_sdfg(nsdfg, {"a"}, {"a"})
    state.add_edge(fixture.node(state, "tmp"), None, nested, "a", dace.Memlet("tmp[0:4, 0:3]"))
    state.add_edge(nested, "a", state.add_access("tmp"), None, dace.Memlet("tmp[0:4, 0:3]"))


def _symbol_with_other_meaning_in_nested_sdfg(fixture: _Fixture) -> None:
    fixture.sdfg.add_array("result_nested", (4, 3), dace.float64)
    state = fixture.copy
    nested = _add_nested(
        state, fixture.node(state, "tmp"), state.add_access("result_nested"), in_map=False
    )
    nested.sdfg.add_symbol("k0", dace.int64)
    nested.symbol_mapping["k0"] = dace.symbolic.pystr_to_symbolic("c0")


def _symbol_with_other_meaning_in_deeper_nested_sdfg(fixture: _Fixture) -> None:
    state = fixture.compute
    nested = _add_nested(
        state, fixture.node(state, "source"), state.add_access("tmp"), in_map=False
    )
    (inner_state,) = nested.sdfg.states()
    for node in inner_state.nodes():
        inner_state.remove_node(node)
    inner_nested = _add_nested(
        inner_state, inner_state.add_access("a"), inner_state.add_access("b"), in_map=True
    )
    inner_nested.sdfg.add_symbol("k0", dace.int64)
    inner_nested.symbol_mapping["k0"] = dace.symbolic.pystr_to_symbolic("i")


@pytest.mark.parametrize(
    "modify",
    [
        _partial_copy,
        _unknown_size,
        _strided_copy,
        _reshaping_copy,
        _copy_in_map,
        _copy_with_wcr,
        _dynamic_copy,
        _copy_out_of_bounds,
        _different_dtype,
        _different_storage,
        _different_number_of_dimensions,
        _output_is_view,
        _persistent_transient,
        _use_on_interstate_edge("tmp"),
        _use_on_interstate_edge("out"),
        _conditional_copy,
        _branches,
        _early_return,
        _written_in_loop,
        _written_after_copy,
        _written_independent_of_copy,
        _output_overwritten,
        _output_written_by_copy_state,
        _output_written_at_unknown_position,
        _symbol_of_output_changes,
        _output_read_before,
        _output_read_by_producer,
        _output_read_independent_of_copy,
        _second_copy_to_same_output,
        _initialized_with_zero,
        _written_with_wcr,
        _read_through_view,
        _read_by_unknown_node,
        _exchanged_into_output,
        _nested_connector_for_both_directions,
        _symbol_with_other_meaning_in_nested_sdfg,
        _symbol_with_other_meaning_in_deeper_nested_sdfg,
    ],
    ids=lambda modify: modify.__name__.lstrip("_"),
)
def test_refused(modify: Callable[[_Fixture], None]) -> None:
    fixture = _make_sdfg()
    assert gtx_transformations.gt_write_to_output(copy.deepcopy(fixture.sdfg)) == 1

    modify(fixture)
    before = fixture.sdfg.hash_sdfg()
    assert gtx_transformations.gt_write_to_output(fixture.sdfg, validate=False) == 0
    assert fixture.sdfg.hash_sdfg() == before


def test_simplify_after_passes(tmp_path) -> None:
    """The last state reads the exchanged field from `out` and not the input of the exchange."""
    sdfg = dace.SDFG("simplify_after_passes_test")
    for name, size in (("source", 4), ("out", 8), ("border", 4), ("result", 4)):
        sdfg.add_array(name, (size,), dace.float64)
    sdfg.add_array("tmp", (2,), dace.float64, transient=True)
    sdfg.add_array("exchanged", (4,), dace.float64, transient=True)
    library_nodes.add_halo_exchange_function(sdfg)

    def add_map(state: dace.SDFGState, src: str, dst: str, size: int, index: str) -> None:
        state.add_mapped_tasklet(
            f"{src}_to_{dst}",
            map_ranges={"i": f"0:{size}"},
            inputs={"x": dace.Memlet(f"{src}[{index}]")},
            code="y = 2 * x",
            outputs={"y": dace.Memlet(f"{dst}[i]")},
            input_nodes={node.data: node for node in state.data_nodes() if node.data == src},
            external_edges=True,
        )

    compute = sdfg.add_state("compute", is_start_block=True)
    exchange = library_nodes.HaloExchange(
        "exchange", 0, extent=[["C2E"]], dims=[["Cell"]], owned_offsets=[(1,)]
    )
    exchanged = compute.add_access("exchanged")
    compute.add_node(exchange)
    compute.add_edge(
        exchange, exchange.output_conn(0), exchanged, None, dace.Memlet("exchanged[0:4]")
    )
    add_map(compute, "source", "tmp", 2, "i + 1")
    (tmp,) = [node for node in compute.data_nodes() if node.data == "tmp"]
    compute.add_edge(tmp, None, exchange, exchange.input_conn(0), dace.Memlet("tmp[0:2]"))
    add_map(compute, "out", "border", 4, "i")

    copy_state = sdfg.add_state_after(compute, "copy")
    copy_state.add_nedge(
        copy_state.add_access("exchanged"),
        copy_state.add_access("out"),
        dace.Memlet("exchanged[0:4] -> [4:8]"),
    )
    add_map(copy_state, "exchanged", "result", 4, "i")
    sdfg.validate()

    original = copy.deepcopy(sdfg)
    gtx_transformations.gt_simplify(sdfg)
    assert gtx_transformations.gt_exchange_halo_in_place(sdfg) == 1
    assert gtx_transformations.gt_write_to_output(sdfg) == 1
    gtx_transformations.gt_simplify(sdfg)

    source, out = np.arange(1.0, 5.0), np.arange(10.0, 18.0)
    in_place_tests._assert_runtime(
        original,
        sdfg,
        {"source": source, "out": out, "border": np.zeros(4), "result": np.zeros(4)},
        {
            "out": np.array([*out[:4], 101.0, 4.0, 6.0, 201.0]),
            "border": 2 * out[:4],
            "result": np.array([202.0, 8.0, 12.0, 402.0]),
        },
        tmp_path,
    )


def test_auto_optimize(tmp_path) -> None:
    fixture = in_place_tests._make_sdfg()
    sdfg = fixture.sdfg
    sdfg.arrays["result"].set_shape((8,))
    (edge,) = fixture.consumer_state.edges()
    edge.data = dace.Memlet("exchanged[0:6] -> [1:7]")
    original = copy.deepcopy(sdfg)
    gtx_transformations.gt_auto_optimize(sdfg, gpu=False)

    assert not any(isinstance(d, dace.data.Array) and d.transient for d in sdfg.arrays.values())
    source = np.arange(1.0, 5.0)
    in_place_tests._assert_runtime(
        original,
        sdfg,
        {"source": source, "result": np.zeros(8)},
        {"result": np.array([0.0, 101.0, *source, 201.0, 0.0])},
        tmp_path,
    )
