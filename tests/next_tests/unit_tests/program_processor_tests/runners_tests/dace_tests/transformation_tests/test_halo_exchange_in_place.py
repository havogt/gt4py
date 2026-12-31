# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
import ctypes
import dataclasses
from collections.abc import Sequence

import dace
import numpy as np
import pytest
from dace.sdfg import nodes as dace_nodes, propagation as dace_propagation

from gt4py.next.program_processors.runners.dace import (
    library_nodes,
    transformations as gtx_transformations,
)


_EXCHANGE_FUNCTION_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_char_p,
)


@dataclasses.dataclass
class _Fixture:
    sdfg: dace.SDFG
    state: dace.SDFGState
    consumer_state: dace.SDFGState
    exchange: library_nodes.HaloExchange
    input_node: dace_nodes.AccessNode
    output_node: dace_nodes.AccessNode
    producer_edges: list[dace.sdfg.graph.MultiConnectorEdge]


def _make_sdfg(
    *,
    symbols: Sequence[str] = (),
    producer_ranges: Sequence[str] = ("0:4",),
    input_subset: str = "0:4",
    input_shape: int | str = 4,
    output_shape: int | str = 6,
    owned_offset: int | str = 1,
    input_transient: bool = True,
    output_transient: bool = True,
    read_before: bool = False,
    write_after: bool = False,
    read_in_exchange_state: bool = False,
) -> _Fixture:
    sdfg = dace.SDFG("in_place_test")
    for symbol in symbols:
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("source", (4,), dace.float64)
    sdfg.add_array("temporary", (input_shape,), dace.float64, transient=input_transient)
    sdfg.add_array("exchanged", (output_shape,), dace.float64, transient=output_transient)
    sdfg.add_array("result", (6,), dace.float64)
    library_nodes.add_halo_exchange_function(sdfg)

    state = sdfg.add_state("compute_and_exchange", is_start_block=not read_before)
    source, temporary = state.add_access("source"), state.add_access("temporary")
    for i, producer_range in enumerate(producer_ranges):
        entry, map_exit = state.add_map(f"producer_{i}", {"i": producer_range})
        tasklet = state.add_tasklet(
            f"produce_{i}", {"value_in"}, {"value_out"}, "value_out = value_in"
        )
        state.add_memlet_path(
            source, entry, tasklet, dst_conn="value_in", memlet=dace.Memlet("source[i]")
        )
        state.add_memlet_path(
            tasklet, map_exit, temporary, src_conn="value_out", memlet=dace.Memlet("temporary[i]")
        )

    exchange = library_nodes.HaloExchange(
        "exchange",
        exchange_id=0,
        extent=[["C2E"]],
        dims=[["Cell"]],
        owned_offsets=[(owned_offset,)],
    )
    state.add_node(exchange)
    exchanged = state.add_access("exchanged")
    state.add_edge(
        temporary,
        None,
        exchange,
        exchange.input_conn(0),
        dace.Memlet(f"temporary[{input_subset}]"),
    )
    state.add_edge(
        exchange,
        exchange.output_conn(0),
        exchanged,
        None,
        sdfg.make_array_memlet("exchanged"),
    )

    if read_before:
        sdfg.add_array("early_result", (6,), dace.float64)
        early_state = sdfg.add_state("read_before", is_start_block=True)
        early_read = early_state.add_access("exchanged")
        early_state.add_nedge(
            early_read,
            early_state.add_access("early_result"),
            sdfg.make_array_memlet("exchanged"),
        )
        sdfg.add_edge(early_state, state, dace.InterstateEdge())

    consumer_state = sdfg.add_state_after(state, "consume")
    consumer_state.add_nedge(
        consumer_state.add_access("exchanged"),
        consumer_state.add_access("result"),
        sdfg.make_array_memlet("exchanged"),
    )
    if write_after:
        sdfg.add_array("later_source", (6,), dace.float64)
        consumer_state.add_nedge(
            consumer_state.add_access("later_source"),
            consumer_state.add_access("exchanged"),
            sdfg.make_array_memlet("exchanged"),
        )
    if read_in_exchange_state:
        sdfg.add_array("same_state_result", (6,), dace.float64)
        state.add_nedge(
            state.add_access("exchanged"),
            state.add_access("same_state_result"),
            sdfg.make_array_memlet("exchanged"),
        )

    dace_propagation.propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return _Fixture(
        sdfg,
        state,
        consumer_state,
        exchange,
        temporary,
        exchanged,
        list(state.in_edges(temporary)),
    )


def _make_nested_producer_sdfg() -> _Fixture:
    sdfg = dace.SDFG("nested_producer_in_place_test")
    sdfg.add_array("source", (4, 3), dace.float64)
    sdfg.add_array("temporary", (4, 3), dace.float64, transient=True)
    sdfg.add_array("exchanged", (6, 3), dace.float64, transient=True)
    sdfg.add_array("result", (6, 3), dace.float64)
    library_nodes.add_halo_exchange_function(sdfg)

    nested_sdfg = dace.SDFG("nested_producer")
    for name in ("input", "output"):
        nested_sdfg.add_array(name, (4, 3), dace.float64)
    nested_sdfg.add_symbol("i", dace.int64)
    nested_sdfg.add_symbol("j", dace.int64)
    nested_state = nested_sdfg.add_state()
    tasklet = nested_state.add_tasklet(
        "produce", {"value_in"}, {"value_out"}, "value_out = value_in"
    )
    nested_state.add_edge(
        nested_state.add_access("input"),
        None,
        tasklet,
        "value_in",
        dace.Memlet("input[i, j]"),
    )
    nested_state.add_edge(
        tasklet,
        "value_out",
        nested_state.add_access("output"),
        None,
        dace.Memlet("output[i, j]"),
    )

    state = sdfg.add_state("compute_and_exchange", is_start_block=True)
    source, temporary = state.add_access("source"), state.add_access("temporary")
    entry, map_exit = state.add_map("producer", {"i": "0:4", "j": "0:3"})
    nested = state.add_nested_sdfg(
        nested_sdfg,
        {"input"},
        {"output"},
        symbol_mapping={"i": "i", "j": "j"},
    )
    state.add_memlet_path(
        source, entry, nested, dst_conn="input", memlet=dace.Memlet("source[i, j]")
    )
    state.add_memlet_path(
        nested,
        map_exit,
        temporary,
        src_conn="output",
        memlet=dace.Memlet("temporary[i, j]"),
    )

    exchange = library_nodes.HaloExchange(
        "exchange",
        exchange_id=0,
        extent=[["C2E"]],
        dims=[["Cell", "K"]],
        owned_offsets=[(1, 0)],
    )
    state.add_node(exchange)
    exchanged = state.add_access("exchanged")
    state.add_edge(
        temporary,
        None,
        exchange,
        exchange.input_conn(0),
        dace.Memlet("temporary[0:4, 0:3]"),
    )
    state.add_edge(
        exchange,
        exchange.output_conn(0),
        exchanged,
        None,
        sdfg.make_array_memlet("exchanged"),
    )
    consumer_state = sdfg.add_state_after(state, "consume")
    consumer_state.add_nedge(
        consumer_state.add_access("exchanged"),
        consumer_state.add_access("result"),
        sdfg.make_array_memlet("exchanged"),
    )

    dace_propagation.propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return _Fixture(
        sdfg,
        state,
        consumer_state,
        exchange,
        temporary,
        exchanged,
        list(state.in_edges(temporary)),
    )


def _make_two_field_sdfg() -> _Fixture:
    fixture = _make_sdfg()
    sdfg, state = fixture.sdfg, fixture.state
    sdfg.add_array("direct_input", (4,), dace.float64)
    sdfg.add_array("direct_exchanged", (6,), dace.float64, transient=True)
    sdfg.add_array("direct_result", (6,), dace.float64)

    exchange = fixture.exchange
    exchange.dims.append(["Cell"])
    exchange.owned_offsets = (1, 1)
    exchange.add_in_connector(exchange.input_conn(1))
    exchange.add_out_connector(exchange.output_conn(1))
    direct_exchanged = state.add_access("direct_exchanged")
    state.add_edge(
        state.add_access("direct_input"),
        None,
        exchange,
        exchange.input_conn(1),
        dace.Memlet("direct_input[0:4]"),
    )
    state.add_edge(
        exchange,
        exchange.output_conn(1),
        direct_exchanged,
        None,
        sdfg.make_array_memlet("direct_exchanged"),
    )
    fixture.consumer_state.add_nedge(
        fixture.consumer_state.add_access("direct_exchanged"),
        fixture.consumer_state.add_access("direct_result"),
        sdfg.make_array_memlet("direct_exchanged"),
    )

    dace_propagation.propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return fixture


def _one_dimensional_runtime_case() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    source = np.arange(1.0, 5.0)
    arguments = {"source": source, "result": np.zeros(6)}
    expected = {"result": np.array([101.0, *source, 201.0])}
    return arguments, expected


def _run_sdfg(
    sdfg: dace.SDFG, arguments: dict[str, np.ndarray], build_folder
) -> dict[str, np.ndarray]:
    def exchange(id_, num_fields, data, itemsize, ndims, shape, strides, description):
        start = 0
        for field_index in range(num_fields):
            field_shape = tuple(int(shape[start + dim]) for dim in range(ndims[field_index]))
            field_strides = tuple(
                int(strides[start + dim]) * itemsize[field_index]
                for dim in range(ndims[field_index])
            )
            start += ndims[field_index]
            size = itemsize[field_index] + sum(
                (size - 1) * stride for size, stride in zip(field_shape, field_strides)
            )
            buffer = np.ctypeslib.as_array(
                ctypes.cast(data[field_index], ctypes.POINTER(ctypes.c_uint8)), (size,)
            )
            values = np.lib.stride_tricks.as_strided(
                buffer.view(np.float64), field_shape, field_strides
            )
            values[0, ...] = 101.0 + field_index
            values[-1, ...] = 201.0 + field_index

    function = _EXCHANGE_FUNCTION_TYPE(exchange)
    arrays = {name: value.copy() for name, value in arguments.items()}
    with dace.config.temporary_config():
        dace.Config.set("default_build_folder", value=str(build_folder))
        dace.Config.set("compiler", "build_type", value="Debug")
        compiled = sdfg.compile()
    compiled(
        **arrays,
        **{library_nodes.HALO_EXCHANGE_FUNCTION: ctypes.cast(function, ctypes.c_void_p).value},
    )
    return arrays


def _assert_runtime(
    original: dace.SDFG,
    transformed: dace.SDFG,
    arguments: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
    build_folder,
) -> None:
    before = _run_sdfg(original, arguments, build_folder / "before")
    after = _run_sdfg(transformed, arguments, build_folder / "after")
    for name, reference in expected.items():
        np.testing.assert_array_equal(after[name], before[name])
        np.testing.assert_array_equal(before[name], reference)
        np.testing.assert_array_equal(after[name], reference)


def _apply(fixture: _Fixture) -> int:
    return gtx_transformations.gt_exchange_halo_in_place(fixture.sdfg)


def _assert_unchanged(fixture: _Fixture) -> None:
    assert "temporary" in fixture.sdfg.arrays
    (in_edge, out_edge) = fixture.exchange.field_edges(fixture.state)[0]
    assert in_edge.src is fixture.input_node
    assert out_edge.dst is fixture.output_node
    assert in_edge.data.data != out_edge.data.data


def test_exchange_in_place(tmp_path) -> None:
    fixture = _make_sdfg()
    original = copy.deepcopy(fixture.sdfg)
    arguments, expected = _one_dimensional_runtime_case()
    assert _apply(fixture) == 1

    assert "temporary" not in fixture.sdfg.arrays
    (in_edge, out_edge) = fixture.exchange.field_edges(fixture.state)[0]
    assert in_edge.data.data == out_edge.data.data == "exchanged"
    assert str(in_edge.data.src_subset) == "1:5"
    assert in_edge.src is not out_edge.dst
    producer_edges = list(fixture.state.in_edges(in_edge.src))
    assert len(producer_edges) == len(fixture.producer_edges)
    assert all(str(edge.data.dst_subset) == "1:5" for edge in producer_edges)
    fixture.sdfg.validate()
    _assert_runtime(original, fixture.sdfg, arguments, expected, tmp_path)


def test_two_producers(tmp_path) -> None:
    fixture = _make_sdfg(producer_ranges=("0:2", "2:4"))
    original = copy.deepcopy(fixture.sdfg)
    arguments, expected = _one_dimensional_runtime_case()
    assert _apply(fixture) == 1

    (in_edge, _) = fixture.exchange.field_edges(fixture.state)[0]
    producer_edges = list(fixture.state.in_edges(in_edge.src))
    assert sorted(str(edge.data.dst_subset) for edge in producer_edges) == ["1:3", "3:5"]
    fixture.sdfg.validate()
    _assert_runtime(original, fixture.sdfg, arguments, expected, tmp_path)


def test_nested_producer_inside_map(tmp_path) -> None:
    fixture = _make_nested_producer_sdfg()
    original = copy.deepcopy(fixture.sdfg)
    source = np.arange(1.0, 13.0).reshape(4, 3)
    arguments = {"source": source, "result": np.zeros((6, 3))}
    expected = {"result": np.concatenate((np.full((1, 3), 101.0), source, np.full((1, 3), 201.0)))}
    assert _apply(fixture) == 1

    (in_edge, _) = fixture.exchange.field_edges(fixture.state)[0]
    assert str(in_edge.data.src_subset) == "1:5, 0:3"
    nested = next(node for node in fixture.state.nodes() if isinstance(node, dace_nodes.NestedSDFG))
    assert nested.sdfg.arrays["output"].shape == (6, 3)
    inner_writes = [
        edge
        for state in nested.sdfg.states()
        for edge in state.edges()
        if edge.data.data == "output"
    ]
    assert len(inner_writes) == 1
    assert str(inner_writes[0].data.dst_subset) == "i + 1, j"
    fixture.sdfg.validate()
    _assert_runtime(original, fixture.sdfg, arguments, expected, tmp_path)


def test_two_fields_with_one_direct_input(tmp_path) -> None:
    fixture = _make_two_field_sdfg()
    original = copy.deepcopy(fixture.sdfg)
    arguments, expected = _one_dimensional_runtime_case()
    direct_input = np.arange(5.0, 9.0)
    arguments.update({"direct_input": direct_input, "direct_result": np.zeros(6)})
    expected["direct_result"] = np.array([102.0, *direct_input, 202.0])
    assert _apply(fixture) == 1

    field_edges = fixture.exchange.field_edges(fixture.state)
    assert field_edges[0][0].data.data == field_edges[0][1].data.data == "exchanged"
    assert field_edges[1][0].data.data == "direct_input"
    assert field_edges[1][1].data.data == "direct_exchanged"
    fixture.sdfg.validate()
    _assert_runtime(original, fixture.sdfg, arguments, expected, tmp_path)


def test_ordered_read_in_exchange_state() -> None:
    fixture = _make_sdfg()
    fixture.sdfg.add_array("same_state_result", (6,), dace.float64)
    fixture.state.add_nedge(
        fixture.output_node,
        fixture.state.add_access("same_state_result"),
        fixture.sdfg.make_array_memlet("exchanged"),
    )
    assert _apply(fixture) == 1
    fixture.sdfg.validate()


def test_other_writer_of_output_access() -> None:
    fixture = _make_sdfg()
    fixture.sdfg.add_array("other_source", (6,), dace.float64)
    fixture.state.add_nedge(
        fixture.state.add_access("other_source"),
        fixture.output_node,
        fixture.sdfg.make_array_memlet("exchanged"),
    )
    assert gtx_transformations.gt_exchange_halo_in_place(fixture.sdfg, validate=False) == 0
    _assert_unchanged(fixture)


@pytest.mark.parametrize("input_transient", [False, True])
def test_non_transient_input_control(input_transient: bool) -> None:
    fixture = _make_sdfg(input_transient=input_transient)
    assert _apply(fixture) == int(input_transient)
    if not input_transient:
        _assert_unchanged(fixture)


def test_non_transient_output(tmp_path) -> None:
    fixture = _make_sdfg(output_transient=False)
    original = copy.deepcopy(fixture.sdfg)
    arguments, expected = _one_dimensional_runtime_case()
    arguments["exchanged"] = np.full(6, -1.0)
    expected["exchanged"] = expected["result"]
    assert _apply(fixture) == 1

    (in_edge, out_edge) = fixture.exchange.field_edges(fixture.state)[0]
    assert in_edge.data.data == out_edge.data.data == "exchanged"
    _assert_runtime(original, fixture.sdfg, arguments, expected, tmp_path)


@pytest.mark.parametrize("kwargs", [{"read_before": True}, {"write_after": True}])
def test_non_transient_output_legality(kwargs: dict[str, bool]) -> None:
    fixture = _make_sdfg(output_transient=False, **kwargs)
    assert _apply(fixture) == 0
    _assert_unchanged(fixture)


def _make_partial_output_sdfg(output_transient: bool, other_subset: str) -> _Fixture:
    """The exchange writes to `exchanged[2 - origin:8 - origin]` of an array with 8 elements."""
    fixture = _make_sdfg(
        symbols=("origin", "size", "n"), output_transient=output_transient, output_shape=8
    )
    sdfg, state = fixture.sdfg, fixture.state
    sdfg.arrays["exchanged"].set_shape((dace.symbolic.pystr_to_symbolic("size - origin"),))
    (out_edge,) = state.in_edges(fixture.output_node)
    out_edge.data = dace.Memlet("exchanged[2 - origin:8 - origin]")
    (read_edge,) = fixture.consumer_state.edges()
    read_edge.data = dace.Memlet("exchanged[2 - origin:8 - origin] -> [0:6]")
    sdfg.add_array("other_source", (2,), dace.float64)
    state.add_nedge(
        state.add_access("other_source"),
        fixture.output_node,
        dace.Memlet(f"other_source[0:2] -> [{other_subset}]"),
    )
    sdfg.add_array("same_state_result", (8,), dace.float64)
    state.add_nedge(
        fixture.output_node,
        state.add_access("same_state_result"),
        dace.Memlet("exchanged[-origin:8 - origin] -> [0:8]"),
    )
    sdfg.validate()
    return fixture


@pytest.mark.parametrize("output_transient", [False, True])
def test_disjoint_writer_of_output_access(output_transient: bool, tmp_path) -> None:
    fixture = _make_partial_output_sdfg(output_transient, "-origin:2 - origin")
    original = copy.deepcopy(fixture.sdfg)
    arguments, expected = _one_dimensional_runtime_case()
    arguments |= {
        "other_source": np.array([-3.0, -4.0]),
        "same_state_result": np.zeros(8),
        "origin": np.int64(-1),
        "size": np.int64(8),
        "n": np.int64(0),
    }
    if not output_transient:
        arguments["exchanged"] = np.zeros(9)
        expected["exchanged"] = np.array([0.0, -3.0, -4.0, *expected["result"]])
    expected["same_state_result"] = np.array([-3.0, -4.0, *expected["result"]])
    assert _apply(fixture) == 1

    (in_edge, _) = fixture.exchange.field_edges(fixture.state)[0]
    assert str(in_edge.data.src_subset) == "3 - origin:7 - origin"
    _assert_runtime(original, fixture.sdfg, arguments, expected, tmp_path)


@pytest.mark.parametrize("other_subset", ["1 - origin:3 - origin", "n:n + 2"])
def test_overlapping_writer_of_output_access(other_subset: str) -> None:
    fixture = _make_partial_output_sdfg(False, other_subset)
    assert _apply(fixture) == 0
    _assert_unchanged(fixture)


def test_producer_reads_other_part_of_output() -> None:
    fixture = _make_partial_output_sdfg(False, "-origin:2 - origin")
    state = fixture.state
    state.remove_edge(fixture.producer_edges[0])
    state.add_nedge(
        state.add_access("exchanged"),
        fixture.input_node,
        dace.Memlet("exchanged[-origin] -> [0]"),
    )
    assert gtx_transformations.gt_exchange_halo_in_place(fixture.sdfg, validate=False) == 0
    _assert_unchanged(fixture)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"input_subset": "0:3"}, 0),
        ({"read_before": True}, 0),
        ({"write_after": True}, 0),
        ({"read_in_exchange_state": True}, 0),
    ],
)
def test_legality(kwargs: dict[str, object], expected: int) -> None:
    fixture = _make_sdfg(**kwargs)
    assert _apply(fixture) == expected
    if expected == 0:
        _assert_unchanged(fixture)


def test_symbolic_size(tmp_path) -> None:
    fixture = _make_sdfg(
        symbols=("n",),
        producer_ranges=("0:n",),
        input_subset="0:n",
        input_shape="Max(0, n)",
        output_shape="Max(0, n) + 2",
    )
    original = copy.deepcopy(fixture.sdfg)
    arguments, expected = _one_dimensional_runtime_case()
    assert _apply(fixture) == 1
    _assert_runtime(original, fixture.sdfg, arguments | {"n": np.int64(4)}, expected, tmp_path)


def test_other_reader_of_input_access() -> None:
    fixture = _make_sdfg()
    fixture.sdfg.add_array("other_result", (4,), dace.float64)
    fixture.state.add_nedge(
        fixture.input_node,
        fixture.state.add_access("other_result"),
        dace.Memlet("temporary[0:4]"),
    )
    assert _apply(fixture) == 0
    _assert_unchanged(fixture)


def test_multiple_readers_of_input() -> None:
    fixture = _make_sdfg()
    fixture.sdfg.add_array("other_result", (4,), dace.float64)
    fixture.consumer_state.add_nedge(
        fixture.consumer_state.add_access("temporary"),
        fixture.consumer_state.add_access("other_result"),
        dace.Memlet("temporary[0:4]"),
    )
    assert _apply(fixture) == 0
    _assert_unchanged(fixture)


@pytest.mark.parametrize("attribute", ["wcr", "allow_oob"])
def test_unsupported_producer_memlet(attribute: str) -> None:
    fixture = _make_sdfg()
    edge = fixture.producer_edges[0]
    if attribute == "wcr":
        edge.data.wcr = "lambda old, new: old + new"
    else:
        edge.data.allow_oob = True
    assert _apply(fixture) == 0
    _assert_unchanged(fixture)


def test_unsupported_producer() -> None:
    fixture = _make_sdfg()
    unsupported = dace_nodes.LibraryNode("unsupported")
    fixture.state.add_node(unsupported)
    fixture.state.add_edge(
        unsupported,
        None,
        fixture.input_node,
        None,
        dace.Memlet("temporary[0:4]"),
    )
    assert gtx_transformations.gt_exchange_halo_in_place(fixture.sdfg, validate=False) == 0
    _assert_unchanged(fixture)


def test_chained_exchanges() -> None:
    fixture = _make_sdfg()
    sdfg, state = fixture.sdfg, fixture.state
    sdfg.add_array("second", (6,), dace.float64, transient=True)
    second = library_nodes.HaloExchange(
        "second_exchange", 1, extent=[["C2E"]], dims=[["Cell"]], owned_offsets=[(0,)]
    )
    state.add_node(second)
    state.add_edge(
        fixture.output_node, None, second, second.input_conn(0), dace.Memlet("exchanged[0:6]")
    )
    state.add_edge(
        second, second.output_conn(0), state.add_access("second"), None, dace.Memlet("second[0:6]")
    )
    (read_edge,) = fixture.consumer_state.edges()
    read_edge.src.data = "second"
    read_edge.data = dace.Memlet("second[0:6]")
    sdfg.validate()
    assert _apply(fixture) == 1
    assert {"exchanged", "second"} <= sdfg.arrays.keys()


def test_offset_named_like_map_parameter() -> None:
    fixture = _make_sdfg(symbols=("i",))
    fixture.exchange.owned_offsets = (dace.symbolic.pystr_to_symbolic("i"),)
    assert _apply(fixture) == 0
    _assert_unchanged(fixture)


@pytest.mark.parametrize("output_transient", [False, True])
def test_nested_sdfg(output_transient: bool) -> None:
    fixture = _make_sdfg(output_transient=output_transient)
    nested = fixture.sdfg
    sdfg = dace.SDFG("outer")
    library_nodes.add_halo_exchange_function(sdfg)
    state = sdfg.add_state()
    outputs = {"result"} if output_transient else {"result", "exchanged"}
    node = state.add_nested_sdfg(nested, {"source"}, outputs)
    for name in ("source", *sorted(outputs)):
        sdfg.add_array(name, nested.arrays[name].shape, dace.float64)
        memlet = sdfg.make_array_memlet(name)
        if name == "source":
            state.add_edge(state.add_access(name), None, node, name, memlet)
        else:
            state.add_edge(node, name, state.add_access(name), None, memlet)
    sdfg.validate()
    assert gtx_transformations.gt_exchange_halo_in_place(sdfg) == int(output_transient)


def test_symbolic_offset() -> None:
    fixture = _make_sdfg()
    fixture.sdfg.add_symbol("offset", dace.int64)
    fixture.exchange.owned_offsets = (dace.symbolic.pystr_to_symbolic("offset"),)
    assert _apply(fixture) == 1
    (in_edge, _) = fixture.exchange.field_edges(fixture.state)[0]
    assert str(in_edge.data.src_subset) == "offset:offset + 4"
