# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses

import dace
import pytest
from dace.sdfg import nodes as dace_nodes, propagation as dace_propagation

from gt4py.next.program_processors.runners.dace import (
    library_nodes,
    transformations as gtx_transformations,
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
    sdfg.add_array("source", (4,), dace.float64)
    sdfg.add_array("temporary", (input_shape,), dace.float64, transient=input_transient)
    sdfg.add_array("exchanged", (output_shape,), dace.float64, transient=output_transient)
    sdfg.add_array("result", (6,), dace.float64)
    library_nodes.add_halo_exchange_function(sdfg)

    state = sdfg.add_state("compute_and_exchange", is_start_block=not read_before)
    source, temporary = state.add_access("source"), state.add_access("temporary")
    entry, map_exit = state.add_map("producer", {"i": "0:4"})
    tasklet = state.add_tasklet("produce", {"value_in"}, {"value_out"}, "value_out = value_in")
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


def _apply(fixture: _Fixture) -> int:
    return gtx_transformations.gt_exchange_halo_in_place(fixture.sdfg)


def _assert_unchanged(fixture: _Fixture) -> None:
    assert "temporary" in fixture.sdfg.arrays
    (in_edge, out_edge) = fixture.exchange.field_edges(fixture.state)[0]
    assert in_edge.src is fixture.input_node
    assert out_edge.dst is fixture.output_node
    assert in_edge.data.data != out_edge.data.data


def test_exchange_in_place() -> None:
    fixture = _make_sdfg()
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


def test_non_transient_output_control() -> None:
    fixture = _make_sdfg(output_transient=False)
    assert _apply(fixture) == 0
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


def test_undefined_offset_symbol() -> None:
    fixture = _make_sdfg()
    fixture.exchange.owned_offsets = (dace.symbolic.pystr_to_symbolic("offset"),)
    assert gtx_transformations.gt_exchange_halo_in_place(fixture.sdfg, validate=False) == 0
    _assert_unchanged(fixture)


def test_symbolic_offset_must_be_defined() -> None:
    fixture = _make_sdfg()
    fixture.sdfg.add_symbol("offset", dace.int64)
    fixture.exchange.owned_offsets = (dace.symbolic.pystr_to_symbolic("offset"),)
    assert _apply(fixture) == 1
    (in_edge, _) = fixture.exchange.field_edges(fixture.state)[0]
    assert str(in_edge.data.src_subset) == "offset:offset + 4"
