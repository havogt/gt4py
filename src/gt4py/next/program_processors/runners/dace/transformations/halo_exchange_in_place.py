# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import dace
from dace import data as dace_data, subsets as dace_sbs, symbolic as dace_sym
from dace.sdfg import graph as dace_graph, nodes as dace_nodes
from dace.transformation.passes import analysis as dace_analysis

from gt4py.next.program_processors.runners.dace import library_nodes as gtx_library_nodes
from gt4py.next.program_processors.runners.dace.transformations import strides, utils


@dataclasses.dataclass(frozen=True)
class _Candidate:
    state: dace.SDFGState
    input_node: dace_nodes.AccessNode
    output_node: dace_nodes.AccessNode
    input_edge: dace_graph.MultiConnectorEdge
    producer_edges: tuple[dace_graph.MultiConnectorEdge, ...]
    offsets: tuple[dace_sym.SymbolicType, ...]


def gt_exchange_halo_in_place(
    sdfg: dace.SDFG,
    validate: bool = True,
    validate_all: bool = False,
) -> int:
    """Write eligible produced fields directly into their halo-exchange output.

    Both input and output of an exchanged field must be unique among the fields of
    that exchange. The input must be a single-use, non-view transient array that is
    covered by supported producers. The output must have no other writers, and no
    reads before the exchange. Producers must write the input in the exchange's
    state. Exchanges inside maps and loop regions are ignored. A candidate is fully
    checked before any edge is changed.

    Returns:
        The number of exchanged fields that were converted.
    """
    single_use_data = dace_analysis.FindSingleUseData().apply_pass(sdfg, None)
    candidates: list[_Candidate] = []
    # Symbolic coverage must not rely on symbols being positive.
    with dace.config.temporary_config():
        dace.Config.set("optimizer", "symbolic_positive", value=False)
        for nsdfg, state, exchange, field_index in _exchange_fields(sdfg):
            edges = list(state.in_edges_by_connector(exchange, exchange.input_conn(field_index)))
            out_edges = list(
                state.out_edges_by_connector(exchange, exchange.output_conn(field_index))
            )
            if len(edges) != 1 or len(out_edges) != 1:
                continue
            candidate = _check_field(
                nsdfg,
                state,
                exchange,
                field_index,
                edges[0],
                out_edges[0],
                single_use_data[nsdfg],
            )
            if candidate is not None:
                candidates.append(candidate)

        for candidate in candidates:
            _apply(candidate, sdfg=candidate.state.sdfg)

    if validate or validate_all:
        sdfg.validate()
    return len(candidates)


def _exchange_fields(
    sdfg: dace.SDFG,
) -> list[tuple[dace.SDFG, dace.SDFGState, gtx_library_nodes.HaloExchange, int]]:
    fields = [
        (nsdfg, state, node, i)
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for node in state.nodes()
        if isinstance(node, gtx_library_nodes.HaloExchange)
        for i in range(len(node.dims))
    ]
    return sorted(
        fields,
        key=lambda item: (item[2].exchange_id, item[0].name, item[1].label, item[2].label, item[3]),
    )


def _check_field(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    exchange: gtx_library_nodes.HaloExchange,
    field_index: int,
    in_edge: dace_graph.MultiConnectorEdge,
    out_edge: dace_graph.MultiConnectorEdge,
    single_use_data: set[str],
) -> _Candidate | None:
    if state.scope_dict()[exchange] is not None:
        return None
    parent = state.parent_graph
    while parent.parent_graph is not None:
        if isinstance(parent, dace.sdfg.state.LoopRegion):
            return None
        parent = parent.parent_graph

    if not isinstance(in_edge.src, dace_nodes.AccessNode) or not isinstance(
        out_edge.dst, dace_nodes.AccessNode
    ):
        return None
    input_node, output_node = in_edge.src, out_edge.dst
    input_data, output_data = input_node.data, output_node.data
    if input_data not in single_use_data:
        return None

    other_field_data = {
        edge.data.data
        for i, (other_in, other_out) in enumerate(exchange.field_edges(state))
        if i != field_index
        for edge in (other_in, other_out)
    }
    if input_data == output_data or not {input_data, output_data}.isdisjoint(other_field_data):
        return None

    input_desc, output_desc = input_node.desc(sdfg), output_node.desc(sdfg)
    if not (
        isinstance(input_desc, dace_data.Array)
        and isinstance(output_desc, dace_data.Array)
        and not utils.is_view(input_desc, None)
        and not utils.is_view(output_desc, None)
        and input_desc.transient
        and output_desc.transient
        and input_desc.storage == output_desc.storage
        and input_desc.dtype == output_desc.dtype
        and len(input_desc.shape) == len(output_desc.shape)
        and out_edge.data.get_dst_subset(out_edge, state) is not None
    ):
        return None
    if _is_non_data_use(sdfg, output_data) or state.in_degree(output_node) != 1:
        return None

    owned_offset = list(exchange.owned_offsets)[
        sum(len(dims) for dims in exchange.dims[:field_index]) : sum(
            len(dims) for dims in exchange.dims[: field_index + 1]
        )
    ]
    if len(owned_offset) != len(input_desc.shape):
        return None

    in_subset = in_edge.data.get_src_subset(in_edge, state)
    out_subset = out_edge.data.get_dst_subset(out_edge, state)
    if in_subset is None or in_subset.dims() != len(owned_offset):
        return None
    full_input = dace_sbs.Range.from_array(input_desc)
    if not (_covers(full_input, in_subset) and _covers(in_subset, full_input)):
        return None
    offsets = tuple(
        out_start + owned_start - in_start
        for out_start, owned_start, in_start in zip(
            out_subset.min_element(), owned_offset, in_subset.min_element(), strict=True
        )
    )
    if not _symbols_are_defined(sdfg, offsets):
        return None
    if in_edge.data.allow_oob or out_edge.data.allow_oob:
        return None

    producer_edges = tuple(
        sorted(
            state.in_edges(input_node),
            key=lambda edge: (
                edge.src.label,
                edge.src_conn or "",
                str(edge.data.dst_subset),
            ),
        )
    )
    if not producer_edges or not _check_producers(
        state, producer_edges, output_node.desc(sdfg), offsets
    ):
        return None
    produced = [edge.data.dst_subset for edge in producer_edges]
    if any(subset is None for subset in produced):
        return None
    if any(not _covers(in_subset, subset) for subset in produced):
        return None

    following_states = _following_states(state)
    for other_state in sdfg.states():
        for access in other_state.data_nodes():
            if access.data != output_data or (other_state is state and access is output_node):
                continue
            if other_state.in_degree(access) != 0 or other_state not in following_states:
                return None

    return _Candidate(state, input_node, output_node, in_edge, producer_edges, offsets)


def _check_producers(
    state: dace.SDFGState,
    producer_edges: Sequence[dace_graph.MultiConnectorEdge],
    output_desc: dace_data.Array,
    offsets: tuple[dace_sym.SymbolicType, ...],
) -> bool:
    supported = (
        dace_nodes.AccessNode,
        dace_nodes.MapExit,
        dace_nodes.NestedSDFG,
        dace_nodes.Tasklet,
    )
    if any(not isinstance(edge.src, supported) for edge in producer_edges):
        return False
    if any(edge.data.wcr is not None or edge.data.allow_oob for edge in producer_edges):
        return False

    new_desc = output_desc
    for edge in producer_edges:
        if isinstance(edge.src, dace_nodes.NestedSDFG):
            if edge.src_conn is None or not _can_restate_nested_connector(
                edge.src, edge.src_conn, new_desc, offsets
            ):
                return False
        elif isinstance(edge.src, dace_nodes.MapExit):
            for memlet_tree in state.memlet_tree(edge).traverse_children(include_self=False):
                tree_edge = memlet_tree.edge
                if (
                    tree_edge.data.dst_subset is None
                    or tree_edge.data.wcr is not None
                    or tree_edge.data.allow_oob
                ):
                    return False
                if isinstance(tree_edge.src, dace_nodes.NestedSDFG) and (
                    tree_edge.src_conn is None
                    or not _can_restate_nested_connector(
                        tree_edge.src, tree_edge.src_conn, new_desc, offsets
                    )
                ):
                    return False
    return True


def _can_restate_nested_connector(
    node: dace_nodes.NestedSDFG,
    connector: str,
    new_desc: dace_data.Array,
    offsets: tuple[dace_sym.SymbolicType, ...],
) -> bool:
    nsdfg = node.sdfg
    if connector not in nsdfg.arrays:
        return False
    old_desc = nsdfg.arrays[connector]
    if len(old_desc.shape) != len(new_desc.shape) or len(offsets) != len(new_desc.shape):
        return False
    passed_symbols = {str(symbol) for symbol in new_desc.free_symbols}
    passed_symbols.update(
        str(symbol)
        for offset in offsets
        if dace_sym.issymbolic(offset)
        for symbol in offset.free_symbols
    )
    written_symbols = utils.gt_collect_symbols_written_in_sdfg(nsdfg)
    return all(
        symbol not in nsdfg.arrays
        and symbol not in written_symbols
        and str(node.symbol_mapping.get(symbol, symbol)) == symbol
        for symbol in passed_symbols
    )


def _covers(covering: dace_sbs.Range, covered: dace_sbs.Range) -> bool:
    if covering.dims() != covered.dims():
        return False
    return covering.covers(covered) is True


def _symbols_are_defined(sdfg: dace.SDFG, expressions: Sequence[dace_sym.SymbolicType]) -> bool:
    defined = set(sdfg.symbols) | set(sdfg.constants_prop)
    return all(
        str(symbol) in defined
        for expression in expressions
        if dace_sym.issymbolic(expression)
        for symbol in expression.free_symbols
    )


def _is_non_data_use(sdfg: dace.SDFG, data: str) -> bool:
    if any(data in edge.data.free_symbols for edge in sdfg.all_interstate_edges()):
        return True
    return any(
        data in region.used_symbols(all_symbols=True, with_contents=False)
        for region in sdfg.all_control_flow_regions()
    )


def _following_states(state: dace.SDFGState) -> set[dace.SDFGState]:
    result: set[dace.SDFGState] = set()
    pending = [state]
    while pending:
        current = pending.pop()
        for successor in utils.find_successor_state(current):
            if successor not in result:
                result.add(successor)
                pending.append(successor)
    return result


def _apply(candidate: _Candidate, sdfg: dace.SDFG) -> None:
    state = candidate.state
    new_input = state.add_access(candidate.output_node.data)
    reconfigured: set[tuple[dace_nodes.Node, str | None]] = set()
    for producer_edge in candidate.producer_edges:
        new_edge = utils.reroute_edge(
            is_producer_edge=True,
            current_edge=producer_edge,
            ss_offset=candidate.offsets,
            state=state,
            sdfg=sdfg,
            old_node=candidate.input_node,
            new_node=new_input,
        )
        producer = (producer_edge.src, producer_edge.src_conn)
        if producer not in reconfigured:
            utils.reconfigure_dataflow_after_rerouting(
                is_producer_edge=True,
                new_edge=new_edge,
                sdfg=sdfg,
                state=state,
                ss_offset=candidate.offsets,
                old_node=candidate.input_node,
                new_node=new_input,
            )
            reconfigured.add(producer)

    new_input_edge = utils.reroute_edge(
        is_producer_edge=False,
        current_edge=candidate.input_edge,
        ss_offset=candidate.offsets,
        state=state,
        sdfg=sdfg,
        old_node=candidate.input_node,
        new_node=new_input,
    )
    utils.reconfigure_dataflow_after_rerouting(
        is_producer_edge=False,
        new_edge=new_input_edge,
        sdfg=sdfg,
        state=state,
        ss_offset=candidate.offsets,
        old_node=candidate.input_node,
        new_node=new_input,
    )
    state.remove_node(candidate.input_node)
    sdfg.remove_data(candidate.input_node.data, validate=False)
    strides.gt_propagate_strides_from_access_node(sdfg, state, new_input)
