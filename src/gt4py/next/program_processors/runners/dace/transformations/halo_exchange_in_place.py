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
    offsets: tuple[dace_sym.SymbolicType, ...]


def gt_exchange_halo_in_place(
    sdfg: dace.SDFG,
    validate: bool = True,
    validate_all: bool = False,
) -> int:
    """Write eligible produced fields directly into their halo-exchange output.

    The input must be a transient array, but not a view, that is only read by the exchange
    and only written in the state of the exchange, inside of the exchanged subset. The
    exchanged subset of the output must not be written by anything else and not be read
    before the exchange. Inside of a nested SDFG the output must also be a transient. A
    field is fully checked before any edge is changed.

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
    if not isinstance(in_edge.src, dace_nodes.AccessNode) or not isinstance(
        out_edge.dst, dace_nodes.AccessNode
    ):
        return None
    input_node, output_node = in_edge.src, out_edge.dst
    input_data, output_data = input_node.data, output_node.data
    # `single_use_data` only tells that there is no other access node.
    if input_data not in single_use_data or state.out_degree(input_node) != 1:
        return None

    input_desc = input_node.desc(sdfg)
    if not (input_desc.transient and is_replaceable_by(input_desc, output_node.desc(sdfg))):
        return None
    # Another connector of a nested SDFG can refer to the same data.
    if sdfg.parent is not None and not output_node.desc(sdfg).transient:
        return None
    if is_non_data_use(sdfg, output_data):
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
    if out_subset is None or in_subset is None or in_subset.dims() != len(owned_offset):
        return None
    offsets = tuple(
        out_start + owned_start - in_start
        for out_start, owned_start, in_start in zip(
            out_subset.min_element(), owned_offset, in_subset.min_element(), strict=True
        )
    )
    if in_edge.data.allow_oob or out_edge.data.allow_oob:
        return None

    producer_edges = state.in_edges(input_node)
    if not producer_edges:
        return None
    for edge in producer_edges:
        if isinstance(edge.src, gtx_library_nodes.HaloExchange) or not can_reroute_edge(
            state, edge, is_producer_edge=True, new_data=output_data, offsets=offsets
        ):
            return None
        if not _covers(in_subset, edge.data.dst_subset):
            return None
    if not can_write_early(state, out_edge):
        return None

    return _Candidate(state, input_node, output_node, offsets)


def is_replaceable_by(old_desc: dace_data.Data, new_desc: dace_data.Data) -> bool:
    """Check that accesses to `old_desc` can be turned into accesses to a part of `new_desc`."""
    return (
        isinstance(old_desc, dace_data.Array)
        and isinstance(new_desc, dace_data.Array)
        and not utils.is_view(old_desc, None)
        and not utils.is_view(new_desc, None)
        and old_desc.storage == new_desc.storage
        and old_desc.dtype == new_desc.dtype
        and len(old_desc.shape) == len(new_desc.shape)
    )


def can_write_early(state: dace.SDFGState, write_edge: dace_graph.MultiConnectorEdge) -> bool:
    """Check that nothing observes if the data of `write_edge` is written before `write_edge`.

    The destination of `write_edge` must be an access node. Nothing else may write to the
    same elements, and they may only be read after `write_edge`.
    """
    sdfg = state.sdfg
    node = write_edge.dst
    subset = write_edge.data.get_dst_subset(write_edge, state)
    # Otherwise the same subset can refer to different elements in other states.
    if subset is None or utils.gt_collect_symbols_written_in_sdfg(sdfg) & subset.free_symbols:
        return False

    def is_disjoint(other: dace_sbs.Subset | None) -> bool:
        return other is not None and dace_sbs.intersects(subset, other) is False

    states_after = following_states(state)
    for other_state in sdfg.states():
        for access in other_state.data_nodes():
            if access.data != node.data:
                continue
            if not all(
                is_disjoint(edge.data.get_dst_subset(edge, other_state))
                for edge in other_state.in_edges(access)
                if edge is not write_edge and not edge.data.is_empty()
            ):
                return False
            is_read_after = other_state in states_after or (
                other_state is state and utils.is_reachable(node, access, state)
            )
            if not is_read_after and not all(
                is_disjoint(edge.data.get_src_subset(edge, other_state))
                for edge in other_state.out_edges(access)
                if not edge.data.is_empty()
            ):
                return False
    return True


def can_reroute_edge(
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge,
    is_producer_edge: bool,
    new_data: str,
    offsets: Sequence[dace_sym.SymbolicType],
) -> bool:
    """Check that `replace_access_node()` supports `edge`.

    Args:
        state: The state that contains `edge`.
        edge: An edge that writes to, or reads from, the access node to replace.
        is_producer_edge: Whether `edge` writes to the access node to replace.
        new_data: The data that is used instead.
        offsets: The position of the old data inside of `new_data`.
    """
    sdfg = state.sdfg
    other, old_node, scope_node = (
        (edge.src, edge.dst, dace_nodes.MapExit)
        if is_producer_edge
        else (edge.dst, edge.src, dace_nodes.MapEntry)
    )
    if old_node.setzero:
        return False
    if isinstance(other, gtx_library_nodes.HaloExchange):
        if any(e.data.data == new_data for e in state.all_edges(other)):
            return False
    elif not isinstance(
        other, (dace_nodes.AccessNode, dace_nodes.Tasklet, dace_nodes.NestedSDFG, scope_node)
    ):
        return False
    offset_symbols = _symbols_of(offsets)

    for memlet_tree in state.memlet_tree(edge).traverse_children(include_self=True):
        tree_edge = memlet_tree.edge
        memlet = tree_edge.data
        subset = (
            memlet.get_dst_subset(tree_edge, state)
            if is_producer_edge
            else memlet.get_src_subset(tree_edge, state)
        )
        if subset is None or memlet.wcr is not None or memlet.allow_oob:
            return False
        node, conn = (
            (tree_edge.src, tree_edge.src_conn)
            if is_producer_edge
            else (tree_edge.dst, tree_edge.dst_conn)
        )
        # The direction of a memlet between two nodes of the same data is ambiguous.
        if isinstance(node, dace_nodes.AccessNode) and (
            node.data in (old_node.data, new_data) or utils.is_view(node, sdfg)
        ):
            return False
        if isinstance(node, scope_node) and not offset_symbols.isdisjoint(node.map.params):
            return False
        if isinstance(node, dace_nodes.NestedSDFG) and (
            conn is None
            or not _can_restate_nested_connector(node, conn, sdfg.arrays[new_data], offsets)
        ):
            return False
    return True


def _can_restate_nested_connector(
    node: dace_nodes.NestedSDFG,
    connector: str,
    new_desc: dace_data.Array,
    offsets: Sequence[dace_sym.SymbolicType],
) -> bool:
    nsdfg = node.sdfg
    if connector not in nsdfg.arrays:
        return False
    # The accesses would be shifted once for each direction.
    if connector in node.in_connectors and connector in node.out_connectors:
        return False
    old_desc = nsdfg.arrays[connector]
    if len(old_desc.shape) != len(new_desc.shape) or len(offsets) != len(new_desc.shape):
        return False
    return _can_pass_symbols(
        node, connector, {str(sym) for sym in new_desc.free_symbols} | _symbols_of(offsets)
    )


def _symbols_of(expressions: Sequence[dace_sym.SymbolicType]) -> set[str]:
    return {
        str(symbol)
        for expression in expressions
        if dace_sym.issymbolic(expression)
        for symbol in expression.free_symbols
    }


def _can_pass_symbols(node: dace_nodes.NestedSDFG, connector: str, symbols: set[str]) -> bool:
    """Check that `symbols` keep their meaning wherever the data of `connector` is accessed."""
    nsdfg = node.sdfg
    written_symbols = utils.gt_collect_symbols_written_in_sdfg(nsdfg)
    return all(
        symbol not in nsdfg.arrays
        and symbol not in written_symbols
        and str(node.symbol_mapping.get(symbol, symbol)) == symbol
        for symbol in symbols
    ) and all(
        _can_pass_symbols(inner_node, inner_connector, symbols)
        for state in nsdfg.states()
        for edge in state.edges()
        if edge.data.data == connector
        for inner_node, inner_connector in ((edge.src, edge.src_conn), (edge.dst, edge.dst_conn))
        if isinstance(inner_node, dace_nodes.NestedSDFG)
    )


def _covers(covering: dace_sbs.Range, covered: dace_sbs.Range) -> bool:
    if covering.dims() != covered.dims():
        return False
    return covering.covers(covered) is True


def is_non_data_use(sdfg: dace.SDFG, data: str) -> bool:
    """Check if `data` is used on an interstate edge or by a control flow region."""
    if any(data in edge.data.free_symbols for edge in sdfg.all_interstate_edges()):
        return True
    return any(
        data in region.used_symbols(all_symbols=True, with_contents=False)
        for region in sdfg.all_control_flow_regions()
    )


def following_states(state: dace.SDFGState) -> set[dace.SDFGState]:
    """Return all states that can be executed after `state`."""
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
    new_input = candidate.state.add_access(candidate.output_node.data)
    replace_access_node(candidate.state, candidate.input_node, new_input, candidate.offsets)
    sdfg.remove_data(candidate.input_node.data, validate=False)
    strides.gt_propagate_strides_from_access_node(sdfg, candidate.state, new_input)


def replace_access_node(
    state: dace.SDFGState,
    old_node: dace_nodes.AccessNode,
    new_node: dace_nodes.AccessNode,
    offsets: Sequence[dace_sym.SymbolicType],
) -> None:
    """Move all edges of `old_node` to `new_node` and remove `old_node`.

    The strides of the new data are not propagated.

    Args:
        state: The state that contains both nodes.
        old_node: The node to replace.
        new_node: The node that is used instead.
        offsets: The position of the data of `old_node` inside of the data of `new_node`.
    """
    sdfg = state.sdfg
    for is_producer_edge, edges in (
        (True, state.in_edges(old_node)),
        (False, state.out_edges(old_node)),
    ):
        for edge in edges:
            if edge.data.is_empty():
                src, dst = (edge.src, new_node) if is_producer_edge else (new_node, edge.dst)
                state.add_edge(src, edge.src_conn, dst, edge.dst_conn, dace.Memlet())
                continue
            new_edge = utils.reroute_edge(
                is_producer_edge=is_producer_edge,
                current_edge=edge,
                ss_offset=offsets,
                state=state,
                sdfg=sdfg,
                old_node=old_node,
                new_node=new_node,
            )
            utils.reconfigure_dataflow_after_rerouting(
                is_producer_edge=is_producer_edge,
                new_edge=new_edge,
                sdfg=sdfg,
                state=state,
                ss_offset=offsets,
                old_node=old_node,
                new_node=new_node,
            )
    state.remove_node(old_node)
