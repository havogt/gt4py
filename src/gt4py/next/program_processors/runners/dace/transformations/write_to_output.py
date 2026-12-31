# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dace
from dace import subsets as dace_sbs, symbolic as dace_sym
from dace.sdfg import graph as dace_graph, nodes as dace_nodes, state as dace_state

from gt4py.next.program_processors.runners.dace.transformations import (
    halo_exchange_in_place as in_place,
    strides,
    utils,
)


def gt_write_to_output(
    sdfg: dace.SDFG,
    validate: bool = True,
    validate_all: bool = False,
) -> int:
    """Replace transients that are copied to a non-transient array by a part of that array.

    A transient is replaced in all states and the copy is removed. It must be copied as a
    whole and must not be written after the copy. The part of the array that it is copied to
    must not be written by anything else and not be read before the copy. Only the top level
    of `sdfg` is processed. If a transient has several such copies only one is removed, the
    others then read from the non-transient array.

    Returns:
        The number of transients that were replaced.
    """
    if not _is_sequence(sdfg):
        return 0

    copies = sorted(
        (
            (state, edge)
            for state in sdfg.nodes()
            if isinstance(state, dace.SDFGState)
            for edge in state.edges()
            if isinstance(edge.src, dace_nodes.AccessNode)
            and isinstance(edge.dst, dace_nodes.AccessNode)
            and not edge.data.is_empty()
            and edge.src.desc(sdfg).transient
            and not edge.dst.desc(sdfg).transient
        ),
        key=lambda item: (item[1].src.data, item[1].dst.data, item[0].label, str(item[1].data)),
    )
    replaced: set[str] = set()
    for state, copy_edge in copies:
        if copy_edge.src.data in replaced:
            continue
        offsets = _check_copy(sdfg, state, copy_edge)
        if offsets is not None:
            replaced.add(copy_edge.src.data)
            _apply(sdfg, state, copy_edge, offsets)

    if validate or validate_all:
        sdfg.validate()
    return len(replaced)


def _is_sequence(sdfg: dace.SDFG) -> bool:
    """Check that all blocks at the top level are executed exactly once, one after the other."""
    return (
        all(sdfg.in_degree(block) <= 1 and sdfg.out_degree(block) <= 1 for block in sdfg.nodes())
        and all(edge.data.is_unconditional() for edge in sdfg.edges())
        and not any(
            isinstance(block, dace_state.ReturnBlock) for block in sdfg.all_control_flow_blocks()
        )
    )


def _check_copy(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    copy_edge: dace_graph.MultiConnectorEdge,
) -> tuple[dace_sym.SymbolicType, ...] | None:
    """Return the position of the transient inside of the output, or `None` if not applicable."""
    old_node, output_node = copy_edge.src, copy_edge.dst
    old_data, output_data = old_node.data, output_node.data
    old_desc = old_node.desc(sdfg)

    if not in_place.is_replaceable_by(old_desc, output_node.desc(sdfg)):
        return None
    # The content of other transients may be kept between two calls.
    if old_desc.lifetime is not dace.AllocationLifetime.Scope:
        return None
    if any(in_place.is_non_data_use(sdfg, data) for data in (old_data, output_data)):
        return None

    memlet = copy_edge.data
    if memlet.wcr is not None or memlet.dynamic or memlet.allow_oob:
        return None
    src_subset = memlet.get_src_subset(copy_edge, state)
    dst_subset = memlet.get_dst_subset(copy_edge, state)
    if not (
        isinstance(src_subset, dace_sbs.Range)
        and isinstance(dst_subset, dace_sbs.Range)
        and all(step == 1 for _, _, step in [*src_subset.ranges, *dst_subset.ranges])
        and _is_equal(src_subset.size(), old_desc.shape)
        and _is_equal(dst_subset.size(), old_desc.shape)
    ):
        return None
    offsets = tuple(dst_subset.min_element())

    for other_state in sdfg.states():
        for node in other_state.data_nodes():
            if node.data != old_data:
                continue
            if other_state.entry_node(node) is not None:
                return None
            is_written = any(not edge.data.is_empty() for edge in other_state.in_edges(node))
            is_before_copy = (
                utils.is_reachable(node, old_node, state)
                if other_state is state
                else state in in_place.following_states(other_state)
            )
            if is_written and not is_before_copy:
                return None
            if not all(
                in_place.can_reroute_edge(
                    other_state,
                    edge,
                    is_producer_edge=edge.dst is node,
                    new_data=output_data,
                    offsets=offsets,
                )
                for edge in other_state.all_edges(node)
                if edge is not copy_edge and not edge.data.is_empty()
            ):
                return None

    if not in_place.can_write_early(state, copy_edge):
        return None
    return offsets


def _is_equal(
    first: list[dace_sym.SymbolicType], second: list[dace_sym.SymbolicType] | tuple
) -> bool:
    return len(first) == len(second) and all(
        dace_sym.simplify(a - b) == 0 for a, b in zip(first, second, strict=True)
    )


def _apply(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    copy_edge: dace_graph.MultiConnectorEdge,
    offsets: tuple[dace_sym.SymbolicType, ...],
) -> None:
    old_node, output_node = copy_edge.src, copy_edge.dst
    old_data, output_data = old_node.data, output_node.data
    state.remove_edge(copy_edge)
    # If there is another path it keeps the order, and merging would create a cycle.
    merge_nodes = not utils.is_reachable(old_node, output_node, state)

    for other_state in sdfg.states():
        for node in list(other_state.data_nodes()):
            if node.data == old_data:
                new_node = (
                    output_node
                    if node is old_node and merge_nodes
                    else other_state.add_access(output_data)
                )
                in_place.replace_access_node(other_state, node, new_node, offsets)
    if state.degree(output_node) == 0:
        state.remove_node(output_node)

    sdfg.remove_data(old_data, validate=False)
    strides.gt_propagate_strides_of(sdfg, output_data)
