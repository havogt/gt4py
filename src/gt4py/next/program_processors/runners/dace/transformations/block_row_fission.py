# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Split the maps inside a block loop into one map per independent output.

A map that writes several outputs from dataflow that shares nothing but the map's inputs
interleaves one store stream per output. On CPUs that skip the read-for-ownership of a cache
line only for a stream of full-line stores, this costs a read of every output line. One map
per output writes each output line in one burst.
"""

from __future__ import annotations

import copy

import dace
from dace.sdfg import nodes as dace_nodes
from dace.transformation import dataflow as dace_dataflow


_TILE_PREFIX = "__blk"


def gt_split_block_rows_by_output(sdfg: dace.SDFG, per_level: bool = True) -> int:
    """Split every map directly inside a block loop along its independent components.

    Args:
        sdfg: The SDFG to modify in place, nested SDFGs included.
        per_level: Split inside the vertical loop, so that every vertical level of a block
            writes its outputs one after the other. Otherwise each output of the whole
            block is written before the next one.

    Returns:
        The number of maps that were added.
    """
    added = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for block in [n for n in state.nodes() if _is_block_loop(state, n)]:
                inner = [
                    n for n in state.scope_children()[block] if isinstance(n, dace_nodes.MapEntry)
                ]
                for map_entry in inner:
                    if len(_components(state, map_entry)) < 2 or _has_dynamic_inputs(map_entry):
                        continue
                    if per_level and len(map_entry.map.params) > 1:
                        map_entry = _expand_vertical(nsdfg, state, map_entry)
                    added += _split(state, map_entry)
    return added


def _is_block_loop(state: dace.SDFGState, node: dace_nodes.Node) -> bool:
    return (
        isinstance(node, dace_nodes.MapEntry)
        and state.entry_node(node) is None
        and len(node.map.params) == 1
        and node.map.params[0].startswith(_TILE_PREFIX)
    )


def _has_dynamic_inputs(map_entry: dace_nodes.MapEntry) -> bool:
    return any(not c.startswith("IN_") for c in map_entry.in_connectors)


def _components(state: dace.SDFGState, map_entry: dace_nodes.MapEntry) -> list[set]:
    body = state.scope_subgraph(map_entry, include_entry=False, include_exit=False)
    parent = {n: n for n in body.nodes()}

    def find(n: dace_nodes.Node) -> dace_nodes.Node:
        while parent[n] is not n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for e in body.edges():
        parent[find(e.src)] = find(e.dst)
    groups: dict[dace_nodes.Node, set] = {}
    for n in body.nodes():
        groups.setdefault(find(n), set()).add(n)
    return list(groups.values())


def _expand_vertical(
    sdfg: dace.SDFG, state: dace.SDFGState, map_entry: dace_nodes.MapEntry
) -> dace_nodes.MapEntry:
    """Peel the first map dimension off as an outer map, return the inner map."""
    dace_dataflow.MapExpansion.apply_to(
        sdfg, options={"expansion_limit": 1}, map_entry=map_entry, verify=False
    )
    (inner,) = (n for n in state.scope_children()[map_entry] if isinstance(n, dace_nodes.MapEntry))
    return inner


def _split(state: dace.SDFGState, map_entry: dace_nodes.MapEntry) -> int:
    """Give every component of the map body but the first its own copy of the map."""
    map_exit = state.exit_node(map_entry)
    # the scope tree is not valid while a component is being moved
    parent_entry = state.entry_node(map_entry)
    parent_exit = state.exit_node(parent_entry)
    components = _components(state, map_entry)
    for i, component in enumerate(components[1:], start=1):
        new_map = copy.deepcopy(map_entry.map)
        new_map.label = f"{map_entry.map.label}_out{i}"
        new_entry, new_exit = dace_nodes.MapEntry(new_map), dace_nodes.MapExit(new_map)
        state.add_nodes_from([new_entry, new_exit])
        for edge in [e for e in state.out_edges(map_entry) if e.dst in component]:
            conn = edge.src_conn[len("OUT_") :] if edge.src_conn else None
            if conn is not None and f"IN_{conn}" not in new_entry.in_connectors:
                new_entry.add_in_connector(f"IN_{conn}")
                new_entry.add_out_connector(f"OUT_{conn}")
                for outer in state.in_edges_by_connector(map_entry, f"IN_{conn}"):
                    state.add_edge(
                        outer.src,
                        outer.src_conn,
                        new_entry,
                        f"IN_{conn}",
                        copy.deepcopy(outer.data),
                    )
            state.add_edge(new_entry, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        for edge in [e for e in state.in_edges(map_exit) if e.src in component]:
            conn = edge.dst_conn[len("IN_") :] if edge.dst_conn else None
            if conn is not None:
                new_exit.add_in_connector(f"IN_{conn}")
                new_exit.add_out_connector(f"OUT_{conn}")
                for outer in list(state.out_edges_by_connector(map_exit, f"OUT_{conn}")):
                    state.add_edge(new_exit, f"OUT_{conn}", outer.dst, outer.dst_conn, outer.data)
                    state.remove_edge(outer)
                map_exit.remove_in_connector(f"IN_{conn}")
                map_exit.remove_out_connector(f"OUT_{conn}")
            state.add_edge(edge.src, edge.src_conn, new_exit, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        if not state.in_edges(new_entry):
            state.add_nedge(parent_entry, new_entry, dace.Memlet())
        if not state.out_edges(new_exit):
            state.add_nedge(new_exit, parent_exit, dace.Memlet())
    for conn in list(map_entry.out_connectors):
        if not list(state.out_edges_by_connector(map_entry, conn)):
            for outer in list(state.in_edges_by_connector(map_entry, f"IN_{conn[len('OUT_') :]}")):
                state.remove_edge(outer)
            map_entry.remove_in_connector(f"IN_{conn[len('OUT_') :]}")
            map_entry.remove_out_connector(conn)
    return len(components) - 1
