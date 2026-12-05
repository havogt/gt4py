# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Split the maps inside a block loop into one map per independent output.

A map that writes several outputs interleaves one store stream per output. On CPUs that skip
the read-for-ownership of a cache line only for a stream of full-line stores, this costs a read
of every output line. One map per output writes each output line in one burst.
"""

from __future__ import annotations

import copy

import dace
from dace import data as dace_data, subsets as dace_subsets
from dace.sdfg import graph as dace_graph, nodes as dace_nodes
from dace.transformation import dataflow as dace_dataflow


_TILE_PREFIX = "__blk"


def gt_split_block_rows_by_output(
    sdfg: dace.SDFG, per_level: bool = True, cut_shared: bool = False, cut_split: bool = False
) -> int:
    """Split every map directly inside a block loop along its independent components.

    Args:
        sdfg: The SDFG to modify in place, nested SDFGs included.
        per_level: Split inside the vertical loop, so that every vertical level of a block
            writes its outputs one after the other. Otherwise each output of the whole
            block is written before the next one.
        cut_shared: Also split dataflow that several outputs share, where it hands scalars to
            the dataflow of single outputs: those scalars become arrays over the iterations of
            the map (a block row with `per_level`, else the whole block), written by one map and
            read by the maps of the outputs. Maps of non-constant size are not cut, and neither
            are maps that split along independent components anyway.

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
                    if _has_dynamic_inputs(map_entry):
                        continue
                    split = len(_components(state, _body(state, map_entry))) > 1
                    plan = (
                        _plan_cut(nsdfg, state, map_entry)
                        if cut_shared and (cut_split or not split)
                        else {}
                    )
                    if plan and per_level and len(map_entry.map.params) > 1:
                        sizes = map_entry.map.range.size()[1:]
                    else:
                        sizes = map_entry.map.range.size()
                    if any(dace.symbolic.issymbolic(n) for n in sizes):
                        plan = {}
                    if not plan and not split:
                        continue
                    if per_level and len(map_entry.map.params) > 1:
                        map_entry = _expand_vertical(nsdfg, state, map_entry)
                    # the scope tree cannot be built from here on, until the cut arrays are routed
                    body = _body(state, map_entry)
                    parent_entry = state.entry_node(map_entry)
                    scope = (map_entry, state.exit_node(map_entry))
                    parent = (parent_entry, state.exit_node(parent_entry))
                    cuts = _cut(nsdfg, state, map_entry, body, plan)
                    placed = _split(state, scope, body, parent)
                    _reconnect(nsdfg, state, map_entry.map, cuts, placed)
                    added += len(set(placed.values())) - 1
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


def _body(state: dace.SDFGState, map_entry: dace_nodes.MapEntry) -> list[dace_nodes.Node]:
    return state.scope_subgraph(map_entry, include_entry=False, include_exit=False).nodes()


def _components(state: dace.SDFGState, body: list[dace_nodes.Node]) -> list[list[dace_nodes.Node]]:
    """The weakly connected components of `body`, in the order of their first node."""
    parent = {n: n for n in body}

    def find(n: dace_nodes.Node) -> dace_nodes.Node:
        while parent[n] is not n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for n in body:
        for e in state.out_edges(n):
            if e.dst in parent:
                parent[find(e.src)] = find(e.dst)
    groups: dict[dace_nodes.Node, list[dace_nodes.Node]] = {}
    for n in body:
        groups.setdefault(find(n), []).append(n)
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


_Scope = tuple[dace_nodes.MapEntry, dace_nodes.MapExit]


def _split(
    state: dace.SDFGState, scope: _Scope, body: list[dace_nodes.Node], parent: _Scope
) -> dict[dace_nodes.Node, _Scope]:
    """Give every component of the map body but the first its own copy of the map.

    Returns the map that each node of the body is in afterwards.
    """
    map_entry, map_exit = scope
    parent_entry, parent_exit = parent
    components = _components(state, body)
    placed = dict.fromkeys(components[0], scope)
    for i, component in enumerate(components[1:], start=1):
        new_map = copy.deepcopy(map_entry.map)
        new_map.label = f"{map_entry.map.label}_out{i}"
        new_entry, new_exit = dace_nodes.MapEntry(new_map), dace_nodes.MapExit(new_map)
        state.add_nodes_from([new_entry, new_exit])
        placed |= dict.fromkeys(component, (new_entry, new_exit))
        members = set(component)
        for edge in [e for e in state.out_edges(map_entry) if e.dst in members]:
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
        for edge in [e for e in state.in_edges(map_exit) if e.src in members]:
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
    if not state.in_edges(map_entry):
        state.add_nedge(parent_entry, map_entry, dace.Memlet())
    return placed


_Cut = tuple[
    str,
    str,
    dace_nodes.Tasklet,
    dace_subsets.Range,
    list[tuple[dace_nodes.Node, str | None, dace.Memlet]],
]


def _top(
    state: dace.SDFGState, map_entry: dace_nodes.MapEntry, node: dace_nodes.Node
) -> dace_nodes.Node:
    """The node of the map body's top level that `node` is, or whose scope holds it."""
    if isinstance(node, dace_nodes.ExitNode):
        node = state.entry_node(node)
    while (parent := state.entry_node(node)) is not map_entry:
        node = parent
    return node


def _plan_cut(
    sdfg: dace.SDFG, state: dace.SDFGState, map_entry: dace_nodes.MapEntry
) -> dict[dace_nodes.AccessNode, list[dace_graph.MultiConnectorEdge[dace.Memlet]]]:
    """The scalars through which shared dataflow feeds the dataflow of one output.

    Returns, for each such scalar, its edges into the dataflow of single outputs; nothing if
    shared dataflow feeds them in any other way.
    """
    map_exit = state.exit_node(map_entry)
    body = state.scope_subgraph(map_entry, include_entry=False, include_exit=False)
    preds: dict[dace_nodes.Node, set[dace_nodes.Node]] = {}
    for e in body.edges():
        src, dst = _top(state, map_entry, e.src), _top(state, map_entry, e.dst)
        if src is not dst:
            preds.setdefault(dst, set()).add(src)
    feeds: dict[dace_nodes.Node, set[str]] = {}
    for e in state.in_edges(map_exit):
        stack = [_top(state, map_entry, e.src)]
        while stack:
            node = stack.pop()
            if e.data.data in feeds.setdefault(node, set()):
                continue
            feeds[node].add(e.data.data)
            stack.extend(preds.get(node, ()))
    plan: dict[dace_nodes.AccessNode, list[dace_graph.MultiConnectorEdge[dace.Memlet]]] = {}
    for e in body.edges():
        src, dst = _top(state, map_entry, e.src), _top(state, map_entry, e.dst)
        if len(feeds.get(src, ())) < 2 or len(feeds.get(dst, ())) != 1:
            continue
        if not (
            e.src is src
            and isinstance(src, dace_nodes.AccessNode)
            and isinstance(sdfg.arrays[src.data], dace_data.Scalar)
        ):
            return {}
        plan.setdefault(src, []).append(e)
    return plan


def _cut(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    map_entry: dace_nodes.MapEntry,
    body: list[dace_nodes.Node],
    plan: dict[dace_nodes.AccessNode, list[dace_graph.MultiConnectorEdge[dace.Memlet]]],
) -> list[_Cut]:
    """Copy each planned scalar into an array over the map, detach its edges to single outputs.

    Returns, for each scalar, its name, the name of its array, the tasklet that copies it, the
    element of the array that an iteration of the map writes, and the detached edges. The nodes
    that are added are appended to `body`.
    """
    if not plan:
        return []
    cell = dace_subsets.Range.from_string(
        ", ".join(
            f"{param} - ({begin})"
            for param, (begin, _, _) in zip(map_entry.map.params, map_entry.map.range.ranges)
        )
    )
    cuts = []
    for node, edges in plan.items():
        name, _ = sdfg.add_array(
            f"{node.data}_row",
            tuple(map_entry.map.range.size()),
            sdfg.arrays[node.data].dtype,
            transient=True,
            find_new_name=True,
        )
        tasklet = state.add_tasklet(f"copy_{name}", {"__inp"}, {"__out"}, "__out = __inp")
        state.add_edge(node, None, tasklet, "__inp", dace.Memlet(data=node.data, subset="0"))
        body.append(tasklet)
        consumers = [(e.dst, e.dst_conn, e.data) for e in edges]
        for e in edges:
            state.remove_edge(e)
        cuts.append((node.data, name, tasklet, cell, consumers))
    return cuts


def _reconnect(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    template: dace_nodes.Map,
    cuts: list[_Cut],
    placed: dict[dace_nodes.Node, _Scope],
) -> None:
    """Route each cut array out of the map that writes it into the maps that read it.

    Every reader gets the element of its iteration copied back into a scalar of its own: a
    nested SDFG cannot read a scalar connector from an array.
    """
    for scalar, name, tasklet, cell, consumers in cuts:
        whole = f"{name}[{', '.join(f'0:{n}' for n in template.range.size())}]"
        writer = placed[tasklet][1]
        readers = [placed[dst][0] for dst, _, _ in consumers]
        writer.add_in_connector(f"IN_{name}")
        writer.add_out_connector(f"OUT_{name}")
        outer = state.add_access(name)
        # straight from the tasklet: an access node of the array inside the map would be copied
        # to the start of the array outside
        state.add_edge(
            tasklet,
            "__out",
            writer,
            f"IN_{name}",
            dace.Memlet(data=name, subset=copy.deepcopy(cell)),
        )
        state.add_edge(writer, f"OUT_{name}", outer, None, dace.Memlet(whole))
        for (dst, dst_conn, memlet), reader in zip(consumers, readers):
            if f"IN_{name}" not in reader.in_connectors:
                reader.add_in_connector(f"IN_{name}")
                reader.add_out_connector(f"OUT_{name}")
                state.add_edge(outer, None, reader, f"IN_{name}", dace.Memlet(whole))
            local, _ = sdfg.add_scalar(
                f"{scalar}_cell", sdfg.arrays[name].dtype, transient=True, find_new_name=True
            )
            tasklet = state.add_tasklet(f"copy_{local}", {"__inp"}, {"__out"}, "__out = __inp")
            state.add_edge(
                reader,
                f"OUT_{name}",
                tasklet,
                "__inp",
                dace.Memlet(data=name, subset=copy.deepcopy(cell)),
            )
            local_node = state.add_access(local)
            state.add_edge(tasklet, "__out", local_node, None, dace.Memlet(data=local, subset="0"))
            if memlet.data == scalar:
                memlet.data = local
            state.add_edge(local_node, None, dst, dst_conn, memlet)
