# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Run the scans inside a block loop with the columns of the block as the innermost loop.

Inside a block loop a scan runs the vertical loop of one column after the other: every level
waits for the previous level of the same column, and consecutive levels are a block apart in
memory. With the vertical loop outside and the columns inside, the columns of a block are
independent lanes that read consecutive memory.
"""

from __future__ import annotations

import copy
from typing import Any

import dace
import sympy
from dace import data as dace_data, subsets as dace_subsets
from dace.sdfg import nodes as dace_nodes, propagation as dace_propagation
from dace.sdfg.state import LoopRegion

from .block_row_fission import _is_block_loop


def gt_interchange_block_scans(sdfg: dace.SDFG) -> int:
    """Move the column map of every scan in a block loop into the scan's vertical loop.

    The scan is a nested SDFG alone in a map over the columns of the block, apart from tasklets
    that compute its initial state. Its states hold tasklets and access nodes only. Afterwards
    the nested SDFG sits directly in the block loop: every state with tasklets runs them in a map
    over the columns of the block, and the scalars that live across states become arrays over
    the block.

    Args:
        sdfg: The SDFG to modify in place, nested SDFGs included.

    Returns:
        The number of scans that were interchanged.
    """
    count = 0
    for nsdfg in list(sdfg.all_sdfgs_recursive()):
        for state in nsdfg.states():
            for block in [n for n in state.nodes() if _is_block_loop(state, n)]:
                inner = [
                    n for n in state.scope_children()[block] if isinstance(n, dace_nodes.MapEntry)
                ]
                for map_entry in inner:
                    scan = _match(nsdfg, state, map_entry)
                    if scan is not None:
                        _interchange(nsdfg, state, block, map_entry, scan)
                        count += 1
    return count


def _match(
    sdfg: dace.SDFG, state: dace.SDFGState, map_entry: dace_nodes.MapEntry
) -> dace_nodes.NestedSDFG | None:
    if len(map_entry.map.params) != 1:
        return None
    param = map_entry.map.params[0]
    map_exit = state.exit_node(map_entry)
    body = [n for n in state.scope_children()[map_entry] if n is not map_exit]
    nested = [n for n in body if isinstance(n, dace_nodes.NestedSDFG)]
    if len(nested) != 1 or any(
        not isinstance(n, (dace_nodes.Tasklet, dace_nodes.AccessNode))
        for n in body
        if n is not nested[0]
    ):
        return None
    (scan,) = nested
    if str(scan.symbol_mapping.get(param)) != param:
        return None
    if any(e.dst is not map_exit for e in state.out_edges(scan)):
        return None
    init = set()
    for e in state.in_edges(scan):
        if e.src is map_entry:
            if param in e.data.free_symbols and isinstance(
                scan.sdfg.arrays[e.dst_conn], dace_data.Scalar
            ):
                return None
        elif _is_init(sdfg, state, e.src):
            init.add(e.dst_conn)
        else:
            return None
    for block in scan.sdfg.all_control_flow_blocks():
        if isinstance(block, LoopRegion):
            code = [block.loop_condition, block.init_statement, block.update_statement]
            if any(c is not None and param in c.get_free_symbols() for c in code):
                return None
        elif not isinstance(block, dace.SDFGState) or any(
            not isinstance(n, (dace_nodes.Tasklet, dace_nodes.AccessNode)) for n in block.nodes()
        ):
            return None
    if any(param in e.data.free_symbols for e in scan.sdfg.all_interstate_edges()):
        return None
    expanded = _expanded(scan.sdfg, init)
    for inner in scan.sdfg.states():
        for e in inner.edges():
            if (
                isinstance(e.src, dace_nodes.AccessNode)
                and isinstance(e.dst, dace_nodes.AccessNode)
                and not {e.src.data, e.dst.data} <= expanded
            ):
                return None
    return scan


def _is_init(sdfg: dace.SDFG, state: dace.SDFGState, node: dace_nodes.Node) -> bool:
    """Whether `node` is a scalar that one tasklet of the map writes for the scan alone."""
    return (
        isinstance(node, dace_nodes.AccessNode)
        and isinstance(sdfg.arrays[node.data], dace_data.Scalar)
        and sdfg.arrays[node.data].transient
        and state.in_degree(node) == 1
        and state.out_degree(node) == 1
        and isinstance(state.in_edges(node)[0].src, dace_nodes.Tasklet)
    )


def _expanded(sdfg: dace.SDFG, connectors: set[str]) -> set[str]:
    """`connectors` and the transient scalars that hold a value across states or iterations."""
    states: dict[str, set[dace.SDFGState]] = {}
    read_first: set[str] = set()
    for state in sdfg.states():
        for node in state.data_nodes():
            states.setdefault(node.data, set()).add(state)
            if state.in_degree(node) == 0:
                read_first.add(node.data)
    return {
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, dace_data.Scalar)
        and (
            name in connectors
            or (desc.transient and (len(states.get(name, ())) > 1 or name in read_first))
        )
    }


def _interchange(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    block: dace_nodes.MapEntry,
    map_entry: dace_nodes.MapEntry,
    scan: dace_nodes.NestedSDFG,
) -> None:
    param = map_entry.map.params[0]
    (block_param,) = block.map.params
    width = block.map.range.ranges[0][2]
    column = dace_subsets.Range.from_string(f"{param} - {block_param}")
    whole = dace_subsets.Range.from_string(f"0:{width}")
    map_exit = state.exit_node(map_entry)
    block_exit = state.exit_node(block)
    defined = state.symbols_defined_at(scan)
    rows = _route_init(sdfg, state, map_entry, scan, width, column)

    for e in state.in_edges(scan):
        if e.src is map_entry and e.data.is_empty():
            state.remove_edge(e)
        elif e.src is map_entry:
            (outer,) = state.in_edges_by_connector(map_entry, "IN_" + e.src_conn[len("OUT_") :])
            state.add_edge(outer.src, outer.src_conn, scan, e.dst_conn, copy.deepcopy(outer.data))
            state.remove_edge(e)
    for e in state.out_edges(scan):
        (outer,) = state.out_edges_by_connector(map_exit, "OUT_" + e.dst_conn[len("IN_") :])
        state.add_edge(scan, e.src_conn, outer.dst, outer.dst_conn, copy.deepcopy(outer.data))
        state.remove_edge(e)
    _drop_unused_connectors(state, map_entry, map_exit)
    if all(n is map_exit for n in state.scope_children()[map_entry]):
        state.remove_nodes_from([map_entry, map_exit])
    elif not state.in_edges(map_entry):
        state.add_nedge(block, map_entry, dace.Memlet())
    if not state.in_edges(scan):
        state.add_nedge(block, scan, dace.Memlet())
    if not state.out_edges(scan):
        state.add_nedge(scan, block_exit, dace.Memlet())

    del scan.symbol_mapping[param]
    if param in scan.sdfg.symbols:
        scan.sdfg.remove_symbol(param)
    for sym in map(str, block.map.range.free_symbols | map_entry.map.range.free_symbols):
        if sym not in scan.symbol_mapping:
            scan.symbol_mapping[sym] = sym
            scan.sdfg.add_symbol(sym, defined.get(sym, dace.int64))
    if block_param not in scan.symbol_mapping:
        scan.symbol_mapping[block_param] = block_param
        scan.sdfg.add_symbol(block_param, defined.get(block_param, dace.int64))
    if _is_aligned(block.map.range.ranges[0][0], width) and _within_block(
        map_entry.map.range.ranges[0], block_param, width
    ):
        _index_blocks_by_block(scan, param, block_param, width)
    _vectorize_states(scan.sdfg, rows, map_entry.map, width, column, whole)


def _is_aligned(value: Any, width: int) -> bool:
    coeff, rest = dace.symbolic.pystr_to_symbolic(value).as_coeff_Mul()
    return (
        coeff.is_Integer
        and int(coeff) % width == 0
        and (rest == 1 or isinstance(rest, dace.symbolic.int_floor))
    )


def _within_block(rng: tuple, block_param: str, width: int) -> bool:
    begin, end, _ = rng
    first, last = f"{block_param}", f"{block_param} + {width - 1}"
    return (
        str(begin) == first or (isinstance(begin, sympy.Max) and first in map(str, begin.args))
    ) and (str(end) == last or (isinstance(end, sympy.Min) and last in map(str, end.args)))


def _index_blocks_by_block(
    scan: dace_nodes.NestedSDFG, param: str, block_param: str, width: int
) -> None:
    """Replace `(param + c) // width` by `(block_param + c) // width` in the scan's memlets.

    The column lies in the block, the block starts at a multiple of `width` and `c` is zero
    (the horizontal origin of a blocked field), so both are the same block. Left per column,
    the block index of a blocked field is a division in every lane of the column loop.
    """
    zero = {
        sym
        for sym, value in scan.symbol_mapping.items()
        if dace.symbolic.pystr_to_symbolic(value) == 0
    }
    block = dace.symbolic.pystr_to_symbolic(block_param)

    def is_column_block(e: sympy.Basic) -> bool:
        if not isinstance(e, dace.symbolic.int_floor) or e.args[1] != width:
            return False
        offset = e.args[0] - dace.symbolic.pystr_to_symbolic(param)
        return (
            param not in map(str, offset.free_symbols)
            and {str(s) for s in offset.free_symbols} <= zero
        )

    def to_block(e: sympy.Basic) -> sympy.Basic:
        (col,) = (s for s in e.args[0].free_symbols if str(s) == param)
        return e.func(e.args[0].subs(col, block), e.args[1])

    for state in scan.sdfg.states():
        for e in state.edges():
            for attr in ("subset", "other_subset"):
                subset = getattr(e.data, attr)
                if isinstance(subset, dace_subsets.Range):
                    subset.ranges = [
                        tuple(
                            r.replace(is_column_block, to_block)
                            if isinstance(r, sympy.Basic)
                            else r
                            for r in rng
                        )
                        for rng in subset.ranges
                    ]


def _route_init(
    sdfg: dace.SDFG,
    state: dace.SDFGState,
    map_entry: dace_nodes.MapEntry,
    scan: dace_nodes.NestedSDFG,
    width: int,
    column: dace_subsets.Range,
) -> set[str]:
    """Let the tasklets of the initial state write arrays over the block that the scan reads.

    Returns the connectors of the scan that now read such an array.
    """
    map_exit = state.exit_node(map_entry)
    rows = set()
    for e in [e for e in state.in_edges(scan) if e.src is not map_entry]:
        scalar = e.src
        (producer,) = state.in_edges(scalar)
        name, _ = sdfg.add_array(
            f"{scalar.data}_row",
            (width,),
            sdfg.arrays[scalar.data].dtype,
            transient=True,
            find_new_name=True,
        )
        map_exit.add_in_connector(f"IN_{name}")
        map_exit.add_out_connector(f"OUT_{name}")
        row = state.add_access(name)
        state.add_edge(
            producer.src,
            producer.src_conn,
            map_exit,
            f"IN_{name}",
            dace.Memlet(data=name, subset=copy.deepcopy(column)),
        )
        state.add_edge(map_exit, f"OUT_{name}", row, None, dace.Memlet(f"{name}[0:{width}]"))
        state.add_edge(row, None, scan, e.dst_conn, dace.Memlet(f"{name}[0:{width}]"))
        scan.in_connectors[e.dst_conn] = dace.pointer(sdfg.arrays[name].dtype)
        state.remove_node(scalar)
        rows.add(e.dst_conn)
    return rows


def _drop_unused_connectors(
    state: dace.SDFGState, map_entry: dace_nodes.MapEntry, map_exit: dace_nodes.MapExit
) -> None:
    for conn in list(map_entry.out_connectors):
        if not list(state.out_edges_by_connector(map_entry, conn)):
            for outer in list(state.in_edges_by_connector(map_entry, "IN_" + conn[len("OUT_") :])):
                state.remove_edge(outer)
            map_entry.remove_in_connector("IN_" + conn[len("OUT_") :])
            map_entry.remove_out_connector(conn)
    for conn in list(map_exit.in_connectors):
        if not list(state.in_edges_by_connector(map_exit, conn)):
            for outer in list(state.out_edges_by_connector(map_exit, "OUT_" + conn[len("IN_") :])):
                state.remove_edge(outer)
            map_exit.remove_in_connector(conn)
            map_exit.remove_out_connector("OUT_" + conn[len("IN_") :])


def _vectorize_states(
    sdfg: dace.SDFG,
    rows: set[str],
    template: dace_nodes.Map,
    width: int,
    column: dace_subsets.Range,
    whole: dace_subsets.Range,
) -> None:
    """Run the tasklets of every state of the scan in a map over the columns of the block."""
    expanded = _expanded(sdfg, rows)
    for name in expanded:
        desc = sdfg.arrays[name]
        sdfg.remove_data(name, validate=False)
        sdfg.add_array(name, (width,), desc.dtype, transient=desc.transient)
    for state in sdfg.states():
        for e in state.edges():
            if e.data.data not in expanded:
                continue
            between_rows = isinstance(e.src, dace_nodes.AccessNode) and isinstance(
                e.dst, dace_nodes.AccessNode
            )
            subset = whole if between_rows else column
            e.data.subset = copy.deepcopy(subset)
            if e.data.other_subset is not None:
                e.data.other_subset = copy.deepcopy(subset)
        tasklets = [n for n in state.nodes() if isinstance(n, dace_nodes.Tasklet)]
        if not tasklets:
            continue
        columns = copy.deepcopy(template)
        map_entry, map_exit = dace_nodes.MapEntry(columns), dace_nodes.MapExit(columns)
        inside = set(tasklets) | {
            n for n in state.data_nodes() if state.in_degree(n) > 0 and state.out_degree(n) > 0
        }
        edges = list(state.edges())
        for e in edges:
            state.remove_edge(e)
        for e in edges:
            if e.src in inside and e.dst in inside:
                state.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)
            elif e.dst in inside:
                state.add_memlet_path(
                    e.src,
                    map_entry,
                    e.dst,
                    memlet=e.data,
                    src_conn=e.src_conn,
                    dst_conn=e.dst_conn,
                    propagate=False,
                )
            elif e.src in inside:
                state.add_memlet_path(
                    e.src,
                    map_exit,
                    e.dst,
                    memlet=e.data,
                    src_conn=e.src_conn,
                    dst_conn=e.dst_conn,
                    propagate=False,
                )
            else:
                state.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)
        for t in tasklets:
            if not state.in_edges(t):
                state.add_nedge(map_entry, t, dace.Memlet())
        dace_propagation.propagate_memlets_state(sdfg, state)
