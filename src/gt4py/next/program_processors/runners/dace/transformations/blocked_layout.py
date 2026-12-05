# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Address field arguments stored in ICON's blocked (nproma) layout.

A blocked field over `(H, K)` is a buffer `(P, nlev, nblk)` with element `(h, k)` at
`(h // P) * block_stride + h % P + k * P`. The SDFG keeps a 2-D array with strides `(1, P)` and
every horizontal index `h` of an access is replaced by `(h // P) * block_stride + h % P`.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Mapping
from typing import Any

import dace
import sympy
from dace import subsets as dace_subsets
from dace.sdfg import nodes as dace_nodes
from dace.transformation import dataflow as dace_dataflow

from gt4py.next.program_processors.runners.dace import sdfg_args as gtx_dace_args
from gt4py.next.program_processors.runners.dace.transformations import simplify as gtx_simplify


def gt_apply_blocked_layout(
    sdfg: dace.SDFG,
    blocked_fields: Mapping[str, int],
    gpu: bool = False,
    fuse_block_loops: bool = False,
) -> None:
    """Rewrite all accesses to the given field arguments (name -> block size) for the blocked layout.

    A blocked buffer is contiguous `(P, nlev, nblk)`: the vertical stride is `P` and the block
    stride `P * nlev`, both known at compile time. Blocked fields have zero horizontal origin.
    On CPU, top-level maps that access a blocked field at their horizontal index are first tiled
    in blocks of the block size, aligned to the blocks of the field, so that these accesses are
    affine in the horizontal index inside a block. With `fuse_block_loops`, the tiled maps of a
    state are then fused into one loop over blocks.
    """
    blocked = {name: p for name, p in blocked_fields.items() if name in sdfg.arrays}
    constants: dict[str, Any] = {}
    for name, block_size in blocked.items():
        desc = sdfg.arrays[name]
        assert not desc.transient and len(desc.shape) == 2
        constants |= {
            str(sym): 0
            for sym in dace.symbolic.pystr_to_symbolic(desc.shape[0]).free_symbols
            if str(sym).endswith("_range_0")
        }
        if dace.symbolic.issymbolic(desc.strides[1]):
            constants[str(desc.strides[1])] = block_size
    if constants:
        gtx_simplify.gt_substitute_compiletime_symbols(sdfg, constants, validate=False)
    if not gpu and len(set(blocked.values())) == 1:
        # the transients of the tiled maps get the blocked layout too, so that a block of every
        # array a tile touches is contiguous
        block_size = next(iter(blocked.values()))
        for name in _blockable_transients(sdfg):
            _set_blocked_shape(sdfg, name, block_size)
            blocked[name] = block_size
        if fuse_block_loops:
            for name in blocked:
                _range_copies_to_maps(sdfg, name)
        _tile_horizontal_maps(sdfg, blocked, block_size)
        if fuse_block_loops:
            _fuse_block_loops(sdfg, blocked, block_size)
    block_strides = {}
    for name, block_size in blocked.items():
        block_stride = gtx_dace_args.block_stride_symbol(name)
        sdfg.add_symbol(block_stride.name, block_stride.dtype)
        _rewrite_sdfg(sdfg, name, block_size, block_stride)
        block_strides[block_stride.name] = block_size * sdfg.arrays[name].shape[1]
    sdfg.replace_dict({k: str(v) for k, v in block_strides.items()})
    for name in blocked_fields:
        # declared, though unused, for every blocked argument: the bindings read the layout from it
        block_stride = gtx_dace_args.block_stride_symbol(name)
        if block_stride.name not in sdfg.symbols:
            sdfg.add_symbol(block_stride.name, block_stride.dtype)
    sdfg.validate()


def _blockable_transients(sdfg: dace.SDFG) -> list[str]:
    """Transient `(H, K)` arrays indexed by a horizontal map parameter in their first dimension."""
    candidates = {
        name
        for name, desc in sdfg.arrays.items()
        if desc.transient
        and type(desc) is dace.data.Array
        and len(desc.shape) == 2
        and desc.storage in (dace.dtypes.StorageType.Default, dace.dtypes.StorageType.CPU_Heap)
    }
    horizontal, excluded = set(), set()
    for ise in sdfg.all_interstate_edges():
        excluded |= candidates & set(ise.data.free_symbols)
    for state in sdfg.states():
        for edge in state.edges():
            memlet = edge.data
            nodes = [n for n in (edge.src, edge.dst) if isinstance(n, dace_nodes.AccessNode)]
            touched = {n.data for n in nodes} | {memlet.data}
            for name in candidates & touched:
                if memlet.data != name or any(
                    isinstance(n, dace_nodes.LibraryNode) for n in (edge.src, edge.dst)
                ):
                    excluded.add(name)
                    continue
                if isinstance(edge.dst, dace_nodes.NestedSDFG) or isinstance(
                    edge.src, dace_nodes.NestedSDFG
                ):
                    if _full_field_in_column(state, edge):
                        horizontal.add(name)
                    else:
                        excluded.add(name)
                    continue
                h, k = (dace.symbolic.pystr_to_symbolic(r[0]) for r in memlet.subset.ranges)
                if any(str(s).endswith("_gtx_horizontal") for s in k.free_symbols):
                    excluded.add(name)
                elif any(str(s).endswith("_gtx_horizontal") for s in h.free_symbols):
                    horizontal.add(name)
    return sorted(horizontal - excluded)


def _tile_entries(state: dace.SDFGState) -> list[dace_nodes.MapEntry]:
    return [
        n
        for n in state.nodes()
        if isinstance(n, dace_nodes.MapEntry)
        and state.entry_node(n) is None
        and len(n.map.params) == 1
        and n.map.params[0].startswith(_TILE_PREFIX)
    ]


def _block_offset(r: Any, tile: sympy.Symbol) -> tuple[Any, Any]:
    """`(begin - tile, end - tile)` of a horizontal range inside a tile, clamps dropped."""

    def unclamp(x: Any) -> Any:
        x = dace.symbolic.pystr_to_symbolic(x)
        if isinstance(x, dace.symbolic.SymExpr):
            x = x.expr
        return x.replace(
            lambda y: isinstance(y, (sympy.Max, sympy.Min)) and tile in y.free_symbols,
            lambda y: next(a for a in y.args if tile in a.free_symbols),
        )

    return sympy.simplify(unclamp(r[0]) - tile), sympy.simplify(unclamp(r[1]) - tile)


def _rows_in_tile(subset: Any, tile: sympy.Symbol, block_size: int) -> Any:
    """The tile-independent origin `c` if the subset's rows lie in `[tile + c, tile + c + P)`."""
    if not isinstance(subset, dace_subsets.Range):
        return None
    b, e = _block_offset(subset.ranges[0], tile)
    kb, cb = b.as_coeff_Add()
    ke, ce = e.as_coeff_Add()
    if tile in cb.free_symbols or cb != ce or not (0 <= int(kb) <= int(ke) < block_size):
        return None
    return cb


def _inside(state: dace.SDFGState, group: list[dace_nodes.MapEntry]) -> set[dace_nodes.AccessNode]:
    """Access nodes written only by the group and read by it: they move into the merged map."""
    members = set(group) | {state.exit_node(m) for m in group}
    return {
        n
        for n in state.nodes()
        if isinstance(n, dace_nodes.AccessNode)
        and state.in_degree(n) > 0
        and all(e.src in members for e in state.in_edges(n))
        and any(e.dst in members for e in state.out_edges(n))
    }


def _is_convex(state: dace.SDFGState, group: list[dace_nodes.MapEntry]) -> bool:
    """Whether no path leaves the group and its inside access nodes and comes back to them."""
    inside = _inside(state, group)
    targets = set(group) | inside
    merged = targets | {state.exit_node(m) for m in group}
    frontier = [
        e.dst for n in merged - set(group) for e in state.out_edges(n) if e.dst not in merged
    ]
    seen: set[dace_nodes.Node] = set()
    while frontier:
        node = frontier.pop()
        if node in seen:
            continue
        seen.add(node)
        if node in targets:
            return False
        frontier.extend(e.dst for e in state.out_edges(node))
    return True


def _group_is_in_block(
    state: dace.SDFGState, group: list[dace_nodes.MapEntry], block_size: int
) -> bool:
    """Whether every tile accesses only its own rows of the data the group writes."""
    written = {
        e.data.data
        for m in group
        for e in state.out_edges(state.exit_node(m))
        if not e.data.is_empty()
    }
    origins: dict[str, Any] = {}
    for m in group:
        tile = dace.symbol(m.map.params[0])
        mx = state.exit_node(m)
        edges = [*state.out_edges(m), *state.in_edges(mx)]
        for e in edges:
            if e.data.is_empty() or e.data.data not in written:
                continue
            origin = _rows_in_tile(e.data.subset, tile, block_size)
            if origin is None or origins.setdefault(e.data.data, origin) != origin:
                return False
    return True


def _merge_tiles(
    sdfg: dace.SDFG, state: dace.SDFGState, group: list[dace_nodes.MapEntry]
) -> dace_nodes.MapEntry:
    first = group[0]
    tile = first.map.params[0]
    for m in group[1:]:
        old = m.map.params[0]
        if old != tile:
            state.scope_subgraph(m).replace(old, tile)
            m.map.params = [tile]
    inside = _inside(state, group)
    in_group = set(inside).union(*(state.scope_subgraph(m).nodes() for m in group))
    new_map = dace_nodes.Map(
        f"block_loop_{first.map.label}",
        [tile],
        copy.deepcopy(first.map.range),
        schedule=first.map.schedule,
    )
    ne, nx = dace_nodes.MapEntry(new_map), dace_nodes.MapExit(new_map)
    state.add_nodes_from([ne, nx])
    counter = [0]

    def conn() -> str:
        counter[0] += 1
        name = f"blk_{counter[0]}"
        return name

    for m in group:
        mx = state.exit_node(m)
        for e in list(state.in_edges(m)):
            paired = (
                [oe for oe in state.out_edges(m) if oe.src_conn == "OUT_" + e.dst_conn[3:]]
                if e.dst_conn
                else [oe for oe in state.out_edges(m) if oe.src_conn is None]
            )
            if e.src in inside:
                for oe in paired:
                    state.add_edge(e.src, None, oe.dst, oe.dst_conn, copy.deepcopy(oe.data))
            elif e.dst_conn:
                c = conn()
                ne.add_in_connector("IN_" + c)
                ne.add_out_connector("OUT_" + c)
                state.add_edge(e.src, e.src_conn, ne, "IN_" + c, copy.deepcopy(e.data))
                for oe in paired:
                    state.add_edge(ne, "OUT_" + c, oe.dst, oe.dst_conn, copy.deepcopy(oe.data))
            else:
                state.add_edge(e.src, e.src_conn, ne, None, dace.Memlet())
                for oe in paired:
                    state.add_edge(ne, None, oe.dst, oe.dst_conn, dace.Memlet())
        for oe in state.out_edges(m):
            if oe.src_conn is None and not state.in_edges(m):
                state.add_edge(ne, None, oe.dst, oe.dst_conn, dace.Memlet())
        for e in list(state.out_edges(mx)):
            paired = (
                [ie for ie in state.in_edges(mx) if ie.dst_conn == "IN_" + e.src_conn[4:]]
                if e.src_conn
                else [ie for ie in state.in_edges(mx) if ie.dst_conn is None]
            )
            if e.dst in inside:
                for ie in paired:
                    state.add_edge(ie.src, ie.src_conn, e.dst, e.dst_conn, copy.deepcopy(ie.data))
            elif e.src_conn:
                c = conn()
                nx.add_in_connector("IN_" + c)
                nx.add_out_connector("OUT_" + c)
                for ie in paired:
                    state.add_edge(ie.src, ie.src_conn, nx, "IN_" + c, copy.deepcopy(ie.data))
                state.add_edge(nx, "OUT_" + c, e.dst, e.dst_conn, copy.deepcopy(e.data))
            else:
                for ie in paired:
                    state.add_edge(ie.src, ie.src_conn, nx, None, dace.Memlet())
                state.add_edge(nx, None, e.dst, e.dst_conn, dace.Memlet())
        state.remove_node(m)
        state.remove_node(mx)

    for a in inside:
        foreign = [e for e in state.out_edges(a) if e.dst not in in_group and e.dst is not nx]
        if not foreign:
            continue
        # an ordering dependency only: a memlet path between two nodes of the same data is a copy
        out = state.add_access(a.data)
        state.add_edge(a, None, nx, None, dace.Memlet())
        state.add_edge(nx, None, out, None, dace.Memlet())
        for e in foreign:
            state.add_edge(out, e.src_conn, e.dst, e.dst_conn, e.data)
            state.remove_edge(e)
    assert all(n in in_group for n in state.scope_children()[ne] if n is not nx)
    dace.sdfg.propagation.propagate_memlets_state(sdfg, state)
    return ne


def _shift_h(subset: Any, tile: sympy.Symbol) -> Any:
    ranges = list(subset.ranges)
    b, e, st = ranges[0]
    ranges[0] = (b - tile, e - tile, st)
    return dace_subsets.Range(ranges)


def _localize(sdfg: dace.SDFG, name: str, tile: dace.symbol, block_size: int) -> None:
    """Make `name` a per-block buffer `(P, nlev)` indexed by `h - tile`, also in nested SDFGs."""
    desc = sdfg.arrays[name]
    shape = (block_size, *desc.shape[1:])
    strides = (1, *(block_size,) * (len(shape) - 1))
    total = block_size * (desc.shape[1] if len(shape) > 1 else 1)
    desc.set_shape(shape, strides=strides[: len(shape)], total_size=total)
    if desc.transient:
        desc.lifetime = dace.dtypes.AllocationLifetime.Scope
        desc.storage = dace.dtypes.StorageType.Default
    for state in sdfg.states():
        for edge in state.edges():
            m = edge.data
            if m.is_empty():
                continue
            src_is = isinstance(edge.src, dace_nodes.AccessNode) and edge.src.data == name
            dst_is = isinstance(edge.dst, dace_nodes.AccessNode) and edge.dst.data == name
            if m.data == name:
                nested = [
                    (n, c)
                    for n, c in ((edge.dst, edge.dst_conn), (edge.src, edge.src_conn))
                    if isinstance(n, dace_nodes.NestedSDFG)
                ]
                if nested and len(nested[0][0].sdfg.arrays[nested[0][1]].shape) == len(shape):
                    nsdfg_node, c = nested[0]
                    m.subset = dace_subsets.Range.from_array(desc)
                    if tile.name not in nsdfg_node.sdfg.symbols:
                        nsdfg_node.sdfg.add_symbol(tile.name, tile.dtype)
                    nsdfg_node.symbol_mapping[tile.name] = tile
                    _localize(nsdfg_node.sdfg, c, tile, block_size)
                else:
                    m.subset = _shift_h(m.subset, tile)
            elif (src_is or dst_is) and m.other_subset is not None:
                m.other_subset = _shift_h(m.other_subset, tile)


def _fuse_block_loops(sdfg: dace.SDFG, blocked: dict[str, int], block_size: int) -> None:
    """Fuse the tiled maps of a state into one loop over blocks, like ICON's `DO jb` loop.

    Maps are merged in topological order while no other node lies between them and every access
    to data written by the group stays inside the block of the tile. Transients that are then
    only accessed inside the merged loop become per-block buffers.
    """
    for state in sdfg.states():
        tiles = _tile_entries(state)
        if len(tiles) < 2:
            continue
        order = {n: i for i, n in enumerate(dace.sdfg.utils.dfs_topological_sort(state))}
        tiles.sort(key=order.__getitem__)
        merged: list[dace_nodes.MapEntry] = []
        used: set[dace_nodes.MapEntry] = set()
        for i, first in enumerate(tiles):
            if first in used:
                continue
            group = [first]
            for cand in tiles[i + 1 :]:
                if cand in used or cand.map.range != first.map.range:
                    continue
                if not _is_convex(state, [*group, cand]):
                    continue
                if not _group_is_in_block(state, [*group, cand], block_size):
                    continue
                group.append(cand)
            if len(group) > 1:
                used |= set(group)
                merged.append((group))
        for group in merged:
            ne = _merge_tiles(sdfg, state, group)
            tile = dace.symbol(ne.map.params[0])
            for name in sorted(
                {
                    n.data
                    for n in state.scope_subgraph(ne).nodes()
                    if isinstance(n, dace_nodes.AccessNode)
                }
            ):
                if name not in blocked or not sdfg.arrays[name].transient:
                    continue
                nodes = [
                    (st, n)
                    for st in sdfg.states()
                    for n in st.nodes()
                    if isinstance(n, dace_nodes.AccessNode) and n.data == name
                ]
                if all(
                    st is state and state.entry_node(n) is not None and _outermost(state, n) is ne
                    for st, n in nodes
                ):
                    if any(name in ise.data.free_symbols for ise in sdfg.all_interstate_edges()):
                        continue
                    if any(
                        _rows_in_tile(e.data.subset, tile, block_size) != 0
                        for e in state.scope_subgraph(ne).edges()
                        if e.data.data == name and tile.name in e.data.subset.free_symbols
                    ):
                        continue
                    _localize(sdfg, name, tile, block_size)
                    blocked.pop(name, None)
            dace.sdfg.propagation.propagate_memlets_state(sdfg, state)


def _outermost(state: dace.SDFGState, node: dace_nodes.Node) -> dace_nodes.Node | None:
    scope = state.entry_node(node)
    while scope is not None and state.entry_node(scope) is not None:
        scope = state.entry_node(scope)
    return scope


def _set_blocked_shape(
    sdfg: dace.SDFG, name: str, block_size: int, _visited: set[tuple[int, str]] | None = None
) -> None:
    """Give a transient, and the nested SDFG arrays it is passed to, the blocked shape and strides."""
    visited = set() if _visited is None else _visited
    if (id(sdfg), name) in visited:
        return
    visited.add((id(sdfg), name))
    desc = sdfg.arrays[name]
    # the horizontal extent becomes that of the spread index `(h // P) * (P*nlev - P) + h`
    size = dace.symbolic.int_ceil(desc.shape[0], block_size) * block_size * desc.shape[1]
    desc.set_shape((size, desc.shape[1]), strides=(1, block_size), total_size=size)
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data != name:
                continue
            for node, conn in ((edge.dst, edge.dst_conn), (edge.src, edge.src_conn)):
                if isinstance(node, dace_nodes.NestedSDFG):
                    _set_blocked_shape(node.sdfg, conn, block_size, visited)


def _full_field_in_column(state: dace.SDFGState, edge: Any) -> bool:
    """Whether `edge` passes a whole 2-D array to a nested SDFG inside a horizontal map."""
    nsdfg_node, conn = (
        (edge.dst, edge.dst_conn)
        if isinstance(edge.dst, dace_nodes.NestedSDFG)
        else (edge.src, edge.src_conn)
    )
    if len(nsdfg_node.sdfg.arrays[conn].shape) != 2:
        return False
    scope = state.entry_node(nsdfg_node)
    while scope is not None:
        if _horizontal_param(scope) is not None:
            return True
        scope = state.entry_node(scope)
    return False


_TILE_PREFIX = "__blk"


def _horizontal_param(map_entry: dace_nodes.MapEntry) -> str | None:
    params = [p for p in map_entry.map.params if p.endswith("_gtx_horizontal")]
    return params[0] if len(params) == 1 else None


def _blocked_h_param(
    state: dace.SDFGState, map_entry: dace_nodes.MapEntry, blocked: Mapping[str, int]
) -> str | None:
    """The map parameter that is the horizontal index of every blocked field access, if any."""
    names = {
        str(e.data.subset.ranges[0][0])
        for e in state.scope_subgraph(map_entry).edges()
        if e.data.data in blocked
        and isinstance(e.data.subset, dace_subsets.Range)
        and _is_h_point(e.data.subset)
    }
    if len(names) == 1 and (name := names.pop()) in map_entry.map.params:
        return name
    return None


def _is_multiple(value: Any, block_size: int) -> bool:
    value = dace.symbolic.pystr_to_symbolic(value)
    return bool(value.is_Integer and int(value) % block_size == 0)


def _tile_horizontal_maps(sdfg: dace.SDFG, blocked: Mapping[str, int], block_size: int) -> None:
    for state in sdfg.states():
        for me in [
            n
            for n in state.nodes()
            if isinstance(n, dace_nodes.MapEntry) and state.entry_node(n) is None
        ]:
            param = _horizontal_param(me) or _blocked_h_param(state, me, blocked)
            if param is None:
                continue
            uses_blocked = any(
                e.data.data in blocked
                and isinstance(e.data.subset, dace_subsets.Range)
                and _is_h_point(e.data.subset)
                and str(e.data.subset.ranges[0][0]) == param
                for e in state.scope_subgraph(me).edges()
            )
            if not uses_blocked:
                continue
            dim = me.map.params.index(param)
            begin, end, step = me.map.range[dim]
            assert step == 1
            schedule = me.map.schedule
            dace_dataflow.StripMining.apply_to(
                sdfg,
                options={
                    "dim_idx": dim,
                    "new_dim_prefix": _TILE_PREFIX,
                    "tile_size": str(block_size),
                    "tile_stride": str(block_size),
                    "divides_evenly": False,
                },
                save=False,
                map_entry=me,
            )
            outer = state.entry_node(me)
            tile = dace.symbol(outer.map.params[0])
            outer.map.range = dace_subsets.Range(
                [(dace.symbolic.int_floor(begin, block_size) * block_size, end, block_size)]
            )
            new_ranges = list(me.map.range.ranges)
            # plain bounds where the range is block aligned, so the inner loop has a fixed trip count
            new_ranges[me.map.params.index(param)] = (
                tile if _is_multiple(begin, block_size) else sympy.Max(tile, begin),
                tile + block_size - 1
                if _is_multiple(end + 1, block_size)
                else sympy.Min(tile + block_size - 1, end),
                1,
            )
            me.map.range = dace_subsets.Range(new_ranges)
            outer.map.schedule = schedule
            me.map.schedule = dace.dtypes.ScheduleType.Sequential
            me.map.collapse = 1


def _spread(h: sympy.Expr, block_size: int, block_stride: dace.symbol) -> sympy.Expr:
    # `(h // P) * block_stride + h % P` for `h >= 0`, without a modulo
    return dace.symbolic.int_floor(h, block_size) * (block_stride - block_size) + h


def _spread_py(h: str, block_size: int, block_stride: dace.symbol) -> str:
    # dace emits `//` as C's truncating `/`, which costs a sign fix-up on every gather
    if block_size & (block_size - 1) == 0:
        blk = f"(({h}) >> {block_size.bit_length() - 1})"
    else:
        blk = f"(({h}) // {block_size})"
    return f"({blk} * ({block_stride} - {block_size}) + ({h}))"


def _full_h(subset: dace_subsets.Range, desc: dace.data.Array) -> dace_subsets.Range:
    return dace_subsets.Range([(0, desc.shape[0] - 1, 1), *subset.ranges[1:]])


def _point_h(
    subset: dace_subsets.Range,
    block_size: int,
    block_stride: dace.symbol,
    tile: dace.symbol | None = None,
) -> dace_subsets.Range:
    h = subset.ranges[0][0]
    if tile is not None and isinstance(h, sympy.Symbol) and h.name.endswith("_gtx_horizontal"):
        # inside a block of a tiled map: `tile` is the first index of the block
        g = dace.symbolic.int_floor(tile, block_size) * block_stride + (h - tile)
    else:
        g = _spread(h, block_size, block_stride)
    return dace_subsets.Range([(g, g, 1), *subset.ranges[1:]])


def _edge_tile(state: dace.SDFGState, edge: Any, subset: dace_subsets.Range) -> dace.symbol | None:
    """The tile symbol if the horizontal index of `subset` is the index of an enclosing tiled map."""
    h = subset.ranges[0][0]
    if not isinstance(h, sympy.Symbol):
        return None
    inner = edge.src if isinstance(edge.dst, dace_nodes.ExitNode) else edge.dst
    return _enclosing_tile(state, inner, h.name)


def _enclosing_tile(state: dace.SDFGState, node: dace_nodes.Node, param: str) -> dace.symbol | None:
    """The tile symbol of the tiled map that defines horizontal index `param` around `node`."""
    scope = state.entry_node(node) if not isinstance(node, dace_nodes.EntryNode) else node
    while scope is not None:
        if param in scope.map.params:
            outer = state.entry_node(scope)
            if (
                outer is not None
                and len(outer.map.params) == 1
                and outer.map.params[0].startswith(_TILE_PREFIX)
            ):
                return dace.symbol(outer.map.params[0])
            return None
        scope = state.entry_node(scope)
    return None


def _is_h_point(subset: dace_subsets.Range) -> bool:
    b, e, _ = subset.ranges[0]
    return (e - b) == 0


class _IndexRewriter(ast.NodeTransformer):
    def __init__(
        self, conn: str, h_pos: int, offset: str, block_size: int, block_stride: dace.symbol
    ):
        self.conn, self.h_pos, self.offset = conn, h_pos, offset
        self.block_size, self.block_stride = block_size, block_stride
        self.count = 0

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        if not (isinstance(node.value, ast.Name) and node.value.id == self.conn):
            return node
        idx = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        h = f"({self.offset}) + ({ast.unparse(idx[self.h_pos])})"
        idx[self.h_pos] = ast.parse(
            _spread_py(h, self.block_size, self.block_stride), mode="eval"
        ).body
        node.slice = ast.Tuple(elts=idx, ctx=ast.Load()) if len(idx) > 1 else idx[0]
        self.count += 1
        return node


def _rewrite_tasklet(
    tasklet: dace_nodes.Tasklet,
    conn: str,
    subset: dace_subsets.Range,
    block_size: int,
    block_stride: dace.symbol,
) -> None:
    if tasklet.code.language != dace.dtypes.Language.Python:
        raise NotImplementedError(f"Blocked field accessed in non-Python tasklet '{tasklet}'.")
    # the connector is an array over the non-squeezed dimensions of the memlet subset
    h_pos = 0
    offset = str(subset.ranges[0][0])
    tree = ast.parse(tasklet.code.as_string)
    rewriter = _IndexRewriter(conn, h_pos, offset, block_size, block_stride)
    tree = rewriter.visit(tree)
    if rewriter.count == 0:
        raise NotImplementedError(f"Blocked field connector '{conn}' not indexed in '{tasklet}'.")
    tasklet.code = dace.properties.CodeBlock(ast.unparse(tree), dace.dtypes.Language.Python)


def _range_copies_to_maps(sdfg: dace.SDFG, name: str) -> None:
    """Turn copies of a horizontal range into or out of the blocked array into maps."""
    for state in sdfg.states():
        pairs = []
        for edge in state.edges():
            src, dst, memlet = edge.src, edge.dst, edge.data
            if not (
                isinstance(src, dace_nodes.AccessNode)
                and isinstance(dst, dace_nodes.AccessNode)
                and name in (src.data, dst.data)
                and not memlet.is_empty()
            ):
                continue
            own = memlet.subset if memlet.data == name else memlet.other_subset
            if own is None or not _is_h_point(own):
                pairs.append((src, dst))
        for src, dst in dict.fromkeys(pairs):
            top_level = state.entry_node(src) is None
            on_gpu = sdfg.arrays[name].storage == dace.dtypes.StorageType.GPU_Global
            maps_before = {n for n in state.nodes() if isinstance(n, dace_nodes.MapEntry)}
            dace_dataflow.CopyToMap.apply_to(
                sdfg, options={"ignore_strides": True}, a=src, b=dst, save=False
            )
            if top_level and on_gpu:
                for n in state.nodes():
                    if isinstance(n, dace_nodes.MapEntry) and n not in maps_before:
                        n.map.schedule = dace.dtypes.ScheduleType.GPU_Device


def _rewrite_sdfg(
    sdfg: dace.SDFG,
    name: str,
    block_size: int,
    block_stride: dace.symbol,
    _visited: set[tuple[int, str]] | None = None,
) -> None:
    visited = set() if _visited is None else _visited
    if (id(sdfg), name) in visited:
        return
    visited.add((id(sdfg), name))

    desc = sdfg.arrays[name]
    desc.strides = (1, *desc.strides[1:])

    for ise in sdfg.all_interstate_edges():
        if name in ise.data.read_symbols() or name in ise.data.free_symbols:
            raise NotImplementedError(f"Blocked field '{name}' read on an interstate edge.")

    _range_copies_to_maps(sdfg, name)

    for state in sdfg.states():
        for edge in list(state.edges()):
            memlet = edge.data
            if memlet.is_empty():
                continue
            src_is = isinstance(edge.src, dace_nodes.AccessNode) and edge.src.data == name
            dst_is = isinstance(edge.dst, dace_nodes.AccessNode) and edge.dst.data == name
            if memlet.data != name:
                if src_is or dst_is:
                    # copy whose subset describes the other array, `other_subset` this one
                    other = memlet.other_subset
                    if other is None or not _is_h_point(other):
                        raise NotImplementedError(
                            f"Copy into or from blocked field '{name}' in state '{state}'."
                        )
                    memlet.other_subset = _point_h(
                        other, block_size, block_stride, _edge_tile(state, edge, other)
                    )
                continue
            subset = memlet.subset
            assert isinstance(subset, dace_subsets.Range)
            src, dst = edge.src, edge.dst

            if isinstance(src, dace_nodes.LibraryNode) or isinstance(dst, dace_nodes.LibraryNode):
                raise NotImplementedError(f"Blocked field '{name}' used by library node.")

            if isinstance(dst, dace_nodes.Tasklet) or isinstance(src, dace_nodes.Tasklet):
                tasklet, conn = (
                    (dst, edge.dst_conn)
                    if isinstance(dst, dace_nodes.Tasklet)
                    else (src, edge.src_conn)
                )
                if _is_h_point(subset):
                    memlet.subset = _point_h(
                        subset, block_size, block_stride, _edge_tile(state, edge, subset)
                    )
                else:
                    _rewrite_tasklet(tasklet, conn, subset, block_size, block_stride)
                    memlet.subset = _full_h(subset, desc)

            elif isinstance(dst, dace_nodes.NestedSDFG) or isinstance(src, dace_nodes.NestedSDFG):
                nsdfg_node, conn = (
                    (dst, edge.dst_conn)
                    if isinstance(dst, dace_nodes.NestedSDFG)
                    else (src, edge.src_conn)
                )
                inner_desc = nsdfg_node.sdfg.arrays[conn]
                if len(inner_desc.shape) == len(desc.shape):
                    # the inner array is the full field, indexed from its origin
                    memlet.subset = dace_subsets.Range.from_array(desc)
                    if block_stride.name not in nsdfg_node.sdfg.symbols:
                        nsdfg_node.sdfg.add_symbol(block_stride.name, block_stride.dtype)
                    nsdfg_node.symbol_mapping[block_stride.name] = block_stride
                    _rewrite_sdfg(nsdfg_node.sdfg, conn, block_size, block_stride, visited)
                elif _is_h_point(subset):
                    memlet.subset = _point_h(
                        subset, block_size, block_stride, _edge_tile(state, edge, subset)
                    )
                else:
                    raise NotImplementedError(
                        f"Blocked field '{name}' passed as a horizontal slice to '{nsdfg_node}'."
                    )

            elif isinstance(src, dace_nodes.AccessNode) and isinstance(dst, dace_nodes.AccessNode):
                if src_is and dst_is:
                    raise NotImplementedError(f"Copy within blocked field '{name}'.")
                if not _is_h_point(subset):
                    raise NotImplementedError(
                        f"Copy of a horizontal range of blocked field '{name}' in state '{state}'."
                    )
                memlet.subset = _point_h(
                    subset, block_size, block_stride, _edge_tile(state, edge, subset)
                )

            elif _is_h_point(subset):
                memlet.subset = _point_h(
                    subset, block_size, block_stride, _edge_tile(state, edge, subset)
                )
            else:
                # memlet between scope nodes: over-approximate in the horizontal dimension
                memlet.subset = _full_h(subset, desc)
