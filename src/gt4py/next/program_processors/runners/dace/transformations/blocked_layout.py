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
    sdfg: dace.SDFG, blocked_fields: Mapping[str, int], gpu: bool = False
) -> None:
    """Rewrite all accesses to the given field arguments (name -> block size) for the blocked layout.

    A blocked buffer is contiguous `(P, nlev, nblk)`: the vertical stride is `P` and the block
    stride `P * nlev`, both known at compile time. Blocked fields have zero horizontal origin.
    On CPU, top-level maps that access a blocked field at their horizontal index are first tiled
    in blocks of the block size, aligned to the blocks of the field, so that these accesses are
    affine in the horizontal index inside a block.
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
        _tile_horizontal_maps(sdfg, blocked, block_size)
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
            param = _horizontal_param(me)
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
    return f"((({h}) // {block_size}) * ({block_stride} - {block_size}) + ({h}))"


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
                and outer.map.params[0] == f"{_TILE_PREFIX}_{param}"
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
