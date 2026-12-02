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

import dace
import sympy
from dace import subsets as dace_subsets
from dace.sdfg import nodes as dace_nodes
from dace.transformation import dataflow as dace_dataflow

from gt4py.next.program_processors.runners.dace import sdfg_args as gtx_dace_args


def gt_apply_blocked_layout(sdfg: dace.SDFG, blocked_fields: Mapping[str, int]) -> None:
    """Rewrite all accesses to the given field arguments (name -> block size) for the blocked layout."""
    for name, block_size in blocked_fields.items():
        if name not in sdfg.arrays:
            continue  # unused argument
        desc = sdfg.arrays[name]
        assert not desc.transient and len(desc.shape) == 2
        block_stride = gtx_dace_args.block_stride_symbol(name)
        sdfg.add_symbol(block_stride.name, block_stride.dtype)
        _rewrite_sdfg(sdfg, name, block_size, block_stride)
    sdfg.validate()


def _spread(h: sympy.Expr, block_size: int, block_stride: dace.symbol) -> sympy.Expr:
    return dace.symbolic.int_floor(h, block_size) * block_stride + sympy.Mod(h, block_size)


def _spread_py(h: str, block_size: int, block_stride: dace.symbol) -> str:
    return f"((({h}) // {block_size}) * {block_stride} + (({h}) % {block_size}))"


def _full_h(subset: dace_subsets.Range, desc: dace.data.Array) -> dace_subsets.Range:
    return dace_subsets.Range([(0, desc.shape[0] - 1, 1), *subset.ranges[1:]])


def _point_h(
    subset: dace_subsets.Range, block_size: int, block_stride: dace.symbol
) -> dace_subsets.Range:
    h = subset.ranges[0][0]
    g = _spread(h, block_size, block_stride)
    return dace_subsets.Range([(g, g, 1), *subset.ranges[1:]])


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
            dace_dataflow.CopyToMap.apply_to(
                sdfg, options={"ignore_strides": True}, a=src, b=dst, save=False
            )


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
                    memlet.other_subset = _point_h(other, block_size, block_stride)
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
                    memlet.subset = _point_h(subset, block_size, block_stride)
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
                    memlet.subset = _point_h(subset, block_size, block_stride)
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
                memlet.subset = _point_h(subset, block_size, block_stride)

            elif _is_h_point(subset):
                memlet.subset = _point_h(subset, block_size, block_stride)
            else:
                # memlet between scope nodes: over-approximate in the horizontal dimension
                memlet.subset = _full_h(subset, desc)
