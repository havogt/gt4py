# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Turn copies of a single element between access nodes into assignment tasklets.

On CPU, DaCe emits an access-node-to-access-node copy as `dace::CopyND<...>::Copy`, which for one
element is a `memcpy`. A `memcpy` store may alias memory of any type, so after it the C++ compiler
reloads every pointer, connectivity index and field value it had in registers, and recomputes the
index arithmetic. A tasklet writes the element with a typed store instead.
"""

from __future__ import annotations

import dace
from dace import data as dace_data, subsets as dace_subsets
from dace.sdfg import graph as dace_graph, nodes as dace_nodes


def gt_single_element_copies_to_tasklets(sdfg: dace.SDFG) -> int:
    """Replace every copy of one element out of an access node by an assignment tasklet.

    A copy is an edge from an access node whose memlet path ends at another access node, either
    directly or through exit nodes.

    Args:
        sdfg: The SDFG to modify in place, nested SDFGs included.

    Returns:
        The number of copies that were replaced.
    """
    count = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for edge in list(state.edges()):
                if (subsets := _single_element_copy(nsdfg, state, edge)) is not None:
                    _to_tasklet(state, edge, *subsets)
                    count += 1
    return count


def _single_element_copy(
    sdfg: dace.SDFG, state: dace.SDFGState, edge: dace_graph.MultiConnectorEdge[dace.Memlet]
) -> tuple[str, dace_subsets.Range, dace_subsets.Range] | None:
    """The destination data, source and destination subsets if `edge` copies one element."""
    src, memlet = edge.src, edge.data
    if not isinstance(src, dace_nodes.AccessNode) or edge.src_conn is not None:
        return None
    if not isinstance(edge.dst, (dace_nodes.AccessNode, dace_nodes.ExitNode)):
        return None
    if isinstance(edge.dst, dace_nodes.AccessNode) and edge.dst_conn is not None:
        return None
    if memlet.is_empty() or memlet.wcr is not None or memlet.dynamic:
        return None
    last = state.memlet_path(edge)[-1].dst
    if not isinstance(last, dace_nodes.AccessNode) or last.data == src.data:
        return None
    src_desc, dst_desc = sdfg.arrays[src.data], sdfg.arrays[last.data]
    if not (_is_plain(src_desc) and _is_plain(dst_desc)) or isinstance(dst_desc, dace_data.Scalar):
        return None
    if memlet.data == src.data:
        src_subset, dst_subset = memlet.subset, memlet.other_subset
    else:
        src_subset, dst_subset = memlet.other_subset, memlet.subset
    if src_subset is None and src_desc.total_size == 1:
        src_subset = dace_subsets.Range.from_array(src_desc)
    if src_subset is None or dst_subset is None:
        return None
    if src_subset.num_elements() != 1 or dst_subset.num_elements() != 1:
        return None
    return last.data, src_subset, dst_subset


def _is_plain(desc: dace_data.Data) -> bool:
    return isinstance(desc, (dace_data.Scalar, dace_data.Array)) and not isinstance(
        desc, (dace_data.View, dace_data.Reference)
    )


def _to_tasklet(
    state: dace.SDFGState,
    edge: dace_graph.MultiConnectorEdge[dace.Memlet],
    dst_data: str,
    src_subset: dace_subsets.Range,
    dst_subset: dace_subsets.Range,
) -> None:
    src = edge.src
    tasklet = state.add_tasklet(
        f"copy_{src.data}_{dst_data}", {"__inp"}, {"__out"}, "__out = __inp"
    )
    state.add_edge(src, None, tasklet, "__inp", dace.Memlet(data=src.data, subset=src_subset))
    state.add_edge(
        tasklet, "__out", edge.dst, edge.dst_conn, dace.Memlet(data=dst_data, subset=dst_subset)
    )
    state.remove_edge(edge)
