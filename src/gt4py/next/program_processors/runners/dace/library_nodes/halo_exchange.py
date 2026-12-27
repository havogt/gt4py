# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import itertools
import json
from collections.abc import Sequence
from typing import Any, Final

import dace
import networkx as nx
from dace import library as dace_library, properties as dace_properties
from dace.sdfg import graph as dace_graph, state as dace_state
from dace.transformation import transformation as dace_transform

from gt4py.next.program_processors.runners.dace.lowering import gtir_to_sdfg_utils


HALO_EXCHANGE_FUNCTION: Final[str] = "gt_halo_exchange"
"""SDFG symbol with the address of the host function that performs the exchanges.

The signature of the function is::

    extern "C" void exchange(
        int64_t id, int64_t num_fields, void* const* data, const int64_t* itemsize,
        const int64_t* ndims, const int64_t* shape, const int64_t* strides,
        const char* description);

It must return only after the halo points of all fields are updated. `data[i]` points to the first
point that is stored on this rank, `itemsize[i]` is the size of an element in bytes and `ndims[i]`
the number of dimensions of field `i`. `shape` and `strides`, in number of elements, contain the
values of the first field, then those of the second, and so on. `description` is a JSON object with
the `extent` and `dims` of the exchange.
"""


@dace.library.node
class HaloExchange(dace.sdfg.nodes.LibraryNode):
    """Copies the owned points of some fields and fills their halo points with values of other ranks.

    Field `i` is read from `input_conn(i)`, only on the owned points, and written to
    `output_conn(i)`, on all points that are stored on this rank.
    """

    implementations: Final[dict[str, dace_transform.ExpandTransformation]] = {}
    default_implementation: Final[str | None] = "host_function"

    # Properties
    exchange_id = dace_properties.Property(dtype=int, desc="Identifies the message on all ranks.")
    extent = dace_properties.Property(
        dtype=list, desc="Chains of offset names that lead to the halo points to update."
    )
    dims = dace_properties.Property(dtype=list, desc="Names of the dimensions of each field.")
    owned_offsets = dace_properties.ShapeProperty(
        desc="Position of the first owned point in the output, for all dimensions of all fields."
    )

    def __init__(
        self,
        name: str,
        exchange_id: int,
        extent: Sequence[Sequence[str]],
        dims: Sequence[Sequence[str]],
        owned_offsets: Sequence[Sequence[dace.symbolic.SymbolicType]],
        debuginfo: dace.dtypes.DebugInfo | None = None,
    ) -> None:
        super().__init__(
            name,
            inputs={self.input_conn(i) for i in range(len(dims))},
            outputs={self.output_conn(i) for i in range(len(dims))},
        )
        self.exchange_id = exchange_id
        self.extent = [list(chain) for chain in extent]
        self.dims = [list(field_dims) for field_dims in dims]
        self.owned_offsets = tuple(itertools.chain.from_iterable(owned_offsets))
        self.debuginfo = debuginfo

    @staticmethod
    def input_conn(index: int) -> str:
        return f"__halo_in_{index}"

    @staticmethod
    def output_conn(index: int) -> str:
        return f"__halo_out_{index}"

    def has_side_effects(self, sdfg: dace.SDFG) -> bool:
        return True

    @property
    def free_symbols(self) -> set[str]:
        return (
            super().free_symbols
            | {HALO_EXCHANGE_FUNCTION}
            | {str(sym) for o in self.owned_offsets for sym in dace.symbolic.symlist(o).values()}
        )

    def field_edges(
        self, state: dace.SDFGState
    ) -> list[tuple[dace_graph.MultiConnectorEdge, dace_graph.MultiConnectorEdge]]:
        """Return the input and the output edge of each field."""
        result = []
        for i in range(len(self.dims)):
            in_edges = list(state.in_edges_by_connector(self, self.input_conn(i)))
            out_edges = list(state.out_edges_by_connector(self, self.output_conn(i)))
            if len(in_edges) != 1 or len(out_edges) != 1:
                raise ValueError(f"Expected exactly one input and one output edge for field {i}.")
            result.append((in_edges[0], out_edges[0]))
        return result

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        if state.scope_dict()[self] is not None:
            raise ValueError("A halo exchange must not be inside of a map.")
        owned_offsets = iter(self.owned_offsets)
        for i, (field_dims, (in_edge, out_edge)) in enumerate(
            zip(self.dims, self.field_edges(state), strict=True)
        ):
            for memlet in (in_edge.data, out_edge.data):
                if memlet.subset.dims() != len(field_dims):
                    raise ValueError(f"Expected a memlet with dimensions {field_dims}: {memlet}.")
            if in_edge.data.data == out_edge.data.data:
                offsets = [next(owned_offsets) for _ in field_dims]
                expected = _in_place_input_subset(
                    in_edge.data.src_subset, out_edge.data.dst_subset, offsets
                )
                if in_edge.data.src_subset != expected:
                    raise ValueError(
                        f"Field {i} has inconsistent subsets for an in-place exchange."
                    )
            else:
                for _ in field_dims:
                    next(owned_offsets)


def _in_place_input_subset(
    in_subset: dace.subsets.Range,
    out_subset: dace.subsets.Range,
    owned_offsets: Sequence[dace.symbolic.SymbolicType],
) -> dace.subsets.Range:
    """Return the owned points of the output that correspond to the old input."""
    return dace.subsets.Range(
        (start, start + size - 1, 1)
        for start, size in zip(
            (
                out_start + offset
                for out_start, offset in zip(out_subset.min_element(), owned_offsets, strict=True)
            ),
            in_subset.size(),
            strict=True,
        )
    )


def _is_in_place(
    in_edge: dace_graph.MultiConnectorEdge,
    out_edge: dace_graph.MultiConnectorEdge,
    owned_offsets: Sequence[dace.symbolic.SymbolicType],
) -> bool:
    return in_edge.data.data == out_edge.data.data and in_edge.data.src_subset == (
        _in_place_input_subset(in_edge.data.src_subset, out_edge.data.dst_subset, owned_offsets)
    )


def add_halo_exchange_function(sdfg: dace.SDFG) -> None:
    """Add the symbol `HALO_EXCHANGE_FUNCTION` to `sdfg` if it does not have it."""
    if HALO_EXCHANGE_FUNCTION not in sdfg.symbols:
        sdfg.add_symbol(HALO_EXCHANGE_FUNCTION, dace.int64)


def find_halo_exchanges(
    graph: dace.SDFGState | dace_state.AbstractControlFlowRegion,
) -> dict[int, bool]:
    """
    Return the ids of all `HaloExchange` nodes in `graph`, and whether they are conditional.

    Raises:
        RuntimeError: If an exchange may be executed more than once, or if `graph` does not
            guarantee that the exchanges are executed in the order of their ids.
    """
    found: list[tuple[Any, dict[int, bool]]] = []
    for node in graph.nodes():
        if isinstance(node, HaloExchange):
            found.append((node, {node.exchange_id: False}))
        elif isinstance(node, dace.sdfg.nodes.NestedSDFG):
            found.append((node, find_halo_exchanges(node.sdfg)))
        elif isinstance(node, dace_state.ControlFlowBlock):
            found.append((node, find_halo_exchanges(node)))
    found = [(node, exchanges) for node, exchanges in found if exchanges]
    if not found:
        return {}

    paths = nx.DiGraph((edge.src, edge.dst) for edge in graph.edges())
    paths.add_nodes_from(graph.nodes())
    is_state = isinstance(graph, dace.SDFGState)
    if (
        isinstance(graph, dace_state.LoopRegion)
        or not nx.is_directed_acyclic_graph(paths)
        or (is_state and any(graph.entry_node(node) is not None for node, _ in found))
    ):
        raise RuntimeError(f"Halo exchange inside of a loop or map in '{graph.label}'.")

    for (first, ids), (second, other_ids) in itertools.combinations(found, 2):
        if nx.has_path(paths, first, second):
            is_ordered = max(ids) < min(other_ids)
        elif nx.has_path(paths, second, first):
            is_ordered = max(other_ids) < min(ids)
        else:  # only one of two branches is executed, but all nodes of a state
            is_ordered = not is_state and ids.keys().isdisjoint(other_ids)
        if not is_ordered:
            raise RuntimeError(
                f"Halo exchanges {[*ids, *other_ids]} duplicated or reordered in '{graph.label}'."
            )

    def is_skipped_on_some_path(block: dace_state.ControlFlowBlock) -> bool:
        if isinstance(graph, dace_state.ConditionalBlock):
            return True
        other_paths = paths.subgraph(set(paths) - {block})
        return block is not graph.start_block and any(
            nx.has_path(other_paths, graph.start_block, sink)
            for sink in graph.sink_nodes()
            if sink is not block
        )

    return {
        id_: is_conditional or (not is_state and is_skipped_on_some_path(node))
        for node, exchanges in found
        for id_, is_conditional in exchanges.items()
    }


@dace_library.register_expansion(HaloExchange, "host_function")
class HaloExchangeExpandHostFunction(dace_transform.ExpandTransformation):
    """Copy owned points when needed and call the function at `HALO_EXCHANGE_FUNCTION`."""

    environments: Final[list[Any]] = []

    @staticmethod
    def expansion(node: HaloExchange, state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        nsdfg = dace.SDFG(node.label)
        copy_state = nsdfg.add_state("copy_owned_points", is_start_block=True)
        exchange_state = nsdfg.add_state_after(copy_state, "exchange")

        nsdfg.add_symbol(HALO_EXCHANGE_FUNCTION, dace.int64)
        # With the default storage, DaCe would place it in GPU memory if the node runs on GPU.
        nsdfg.add_scalar("function", dace.int64, storage=dace.StorageType.Register, transient=True)
        # Free symbols are only detected in Python tasklets.
        get_function = copy_state.add_tasklet(
            "get_function", {}, {"address"}, f"address = {HALO_EXCHANGE_FUNCTION}"
        )
        copy_state.add_edge(
            get_function,
            "address",
            copy_state.add_access("function"),
            None,
            dace.Memlet("function[0]"),
        )

        call = exchange_state.add_tasklet(
            "call_function",
            inputs={"address"},
            outputs={},
            code="",
            language=dace.dtypes.Language.CPP,
            side_effects=True,
        )
        exchange_state.add_edge(
            exchange_state.add_access("function"), None, call, "address", dace.Memlet("function[0]")
        )

        owned_offsets = iter(node.owned_offsets)
        pointers, itemsize, ndims, shape, strides = [], [], [], [], []
        on_gpu = False
        for i, (in_edge, out_edge) in enumerate(node.field_edges(state)):
            inp, out = node.input_conn(i), node.output_conn(i)
            in_desc = sdfg.arrays[in_edge.data.data]
            out_desc = sdfg.arrays[out_edge.data.data]
            on_gpu |= out_desc.storage == dace.StorageType.GPU_Global
            nsdfg.add_datadesc(inp, gtir_to_sdfg_utils.as_global_desc(in_desc))
            nsdfg.add_datadesc(out, gtir_to_sdfg_utils.as_global_desc(out_desc))

            in_subset, out_subset = in_edge.data.src_subset, out_edge.data.dst_subset
            params = [f"__halo_idx_{dim}" for dim in range(in_subset.dims())]
            field_offsets = [next(owned_offsets) for _ in params]
            in_place = _is_in_place(in_edge, out_edge, field_offsets)
            if not in_place:
                in_index = [f"{lo} + {p}" for lo, p in zip(in_subset.min_element(), params)]
                out_index = [
                    f"{lo} + {offset} + {p}"
                    for lo, offset, p in zip(out_subset.min_element(), field_offsets, params)
                ]
                map_ranges = [(p, f"0:{size}") for p, size in zip(params, in_subset.size())]
                if out_desc.storage == dace.StorageType.GPU_Global:
                    # The last parameter becomes the first dimension of the kernel. It must be the
                    #  horizontal one, CUDA allows at most 65535 blocks in the other dimensions.
                    map_ranges.reverse()
                copy_state.add_mapped_tasklet(
                    f"copy_owned_points_{i}",
                    map_ranges=dict(map_ranges),
                    inputs={"val_in": dace.Memlet(data=inp, subset=", ".join(in_index))},
                    code="val_out = val_in",
                    outputs={"val_out": dace.Memlet(data=out, subset=", ".join(out_index))},
                    external_edges=True,
                )

            pointer = f"field_{i}"
            if in_place:
                owned_input = f"owned_{i}"
                call.add_in_connector(owned_input, dace.pointer(in_desc.dtype))
                exchange_state.add_edge(
                    exchange_state.add_access(inp),
                    None,
                    call,
                    owned_input,
                    dace.Memlet(data=inp, subset=copy.deepcopy(in_subset)),
                )
            call.add_out_connector(pointer, dace.pointer(out_desc.dtype))
            exchange_state.add_edge(
                call,
                pointer,
                exchange_state.add_access(out),
                None,
                dace.Memlet(data=out, subset=copy.deepcopy(out_subset)),
            )
            pointers.append(pointer)
            itemsize.append(out_desc.dtype.bytes)
            ndims.append(len(params))
            shape.extend(out_subset.size())
            strides.extend(out_desc.strides)

        def as_array(name: str, values: list[Any]) -> str:
            elements = ", ".join(
                f"static_cast<int64_t>({dace.symbolic.symstr(value, cpp_mode=True)})"
                for value in values
            )
            return f"const int64_t {name}[] = {{{elements}}};"

        gpu_backend = dace.Config.get("compiler.cuda.backend")
        description = json.dumps({"extent": node.extent, "dims": node.dims})
        call.code = dace_properties.CodeBlock(
            "\n".join(
                [
                    # The kernels that compute the fields run asynchronously.
                    f"{gpu_backend}DeviceSynchronize();" if on_gpu else "",
                    f"void* const data[] = {{{', '.join(pointers)}}};",
                    as_array("itemsize", itemsize),
                    as_array("ndims", ndims),
                    as_array("shape", shape),
                    as_array("strides", strides),
                    f"const char description[] = {json.dumps(description)};",
                    (
                        "using Exchange = void (*)(int64_t, int64_t, void* const*, const int64_t*,"
                        " const int64_t*, const int64_t*, const int64_t*, const char*);"
                    ),
                    (
                        f"reinterpret_cast<Exchange>(address)({node.exchange_id}, {len(pointers)},"
                        " data, itemsize, ndims, shape, strides, description);"
                    ),
                ]
            ),
            dace.dtypes.Language.CPP,
        )
        return nsdfg
