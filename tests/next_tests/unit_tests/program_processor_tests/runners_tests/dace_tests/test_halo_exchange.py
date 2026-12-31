# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Test the lowering of halo exchanges to SDFG.

The compiled programs run on two simulated ranks, each in its own thread, that divide a ring of 8
cells and 8 edges. Edge `i` is between the cells `i - 1` and `i`.
"""

import ctypes
import dataclasses
import functools
import itertools
import json
import pickle
import threading
import uuid
from collections.abc import Callable

import numpy as np
import pytest

dace = pytest.importorskip("dace")

from gt4py._core import definitions as core_defs
from gt4py.next import common, constructors
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import domain_utils, ir_makers as im
from gt4py.next.iterator.transforms import infer_domain
from gt4py.next.iterator.transforms.place_halo_exchanges import HaloDescription
from gt4py.next.otf import arguments, workflow
from gt4py.next.program_processors.runners.dace import (
    library_nodes,
    lowering,
    sdfg_args,
    transformations as gtx_transformations,
)
from gt4py.next.program_processors.runners.dace.library_nodes import (
    HALO_EXCHANGE_FUNCTION,
    HaloExchange,
    find_halo_exchanges,
)
from gt4py.next.program_processors.runners.dace.workflow import (
    backend as dace_backend,
    common as gtx_wfdcommon,
    factory as dace_factory,
)
from gt4py.next.program_processors.runners.dace.workflow.translation import DaCeTranslator
from gt4py.next.type_system import type_specifications as ts


Cell = common.Dimension("Cell")
Edge = common.Dimension("Edge")
K = common.Dimension("K", kind=common.DimensionKind.VERTICAL)
UNSTRUCTURED = common.GridType.UNSTRUCTURED
INFINITY = itir.InfinityLiteral.POSITIVE

float32 = ts.ScalarType(kind=ts.ScalarKind.FLOAT32)
float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
int32 = ts.ScalarType(kind=ts.ScalarKind.INT32)
bool_ = ts.ScalarType(kind=ts.ScalarKind.BOOL)
CELL_FIELD = ts.FieldType(dims=[Cell, K], dtype=float64)
EDGE_FIELD = ts.FieldType(dims=[Edge, K], dtype=float64)
INT_CELL_FIELD = ts.FieldType(dims=[Cell, K], dtype=int32)

NUM_RANKS = 2
NUM_POINTS = 8
NUM_OWNED = 4
NUM_LEVELS = 5

EXCHANGE_FUNCTION_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_char_p,
)


@dataclasses.dataclass(frozen=True)
class _Availability:
    max_chain_length: int = 1

    def __call__(self, name: str | None, chain: tuple[str, ...]) -> bool:
        return name is None and len(chain) <= self.max_chain_length


@dataclasses.dataclass(frozen=True)
class _ValidNeighbors:
    """All fields, including inputs, are available up to the end of one chain."""

    chain: tuple[str, ...]

    def __call__(self, name: str | None, chain: tuple[str, ...]) -> bool:
        return chain == self.chain[: len(chain)]


def _global_indices(rank: int) -> np.ndarray:
    """Global indices of the cells (or edges) stored on `rank`, first the owned ones."""
    start = rank * NUM_OWNED
    return np.array([*range(start, start + NUM_OWNED), start + NUM_OWNED, start - 1]) % NUM_POINTS


def _offset_provider(rank: int) -> common.OffsetProvider:
    indices = _global_indices(rank)
    local = {int(global_): i for i, global_ in enumerate(indices)}

    def table(name: str, source: common.Dimension, target: common.Dimension, steps: list[int]):
        # neighbors of halo points that are not stored on this rank are never read
        data = [[local.get(int(i + step) % NUM_POINTS, 0) for step in steps] for i in indices]
        neighbor_dim = common.Dimension(name, kind=common.DimensionKind.LOCAL)
        return constructors.as_connectivity(
            domain={source: len(indices), neighbor_dim: len(steps)},
            codomain=target,
            data=np.array(data, dtype=np.int32),
        )

    return {"C2E": table("C2E", Cell, Edge, [0, 1]), "E2C": table("E2C", Edge, Cell, [-1, 0])}


def _halo(limit: int = 0) -> HaloDescription:
    def ranges(size: int):
        return domain_utils.SymbolicDomain.from_expr(
            im.domain(UNSTRUCTURED, {Cell: (0, size), Edge: (0, size)})
        ).ranges

    return HaloDescription(
        is_available=_Availability(),
        owned_domains=ranges(NUM_OWNED),
        local_domains=ranges(NUM_OWNED + 2),
        rank_dependent_params={"limit": limit},
    )


def _sum_of_neighbors(offset: str, expr: itir.Expr | str, constant: float = 0.0) -> itir.Expr:
    deref = lambda i: im.deref(im.shift(offset, i)("x"))
    return im.as_fieldop(
        im.lambda_("x")(im.plus(im.plus(deref(0), deref(1)), im.literal_from_value(constant)))
    )(expr)


def _to_edges(expr: itir.Expr | str, constant: float = 0.0) -> itir.Expr:
    return _sum_of_neighbors("E2C", expr, constant)


def _to_cells(expr: itir.Expr | str, constant: float = 0.0) -> itir.Expr:
    return _sum_of_neighbors("C2E", expr, constant)


def _below_limit(inside: itir.Expr | str, outside: itir.Expr | str) -> itir.Expr:
    condition = im.domain(UNSTRUCTURED, {Cell: (itir.InfinityLiteral.NEGATIVE, "limit")})
    return im.concat_where(condition, inside, outside)


def _from_limit(inside: itir.Expr | str, outside: itir.Expr | str) -> itir.Expr:
    return im.concat_where(im.domain(UNSTRUCTURED, {Cell: ("limit", INFINITY)}), inside, outside)


def _program(expr: itir.Expr, num_cells: int = NUM_OWNED) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("a", EDGE_FIELD),
            im.sym("b", CELL_FIELD),
            im.sym("k_offset", INT_CELL_FIELD),
            im.sym("flag", bool_),
            im.sym("limit", int32),
            im.sym("out", CELL_FIELD),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.domain(UNSTRUCTURED, {Cell: (0, num_cells), K: (1, NUM_LEVELS)}),
                target=im.ref("out"),
            )
        ],
    )


def _translate(
    expr: itir.Expr,
    limit: int = 0,
    rank: int = 0,
    auto_optimize: bool = True,
    device_type: core_defs.DeviceType = core_defs.DeviceType.CPU,
    **optimize_args,
) -> dace.SDFG:
    translator = DaCeTranslator(
        device_type=device_type,
        auto_optimize=auto_optimize,
        auto_optimize_args=optimize_args,
        async_sdfg_call=False,
        use_metrics=False,
    )
    return translator.generate_sdfg(_program(expr), _offset_provider(rank), _halo(limit))


def _exchange_nodes(sdfg: dace.SDFG) -> dict[int, tuple[HaloExchange, dace.SDFGState]]:
    return {
        node.exchange_id: (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, HaloExchange)
    }


def _owned_copy_maps(sdfg: dace.SDFG) -> list[dace.sdfg.nodes.Map]:
    return [
        node.map
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.sdfg.nodes.MapEntry)
        and node.map.label.startswith("copy_owned_points")
    ]


def _compile(sdfg: dace.SDFG, build_folder) -> dace.codegen.CompiledSDFG:
    sdfg.name = f"{sdfg.name}_{uuid.uuid4().hex}"
    with gtx_wfdcommon.dace_context(device_type=core_defs.DeviceType.CPU):
        dace.Config.set("default_build_folder", value=str(build_folder))
        dace.Config.set("compiler", "build_type", value="Debug")
        return sdfg.compile()


def _fields_from_pointers(num_fields, data, itemsize, ndims, shape, strides) -> list[np.ndarray]:
    """Return arrays of elements without type, only their size is known."""
    fields, start = [], 0
    for i in range(num_fields):
        dims = range(start, start + ndims[i])
        start += ndims[i]
        size = 1 + sum((shape[d] - 1) * strides[d] for d in dims)
        buffer = np.ctypeslib.as_array(
            ctypes.cast(data[i], ctypes.POINTER(ctypes.c_uint8)), (size * itemsize[i],)
        )
        fields.append(
            np.lib.stride_tricks.as_strided(
                buffer.view(f"V{itemsize[i]}"),
                [shape[d] for d in dims],
                [strides[d] * itemsize[i] for d in dims],
            )
        )
    return fields


class _SimulatedExchange:
    """Blocking exchanges: a rank waits in each exchange until all ranks take part in it."""

    def __init__(self) -> None:
        self.ids: list[list[int]] = [[] for _ in range(NUM_RANKS)]
        self.errors: list[BaseException] = []
        self._fields: dict[int, dict[int, list[np.ndarray]]] = {}
        self._done: set[int] = set()
        self._condition = threading.Condition()

    def function(self, rank: int):
        def exchange(id_, num_fields, data, itemsize, ndims, shape, strides, description) -> None:
            try:
                fields = _fields_from_pointers(num_fields, data, itemsize, ndims, shape, strides)
                self._exchange(rank, id_, fields)
            except BaseException as error:
                self.errors.append(error)

        return EXCHANGE_FUNCTION_TYPE(exchange)

    def _exchange(self, rank: int, id_: int, fields: list[np.ndarray]) -> None:
        for field in fields:
            assert field.shape[0] == NUM_OWNED + 2
            field[NUM_OWNED:] = b"\xff" * field.itemsize  # NaN or -1
        with self._condition:
            self.ids[rank].append(id_)
            self._fields.setdefault(id_, {})[rank] = fields
            if len(self._fields[id_]) == NUM_RANKS:
                self._fill_halo_points(self._fields[id_])
                self._done.add(id_)
                self._condition.notify_all()
            elif not self._condition.wait_for(lambda: id_ in self._done, timeout=10):
                raise TimeoutError(f"Rank {rank} waits in exchange {id_}: {self.ids}.")

    def _fill_halo_points(self, fields: dict[int, list[np.ndarray]]) -> None:
        for i in range(len(fields[0])):
            values = np.concatenate([fields[rank][i][:NUM_OWNED] for rank in range(NUM_RANKS)])
            for rank in range(NUM_RANKS):
                fields[rank][i][NUM_OWNED:] = values[_global_indices(rank)[NUM_OWNED:]]


def _field_args(name: str, dim: common.Dimension, array: np.ndarray) -> dict[str, object]:
    args: dict[str, object] = {name: array}
    for d, size, stride in zip((dim, K), array.shape, array.strides, strict=True):
        args[sdfg_args.range_start_symbol(name, d).name] = 0
        args[sdfg_args.range_stop_symbol(name, d).name] = size
        args[sdfg_args.field_stride_symbol(name, d).name] = stride // array.itemsize
    return args


def _run_on_ranks(
    sdfgs: list[dace.SDFG], limits: list[int], flag: bool, build_folder
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]]]:
    """Return the inputs `a` and `b`, the output and the ids of the exchanges of each rank."""
    a, b = np.random.default_rng(42).random((2, NUM_POINTS, NUM_LEVELS))
    compiled = [_compile(sdfg, build_folder) for sdfg in sdfgs]
    local_inputs = []
    for rank in range(NUM_RANKS):
        local_inputs.append([values[_global_indices(rank)] for values in (a, b)])
        for local in local_inputs[rank]:
            local[NUM_OWNED:] = np.nan
    local_outputs, ids = _run_with_local_inputs(sdfgs, compiled, limits, flag, local_inputs)
    return a, b, _gather(local_outputs), ids


def _gather(local_fields: list[np.ndarray]) -> np.ndarray:
    """Return the global field with the values of the ranks that own them."""
    return np.concatenate([field[:NUM_OWNED] for field in local_fields])


def _run_with_local_inputs(
    sdfgs: list[dace.SDFG],
    compiled: list[dace.codegen.CompiledSDFG],
    limits: list[int],
    flag: bool,
    local_inputs: list[list[np.ndarray]],
) -> tuple[list[np.ndarray], list[list[int]]]:
    """Return the output, with halo points, and the ids of the exchanges of each rank."""
    exchange = _SimulatedExchange()
    local_outputs = [np.full((NUM_OWNED + 2, NUM_LEVELS), np.nan) for _ in range(NUM_RANKS)]

    def run(rank: int) -> None:
        function = exchange.function(rank)
        local_out = local_outputs[rank]
        args = {
            "flag": flag,
            "limit": limits[rank],
            HALO_EXCHANGE_FUNCTION: ctypes.cast(function, ctypes.c_void_p).value,
            **_field_args("out", Cell, local_out),
            **_field_args("k_offset", Cell, np.zeros_like(local_out, dtype=np.int32)),
        }
        for name, dim, local in zip(("a", "b"), (Edge, Cell), local_inputs[rank], strict=True):
            args |= _field_args(name, dim, local)
        for name, connectivity in _offset_provider(rank).items():
            table = connectivity.ndarray.copy()
            identifier = sdfg_args.connectivity_identifier(name)
            args |= {
                identifier: table,
                f"__{identifier}_source_size": table.shape[0],
                f"__{identifier}_source_stride": table.shape[1],
                f"__{identifier}_neighbor_stride": 1,
            }
        try:
            names = sdfgs[rank].arglist()
            compiled[rank](**{name: arg for name, arg in args.items() if name in names})
        except BaseException as error:
            exchange.errors.append(error)

    threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in range(NUM_RANKS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads)
    assert exchange.errors == []
    return local_outputs, exchange.ids


def _scan(expr: itir.Expr) -> itir.Expr:
    return im.as_fieldop(
        im.scan(im.lambda_("state", "x")(im.plus("state", im.deref("x"))), True, 0.0, K)
    )(expr)


def _tuple_on_edges(expr: itir.Expr | str) -> itir.Expr:
    left, right = (im.deref(im.shift("E2C", i)("x")) for i in range(2))
    return im.as_fieldop(
        im.lambda_("x")(im.make_tuple(im.plus(left, right), im.minus(left, right)))
    )(expr)


def _add(left: itir.Expr, right: itir.Expr) -> itir.Expr:
    return im.op_as_fieldop("plus")(left, right)


def _sum_as_float64(*args: itir.Expr, offset: str) -> itir.Expr:
    terms = [
        im.cast_(im.deref(im.shift(offset, i)(f"x{j}")), float64)
        for j in range(len(args))
        for i in range(2)
    ]
    return im.as_fieldop(
        im.lambda_(*(f"x{j}" for j in range(len(args))))(functools.reduce(im.plus, terms))
    )(*args)


def _scaled_as(dtype: ts.ScalarType, factor: float = 1000.0) -> itir.Expr:
    neighbors = (im.deref(im.shift("E2C", i)("x")) for i in range(2))
    return im.cast_(im.multiplies_(im.plus(*neighbors), factor), dtype)


def _exchange_of_type(dtype: ts.ScalarType) -> itir.Expr:
    return _sum_as_float64(im.as_fieldop(im.lambda_("x")(_scaled_as(dtype)))("b"), offset="C2E")


def _exchange_of_tuple_with_types(*dtypes: ts.ScalarType) -> itir.Expr:
    stencil = im.lambda_("x")(
        im.make_tuple(*(_scaled_as(dtype, 1000.0 + i) for i, dtype in enumerate(dtypes)))
    )
    elements = [im.tuple_get(i, "t") for i in range(len(dtypes))]
    return im.let("t", im.as_fieldop(stencil)("b"))(_sum_as_float64(*elements, offset="C2E"))


def _sum_of_types_reference(b: np.ndarray, *dtypes: type) -> np.ndarray:
    return sum(
        _cells(((1000.0 + i) * _edges(b)).astype(dtype).astype(np.float64))
        for i, dtype in enumerate(dtypes)
    )


def _within_levels(inside: itir.Expr, outside: itir.Expr) -> itir.Expr:
    return im.concat_where(im.domain(UNSTRUCTURED, {K: (2, 4)}), inside, outside)


def _within_levels_reference(inside: np.ndarray, outside: np.ndarray) -> np.ndarray:
    levels = np.arange(NUM_LEVELS)
    return np.where((levels >= 2) & (levels < 4), inside, outside)


def _exchanges_around_conditional() -> itir.Expr:
    """Exchanges in both branches of an `if_`, next to it and of a value computed from it."""
    in_branch = im.let("e", _to_edges("b", 1.0))(_add(_to_cells("e"), _to_cells("e", 2.0)))
    conditional = im.if_("flag", in_branch, _to_cells(_to_edges("b", 3.0)))
    return _to_cells(_to_edges(_add(conditional, _to_cells(_to_edges("b", 4.0)))))


def _exchanges_around_conditional_reference(b: np.ndarray, flag: bool) -> np.ndarray:
    e = _edges(b)
    conditional = 2.0 * _cells(e + 1.0) + 2.0 if flag else _cells(e + 3.0)
    return _cells(_edges(conditional + _cells(e + 4.0)))


def _edges(cells: np.ndarray) -> np.ndarray:
    return np.roll(cells, 1, axis=0) + cells


def _cells(edges: np.ndarray) -> np.ndarray:
    return edges + np.roll(edges, -1, axis=0)


def _tuple_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    left = np.roll(b, 1, axis=0)
    return _cells(left + b) + 2.0 * _cells(left - b)


def _on_rank_0(inside: np.ndarray, outside: np.ndarray) -> np.ndarray:
    return np.where(np.arange(NUM_POINTS)[:, None] < NUM_OWNED, inside, outside)


Reference = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: name -> expression, value of `limit` on each rank, value of `flag`, ids of the exchanges, reference
PROGRAMS: dict[str, tuple[itir.Expr, list[int], bool, list[int], Reference]] = {
    "two_dependent": (
        _to_cells(_to_edges("b")),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: _cells(_edges(b)),
    ),
    "unread_on_one_rank": (
        _below_limit(_to_cells(_to_edges("b")), "b"),
        [NUM_OWNED, 0],
        True,
        [0, 1],
        lambda a, b: _on_rank_0(_cells(_edges(b)), b),
    ),
    "branches_pruned_differently": (
        _below_limit(_to_cells("a"), _to_cells(_to_edges("b"))),
        [NUM_OWNED, 0],
        True,
        [0, 1, 2],
        lambda a, b: _on_rank_0(_cells(a), _cells(_edges(b))),
    ),
    "pruned_branch_with_computed_exchange": (
        _below_limit(
            _to_cells(_to_edges("b", 1.0)),
            _to_cells(_to_edges("b", 2.0)),
        ),
        [NUM_OWNED, 0],
        True,
        [0, 1],
        lambda a, b: _on_rank_0(_cells(_edges(b) + 1.0), _cells(_edges(b) + 2.0)),
    ),
    "upper_branch_first": (
        _from_limit(_to_cells(_to_edges("b", 1.0)), _to_cells(_to_edges("b", 2.0))),
        [2, 0],
        True,
        [0, 1],
        lambda a, b: np.where(
            (np.arange(NUM_POINTS) < 2)[:, None],
            _cells(_edges(b) + 2.0),
            _cells(_edges(b) + 1.0),
        ),
    ),
    "conditional": (
        im.if_("flag", _to_cells(_to_edges("b")), im.as_fieldop("deref")("b")),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: _cells(_edges(b)),
    ),
    "unread_conditional": (
        _below_limit(im.if_("flag", _to_cells(_to_edges("b")), "b"), "b"),
        [NUM_OWNED, 0],
        True,
        [0, 1],
        lambda a, b: _on_rank_0(_cells(_edges(b)), b),
    ),
    "unread_conditional_not_taken": (
        _below_limit(im.if_("flag", _to_cells(_to_edges("b")), "b"), "b"),
        [NUM_OWNED, 0],
        False,
        [0],
        lambda a, b: b,
    ),
    "around_conditional": (
        _exchanges_around_conditional(),
        [0, 0],
        True,
        [0, 1, 3, 4, 5],
        lambda a, b: _exchanges_around_conditional_reference(b, True),
    ),
    "around_conditional_not_taken": (
        _exchanges_around_conditional(),
        [0, 0],
        False,
        [0, 2, 3, 4, 5],
        lambda a, b: _exchanges_around_conditional_reference(b, False),
    ),
    "conditional_not_taken": (
        im.if_("flag", _to_cells(_to_edges("b")), im.as_fieldop("deref")("b")),
        [0, 0],
        False,
        [0],
        lambda a, b: b,
    ),
    "branches_of_bounded_condition": (
        _within_levels(_to_cells(_to_edges("b", 1.0)), _to_cells(_to_edges("b", 2.0))),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: _within_levels_reference(_cells(_edges(b) + 1.0), _cells(_edges(b) + 2.0)),
    ),
    "unread_branches_of_bounded_condition": (
        _below_limit(
            _within_levels(_to_cells(_to_edges("b", 1.0)), _to_cells(_to_edges("b", 2.0))), "b"
        ),
        [NUM_OWNED, 0],
        True,
        [0, 1],
        lambda a, b: _on_rank_0(
            _within_levels_reference(_cells(_edges(b) + 1.0), _cells(_edges(b) + 2.0)), b
        ),
    ),
    "float32": (
        _exchange_of_type(float32),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: _sum_of_types_reference(b, np.float32),
    ),
    "int32": (
        _exchange_of_type(int32),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: _sum_of_types_reference(b, np.int32),
    ),
    "tuple_with_different_types": (
        _exchange_of_tuple_with_types(float32, float64, int32),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: _sum_of_types_reference(b, np.float32, np.float64, np.int32),
    ),
    "scan": (
        _to_cells(_scan(_to_edges("b"))),
        [0, 0],
        True,
        [0, 1],
        lambda a, b: np.cumsum(np.where(np.arange(NUM_LEVELS) < 1, 0, _cells(_edges(b))), axis=1),
    ),
    "tuple": (
        im.let("t", _tuple_on_edges("b"))(
            im.as_fieldop(
                im.lambda_("x", "y")(
                    im.plus(
                        im.plus(
                            im.deref(im.shift("C2E", 0)("x")), im.deref(im.shift("C2E", 1)("x"))
                        ),
                        im.multiplies_(
                            2.0,
                            im.plus(
                                im.deref(im.shift("C2E", 0)("y")),
                                im.deref(im.shift("C2E", 1)("y")),
                            ),
                        ),
                    )
                )
            )(im.tuple_get(0, "t"), im.tuple_get(1, "t"))
        ),
        [0, 0],
        True,
        [0, 1],
        _tuple_reference,
    ),
}


@pytest.mark.parametrize("auto_optimize", [False, True])
@pytest.mark.parametrize("delivers_halo", [False, True])
def test_steps_in_a_row_on_simulated_ranks(
    delivers_halo: bool, auto_optimize: bool, tmp_path
) -> None:
    """The input `b` of a step is the output of the previous one, including the halo."""
    neighbors = ("C2E", "E2C")
    halo = dataclasses.replace(
        _halo(),
        is_available=_ValidNeighbors(neighbors),
        output_extents=((neighbors,),) if delivers_halo else (),
    )
    expr = _to_cells(_to_edges("b", 1.0), 2.0)
    translator = DaCeTranslator(
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=auto_optimize,
        auto_optimize_args={},
        async_sdfg_call=False,
        use_metrics=False,
    )
    sdfgs = [
        translator.generate_sdfg(_program(expr, NUM_OWNED + 2), _offset_provider(rank), halo)
        for rank in range(NUM_RANKS)
    ]
    compiled = [_compile(sdfg, tmp_path) for sdfg in sdfgs]
    expected = np.random.default_rng(42).random((NUM_POINTS, NUM_LEVELS))
    b = [expected[_global_indices(rank)] for rank in range(NUM_RANKS)]
    for _ in range(2):
        inputs = [[np.full_like(local, np.nan), local] for local in b]
        b, ids = _run_with_local_inputs(sdfgs, compiled, [0, 0], True, inputs)
        assert ids == [[0] if delivers_halo else []] * NUM_RANKS
        expected = _cells(_edges(expected) + 1.0) + 2.0
        np.testing.assert_allclose(_gather(b)[:, 1:], expected[:, 1:])
        for rank, local in enumerate(b):
            in_halo = local[NUM_OWNED:, 1:], expected[_global_indices(rank)][NUM_OWNED:, 1:]
            assert np.allclose(*in_halo) == delivers_halo
        if not delivers_halo:
            break


def test_static_output_domain_widening_writes_valid_halo_points(tmp_path) -> None:
    rank = 0
    halo = dataclasses.replace(
        _halo(), is_available=lambda name, chain: len(chain) <= 2, rank_dependent_params={}
    )
    expr = im.let("v", _to_edges("b"))(im.make_tuple("v", _to_cells("v")))
    output_types = ts.TupleType(types=[EDGE_FIELD, CELL_FIELD])
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("b", CELL_FIELD), im.sym("out", output_types)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.make_tuple(
                    im.domain(UNSTRUCTURED, {Edge: (0, NUM_OWNED), K: (1, NUM_LEVELS)}),
                    im.domain(UNSTRUCTURED, {Cell: (0, NUM_OWNED), K: (1, NUM_LEVELS)}),
                ),
                target=im.ref("out"),
            )
        ],
    )

    def descriptor(dim: common.Dimension) -> arguments.FieldDomainDescriptor:
        return arguments.FieldDomainDescriptor(
            common.Domain(
                dims=(dim, K),
                ranges=(common.UnitRange(0, NUM_OWNED + 2), common.UnitRange(0, NUM_LEVELS)),
            )
        )

    offset_provider = _offset_provider(rank)
    compilable = workflow.ConcreteArtifact(
        data=program,
        args=arguments.CompileTimeArgs(
            args=tuple(param.type for param in program.params),
            kwargs={},
            offset_provider=offset_provider,
            argument_descriptor_contexts={
                arguments.FieldDomainDescriptor: {
                    "b": descriptor(Cell),
                    "out": (descriptor(Edge), descriptor(Cell)),
                }
            },
        ),
    )
    translator = DaCeTranslator(
        device_type=core_defs.DeviceType.CPU,
        auto_optimize=False,
        auto_optimize_args={},
        async_sdfg_call=False,
        use_metrics=False,
        halo=halo,
    )
    sdfg = dace.SDFG.from_json(translator(compilable).source_code)
    compiled = _compile(sdfg, tmp_path)

    expected = np.random.default_rng(42).random((NUM_POINTS, NUM_LEVELS))
    indices = _global_indices(rank)
    b = expected[indices]
    out_edges = np.full((NUM_OWNED + 2, NUM_LEVELS), np.nan)
    out_cells = np.full_like(out_edges, np.nan)
    args = {
        **_field_args("b", Cell, b),
        **_field_args("out_0", Edge, out_edges),
        **_field_args("out_1", Cell, out_cells),
    }
    for name, connectivity in offset_provider.items():
        table = connectivity.ndarray.copy()
        identifier = sdfg_args.connectivity_identifier(name)
        args |= {
            identifier: table,
            f"__{identifier}_source_size": table.shape[0],
            f"__{identifier}_source_stride": table.shape[1],
            f"__{identifier}_neighbor_stride": 1,
        }
    names = sdfg.arglist()
    compiled(**{name: arg for name, arg in args.items() if name in names})

    expected_edges = _edges(expected)
    expected_cells = _cells(expected_edges)
    np.testing.assert_allclose(
        out_edges[: NUM_OWNED + 1, 1:], expected_edges[indices][: NUM_OWNED + 1, 1:]
    )
    np.testing.assert_allclose(out_cells[:NUM_OWNED, 1:], expected_cells[indices][:NUM_OWNED, 1:])
    assert np.isnan(out_edges[NUM_OWNED + 1 :]).all()
    assert np.isnan(out_edges[:, 0]).all()
    assert np.isnan(out_cells[NUM_OWNED:]).all()
    assert np.isnan(out_cells[:, 0]).all()


@pytest.mark.parametrize("auto_optimize", [False, True])
@pytest.mark.parametrize("name", PROGRAMS)
def test_run_on_simulated_ranks(name: str, auto_optimize: bool, tmp_path) -> None:
    expr, limits, flag, expected_ids, reference = PROGRAMS[name]
    sdfgs = [
        _translate(expr, limit, rank, auto_optimize=auto_optimize)
        for rank, limit in enumerate(limits)
    ]
    a, b, out, ids = _run_on_ranks(sdfgs, limits, flag, tmp_path)
    assert ids == [expected_ids] * NUM_RANKS
    np.testing.assert_allclose(out[:, 1:], reference(a, b)[:, 1:])
    assert np.isnan(out[:, 0]).all()


@pytest.mark.parametrize("auto_optimize", [False, True])
@pytest.mark.parametrize("name", ["two_dependent", "conditional", "around_conditional", "tuple"])
def test_exchanges_are_called_from_host_code_on_gpu(name: str, auto_optimize: bool) -> None:
    expr, *_ = PROGRAMS[name]
    device_type = core_defs.DeviceType.CUDA
    sdfg = _translate(expr, auto_optimize=auto_optimize, device_type=device_type)
    exchanges = _exchange_nodes(sdfg)
    num_exchanges = len(exchanges)
    num_exchanged_fields = sum(len(node.dims) for node, _ in exchanges.values())
    with gtx_wfdcommon.dace_context(device_type=device_type):
        sdfg.expand_library_nodes()
        copy_maps = _owned_copy_maps(sdfg)
        optimized_copy_maps = {
            "two_dependent": 1,
            "conditional": 1,
            "around_conditional": 1,
            "tuple": 1,
        }
        assert len(copy_maps) == (
            num_exchanged_fields if not auto_optimize else optimized_copy_maps[name]
        )
        assert all(map_.params == ["__halo_idx_1", "__halo_idx_0"] for map_ in copy_maps)
        code = sdfg.generate_code()

    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, dace.sdfg.nodes.MapEntry) and state.entry_node(node) is None:
            assert node.schedule == dace.ScheduleType.GPU_Device
    calls = {obj.language: 0 for obj in code}
    for obj in code:
        calls[obj.language] += obj.clean_code.count("reinterpret_cast<Exchange>(address)(")
    assert calls.pop("cpp") == num_exchanges
    assert not any(calls.values())


def test_exchange_chain_of_computed_fields_has_no_owned_copy() -> None:
    expr = _to_cells(_to_edges(_add("b", "b")))
    device_type = core_defs.DeviceType.CUDA
    sdfg = _translate(expr, auto_optimize=True, device_type=device_type)
    exchanges = _exchange_nodes(sdfg)
    assert len(exchanges) == 2
    assert all(
        in_edge.data.data == out_edge.data.data
        for node, state in exchanges.values()
        for in_edge, out_edge in node.field_edges(state)
    )
    with gtx_wfdcommon.dace_context(device_type=device_type):
        sdfg.expand_library_nodes()
    assert not _owned_copy_maps(sdfg)


def test_node_of_a_tuple() -> None:
    expr, *_ = PROGRAMS["tuple"]
    node, state = _exchange_nodes(_translate(expr, auto_optimize=False))[1]
    assert node.extent == [["C2E"]]
    assert node.dims == [["Edge", "K"]] * 2
    assert node.owned_offsets == (0, 0, 0, 0)
    for in_edge, out_edge in node.field_edges(state):
        assert in_edge.data.subset.size() == [NUM_OWNED, NUM_LEVELS - 1]
        assert out_edge.data.subset.size() == [NUM_OWNED + 2, NUM_LEVELS - 1]


def test_node_of_a_tuple_with_different_types() -> None:
    expr, *_ = PROGRAMS["tuple_with_different_types"]
    node, state = _exchange_nodes(_translate(expr, auto_optimize=False))[1]
    dtypes = [state.sdfg.arrays[out.data.data].dtype for _, out in node.field_edges(state)]
    assert dtypes == [dace.float32, dace.float64, dace.int32]


def test_lowering_of_owned_points_and_unread_tuple_element() -> None:
    def ranges(start: int, stop: int):
        return domain_utils.SymbolicDomain.from_expr(
            im.domain(UNSTRUCTURED, {Edge: (start, stop)})
        ).ranges

    exchanged = im.halo_exchange("t", [("C2E",)], 7)
    program = _program(im.let("t", im.make_tuple("a", "a"))(_to_cells(im.tuple_get(0, exchanged))))
    offset_provider_type = common.offset_provider_to_type(_offset_provider(0))
    program = infer_domain.infer_program(
        program,
        offset_provider=_offset_provider(0),
        owned_domains=ranges(3, 5),
        local_domains=ranges(1, 8),
    )
    sdfg = lowering.lower_program_to_sdfg(program, offset_provider_type)

    ((node, state),) = _exchange_nodes(sdfg).values()
    assert node.exchange_id == 7
    assert state.sdfg is not sdfg
    assert HALO_EXCHANGE_FUNCTION in sdfg.arglist()
    assert node.dims == [["Edge", "K"]]
    assert node.owned_offsets == (2, 0)
    ((in_edge, out_edge),) = node.field_edges(state)
    assert in_edge.data.subset.size() == [2, NUM_LEVELS - 1]
    assert in_edge.data.subset.min_element()[0] == 3 - dace.symbolic.pystr_to_symbolic(
        sdfg_args.range_start_symbol(in_edge.src.data, Edge).name
    )
    assert out_edge.data.subset.size() == [7, NUM_LEVELS - 1]


@pytest.mark.parametrize(
    "name",
    [
        "branches_of_bounded_condition",
        "unread_branches_of_bounded_condition",
        "upper_branch_first",
    ],
)
@pytest.mark.parametrize("rank", range(NUM_RANKS))
def test_exchanges_are_lowered_in_order_of_ids(name: str, rank: int) -> None:
    expr, limits, _, ids, _ = PROGRAMS[name]
    sdfg = _translate(expr, limits[rank], rank, auto_optimize=False)
    assert find_halo_exchanges(sdfg) == dict.fromkeys(ids, False)


def _new_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG(f"testee_{uuid.uuid4().hex}")
    sdfg.add_symbol(HALO_EXCHANGE_FUNCTION, dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    return sdfg


def _add_nested_exchange(sdfg: dace.SDFG, state: dace.SDFGState, id_: int, in_map: bool = False):
    inp, out = f"in{id_}", f"out{id_}"
    nested = _new_sdfg()
    _add_exchange(nested, nested.add_state(), id_, [inp], [out])
    symbols = {sym: sym for sym in nested.symbols}
    nsdfg_node = state.add_nested_sdfg(nested, {inp}, {out}, symbols)
    map_nodes = state.add_map("map", {"i": "0:3"}) if in_map else ()
    for name in (inp, out):
        sdfg.add_array(name, (4,), dace.float64)
    read, write = state.add_access(inp), state.add_access(out)
    memlets = [sdfg.make_array_memlet(name) for name in (inp, out)]
    state.add_memlet_path(read, *map_nodes[:1], nsdfg_node, dst_conn=inp, memlet=memlets[0])
    state.add_memlet_path(nsdfg_node, *map_nodes[1:], write, src_conn=out, memlet=memlets[1])
    return nsdfg_node


def _sdfg_with_two_exchanges(case: str) -> dace.SDFG:
    """The exchange 1 is always in a state of its own, except if the case is about its state."""
    sdfg = _new_sdfg()
    add = lambda state, id_: _add_exchange(sdfg, state, id_, [f"in{id_}"], [f"out{id_}"])
    match case:
        case "sequence":
            block = sdfg.add_state()
            add(block, 0)
        case "nested":
            block = sdfg.add_state()
            _add_nested_exchange(sdfg, block, 0)
        case "nested_in_map":
            block = sdfg.add_state()
            _add_nested_exchange(sdfg, block, 0, in_map=True)
        case "loop":
            block = dace.sdfg.state.LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
            sdfg.add_node(block, is_start_block=True)
            add(block.add_state(is_start_block=True), 0)
        case "loop_of_states":
            block = sdfg.add_state()
            add(block, 0)
            sdfg.add_edge(block, block, dace.InterstateEdge("i < 3", {"i": "i + 1"}))
        case "branch":
            block = dace.sdfg.state.ConditionalBlock("condition")
            sdfg.add_node(block, is_start_block=True)
            region = dace.sdfg.state.ControlFlowRegion("branch", sdfg=sdfg)
            block.add_branch("flag == 1", region)
            add(region.add_state(is_start_block=True), 0)
        case "branch_of_states":
            start, block = sdfg.add_state(is_start_block=True), sdfg.add_state()
            branch = sdfg.add_state()
            add(branch, 0)
            sdfg.add_edge(start, branch, dace.InterstateEdge("flag == 1"))
            sdfg.add_edge(start, block, dace.InterstateEdge("flag != 1"))
            sdfg.add_edge(branch, block, dace.InterstateEdge())
        case "reversed" | "duplicated":
            block = sdfg.add_state()
            _add_exchange(sdfg, block, 2 if case == "reversed" else 1, ["in0"], ["out0"])
        case "same_state":
            state = sdfg.add_state()
            state.add_nedge(add(state, 0), add(state, 1), dace.Memlet())
            return sdfg
        case "no_order_in_state":
            state = sdfg.add_state()
            add(state, 0)
            _add_nested_exchange(sdfg, state, 1)
            return sdfg
    add(sdfg.add_state_after(block), 1)
    return sdfg


@pytest.mark.parametrize(
    ("case", "is_conditional"),
    [
        ("sequence", False),
        ("nested", False),
        ("same_state", False),
        ("branch", True),
        ("branch_of_states", True),
    ],
)
def test_find_halo_exchanges(case: str, is_conditional: bool) -> None:
    sdfg = _sdfg_with_two_exchanges(case)
    sdfg.validate()
    assert find_halo_exchanges(sdfg) == {0: is_conditional, 1: False}


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("nested_in_map", "inside of a loop or map"),
        ("loop", "inside of a loop or map"),
        ("loop_of_states", "inside of a loop or map"),
        ("reversed", "duplicated or reordered"),
        ("duplicated", "duplicated or reordered"),
        ("no_order_in_state", "duplicated or reordered"),
    ],
)
def test_find_halo_exchanges_raises(case: str, message: str) -> None:
    with pytest.raises(RuntimeError, match=message):
        find_halo_exchanges(_sdfg_with_two_exchanges(case))


@pytest.mark.parametrize("found", [{0: False}, {0: False, 1: True}, {0: False, 1: False, 2: False}])
def test_exchanges_are_checked_before_optimization(found: dict[int, bool], monkeypatch) -> None:
    monkeypatch.setattr(library_nodes, "find_halo_exchanges", lambda sdfg: found)
    monkeypatch.setattr(
        gtx_transformations, "gt_auto_optimize", lambda *args, **kwargs: pytest.fail("optimized")
    )
    with pytest.raises(RuntimeError, match="lost or their condition changed"):
        _translate(_to_cells(_to_edges("b")))


def test_conditional_exchanges_are_found() -> None:
    sdfg = _translate(_exchanges_around_conditional())
    assert find_halo_exchanges(sdfg) == {0: False, 1: True, 2: True, 3: False, 4: False, 5: False}


@pytest.mark.parametrize("auto_optimize", [False, True])
def test_lost_exchange_raises(auto_optimize: bool, monkeypatch) -> None:
    monkeypatch.setattr(HaloExchange, "has_side_effects", lambda self, sdfg: False)
    expr, *_ = PROGRAMS["unread_on_one_rank"]
    if not auto_optimize:
        _translate(expr, auto_optimize=False)
        return
    with pytest.raises(RuntimeError, match="lost or their condition changed"):
        _translate(expr)


def test_unread_exchange_survives_simplify() -> None:
    expr, *_ = PROGRAMS["unread_on_one_rank"]
    sdfg = _translate(expr, auto_optimize=False)
    gtx_transformations.gt_simplify(sdfg)
    assert find_halo_exchanges(sdfg) == {0: False, 1: False}
    node, state = _exchange_nodes(sdfg)[1]
    assert all(state.out_degree(edge.dst) == 0 for edge in state.out_edges(node))


@pytest.mark.parametrize("nested_id", [None, 0, 1, 2])
def test_state_fusion_keeps_order_of_exchanges(nested_id: int | None) -> None:
    sdfg = _new_sdfg()
    state, nodes = None, []
    for id_ in (0, 1, 2):
        state = sdfg.add_state_after(state, f"s{id_}") if state else sdfg.add_state("s0")
        if id_ == nested_id:
            nodes.append(_add_nested_exchange(sdfg, state, id_))
        else:
            nodes.append(_add_exchange(sdfg, state, id_, [f"in{id_}"], [f"out{id_}"]))
    assert (
        sdfg.apply_transformations_repeated(gtx_transformations.GT4PyStateFusion, validate_all=True)
        == 2
    )
    (state,) = sdfg.states()
    for first, second in itertools.pairwise(nodes):
        assert second in state.successors(first)
    assert find_halo_exchanges(sdfg) == dict.fromkeys(range(3), False)


def _add_exchange(sdfg, state, id_, inputs, outputs, shape=(4,), owned=(4,), offset=(0,)):
    node = HaloExchange(
        f"exchange_{id_}",
        exchange_id=id_,
        extent=[["C2E"]],
        dims=[["Edge", "K"][: len(shape)]] * len(inputs),
        owned_offsets=[offset] * len(inputs),
    )
    state.add_node(node)
    for i, (inp, out) in enumerate(zip(inputs, outputs, strict=True)):
        for name, array_shape in ((inp, owned), (out, shape)):
            if name not in sdfg.arrays:
                sdfg.add_array(name, array_shape, dace.float64)
        state.add_edge(
            state.add_access(inp), None, node, node.input_conn(i), sdfg.make_array_memlet(inp)
        )
        state.add_edge(
            node, node.output_conn(i), state.add_access(out), None, sdfg.make_array_memlet(out)
        )
    return node


def test_expansion_passes_layout_and_copies_owned_points(tmp_path) -> None:
    sdfg = dace.SDFG("testee")
    sdfg.add_symbol(HALO_EXCHANGE_FUNCTION, dace.int64)
    sdfg.add_symbol("offset", dace.int64)
    state = sdfg.add_state()
    # the output of the first field is a part of a larger array in Fortran order
    sdfg.add_array("out0", (7, 3), dace.float64, strides=(1, 7))
    sdfg.add_array("in1", (2, 3), dace.float32)
    sdfg.add_array("out1", (5, 3), dace.float32)
    node = _add_exchange(
        sdfg,
        state,
        5,
        ["in0", "in1"],
        ["out0", "out1"],
        shape=(5, 3),
        owned=(2, 3),
        offset=(dace.symbolic.pystr_to_symbolic("offset"), 0),
    )
    (out_edge,) = state.out_edges_by_connector(node, node.output_conn(0))
    out_edge.data = dace.Memlet("out0[2:7, 0:3]")
    sdfg.validate()
    sdfg = dace.SDFG.from_json(sdfg.to_json())

    calls = []

    @EXCHANGE_FUNCTION_TYPE
    def exchange(id_, num_fields, data, itemsize, ndims, shape, strides, description):
        fields = _fields_from_pointers(num_fields, data, itemsize, ndims, shape, strides)
        calls.append(
            (
                id_,
                [f.shape for f in fields],
                [f.strides for f in fields],
                json.loads(description),
            )
        )
        for field in fields:
            field[3:] = field[1:3]

    in0 = np.arange(1.0, 7.0).reshape(2, 3).copy()
    in1 = np.arange(7.0, 13.0, dtype=np.float32).reshape(2, 3).copy()
    out0, out1 = np.zeros((7, 3), order="F"), np.zeros((5, 3), dtype=np.float32)
    _compile(sdfg, tmp_path)(
        in0=in0,
        in1=in1,
        out0=out0,
        out1=out1,
        offset=1,
        **{HALO_EXCHANGE_FUNCTION: ctypes.cast(exchange, ctypes.c_void_p).value},
    )
    assert calls == [
        (
            5,
            [(5, 3), (5, 3)],
            [(8, 56), (12, 4)],
            {"extent": [["C2E"]], "dims": [["Edge", "K"], ["Edge", "K"]]},
        )
    ]
    for out, inp in ((out0[2:], in0), (out1, in1)):
        np.testing.assert_array_equal(out, np.concatenate([np.zeros((1, 3)), inp, inp]))
    np.testing.assert_array_equal(out0[:2], 0)


def _make_in_place_exchange(
    input_subset: str = "1:5",
) -> tuple[dace.SDFG, dace.SDFGState, HaloExchange]:
    sdfg = dace.SDFG("in_place_expansion")
    sdfg.add_symbol(HALO_EXCHANGE_FUNCTION, dace.int64)
    sdfg.add_array("field", (6,), dace.float64)
    state = sdfg.add_state()
    node = _add_exchange(sdfg, state, 0, ["field"], ["field"], shape=(6,), owned=(6,), offset=(1,))
    (in_edge,) = state.in_edges_by_connector(node, node.input_conn(0))
    in_edge.data = dace.Memlet(f"field[{input_subset}]")
    return sdfg, state, node


def test_expansion_skips_owned_copy_for_in_place_exchange() -> None:
    sdfg, _, _ = _make_in_place_exchange()
    sdfg.validate()
    sdfg.expand_library_nodes()

    assert not [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.sdfg.nodes.MapEntry)
        and node.map.label.startswith("copy_owned_points")
    ]
    (call, call_state) = next(
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.sdfg.nodes.Tasklet) and node.label == "call_function"
    )
    (owned_edge,) = call_state.in_edges_by_connector(call, "owned_0")
    assert str(owned_edge.data.src_subset) == "1:5"


def test_in_place_expansion_preserves_owned_points(tmp_path) -> None:
    sdfg, _, _ = _make_in_place_exchange()

    @EXCHANGE_FUNCTION_TYPE
    def exchange(id_, num_fields, data, itemsize, ndims, shape, strides, description):
        (field,) = _fields_from_pointers(num_fields, data, itemsize, ndims, shape, strides)
        values = field.view(np.float64)
        values[0], values[-1] = 100.0, 200.0

    field = np.arange(6.0)
    _compile(sdfg, tmp_path)(
        field=field,
        **{HALO_EXCHANGE_FUNCTION: ctypes.cast(exchange, ctypes.c_void_p).value},
    )
    np.testing.assert_array_equal(field, [100.0, 1.0, 2.0, 3.0, 4.0, 200.0])


def test_in_place_exchange_rejects_inconsistent_subsets(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    sdfg, _, _ = _make_in_place_exchange("0:4")
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError, match="inconsistent subsets"):
        sdfg.validate()


def test_exchange_with_unknown_levels_raises() -> None:
    dynamic_offset = im.as_fieldop(
        im.lambda_("x", "o")(
            im.deref(im.shift("C2E", 0)(im.shift(im.cartesian_offset(K), im.deref("o"))("x")))
        )
    )("a", "k_offset")
    with pytest.raises(NotImplementedError, match="levels to exchange"):
        _translate(dynamic_offset)


def test_exchange_inside_of_a_map_is_invalid(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # dace writes invalid SDFGs to the working directory
    sdfg = dace.SDFG("testee")
    sdfg.add_symbol(HALO_EXCHANGE_FUNCTION, dace.int64)
    state = sdfg.add_state()
    node = _add_exchange(sdfg, state, 0, ["in0"], ["out0"])
    map_entry, map_exit = state.add_map("map", {"i": "0:2"})
    for edge in state.all_edges(node):
        state.remove_edge(edge)
        if edge.dst is node:
            state.add_memlet_path(
                edge.src, map_entry, node, dst_conn=edge.dst_conn, memlet=edge.data
            )
        else:
            state.add_memlet_path(
                node, map_exit, edge.dst, src_conn=edge.src_conn, memlet=edge.data
            )
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError, match="must not be inside of a map"):
        sdfg.validate()


def test_fuse_scan_inputs_raises() -> None:
    with pytest.raises(NotImplementedError, match="fuse_scan_inputs"):
        _translate(PROGRAMS["scan"][0], fuse_scan_inputs=True)


def test_program_without_exchanges_has_no_function_argument() -> None:
    sdfg = _translate(im.as_fieldop("deref")("b"))
    assert find_halo_exchanges(sdfg) == {}
    assert HALO_EXCHANGE_FUNCTION not in sdfg.arglist()


def _compile_single_exchange_program(exchange_function: int | None):
    toolchain = dace_backend.make_dace_toolchain(
        dace_factory.DaCeConfig(
            auto_optimize=False,
            cached_translation=False,
            use_backend_allocator_layout=False,
        ),
        translation=functools.partial(
            dace_factory.make_dace_translator,
            halo=dataclasses.replace(_halo(), rank_dependent_params={}),
            use_metrics=False,
        ),
        halo_exchange_function=exchange_function,
    )
    program = itir.Program(
        id="single_exchange",
        function_definitions=[],
        params=[im.sym("a", EDGE_FIELD), im.sym("out", CELL_FIELD)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=_to_cells("a"),
                domain=im.domain(UNSTRUCTURED, {Cell: (0, NUM_OWNED), K: (1, NUM_LEVELS)}),
                target=im.ref("out"),
            )
        ],
    )
    offset_provider = _offset_provider(0)
    compile_time_args = arguments.CompileTimeArgs(
        args=tuple(param.type for param in program.params),
        kwargs={},
        offset_provider=offset_provider,
        argument_descriptor_contexts={},
    )
    return toolchain.compile(program, compile_time_args), offset_provider


def test_toolchain_injects_exchange_function_on_every_call() -> None:
    calls = []
    descriptions = []

    @EXCHANGE_FUNCTION_TYPE
    def exchange(id_, num_fields, data, itemsize, ndims, shape, strides, description):
        fields = _fields_from_pointers(num_fields, data, itemsize, ndims, shape, strides)
        assert len(fields) == 1
        fields[0].view(np.float64)[NUM_OWNED:] = np.array([100.0, 200.0])[:, None]
        calls.append(id_)
        descriptions.append(json.loads(description))

    address = ctypes.cast(exchange, ctypes.c_void_p).value
    compiled, offset_provider = _compile_single_exchange_program(address)

    for seed in (0, 1000):
        a_data = np.full((NUM_OWNED + 2, NUM_LEVELS), np.nan)
        a_data[:NUM_OWNED] = seed + np.arange(NUM_OWNED * NUM_LEVELS).reshape(NUM_OWNED, NUM_LEVELS)
        a = constructors.as_field([Edge, K], a_data)
        out = constructors.as_field([Cell, K], np.full((NUM_OWNED + 2, NUM_LEVELS), np.nan))

        compiled(a, out=out, offset_provider=offset_provider)

        next_edges = np.concatenate([a_data[1:NUM_OWNED], np.full((1, NUM_LEVELS), 100.0)])
        expected = a_data[:NUM_OWNED] + next_edges
        np.testing.assert_allclose(out.ndarray[:NUM_OWNED, 1:], expected[:, 1:])

    assert calls == [0, 0]
    assert descriptions == [
        {"extent": [["C2E"]], "dims": [["Edge", "K"]]},
        {"extent": [["C2E"]], "dims": [["Edge", "K"]]},
    ]


def test_toolchain_requires_exchange_function() -> None:
    compiled, offset_provider = _compile_single_exchange_program(None)
    a = constructors.as_field([Edge, K], np.zeros((NUM_OWNED + 2, NUM_LEVELS)))
    out = constructors.as_field([Cell, K], np.full((NUM_OWNED + 2, NUM_LEVELS), np.nan))

    with pytest.raises(RuntimeError, match="halo exchange function is not set"):
        compiled(a, out=out, offset_provider=offset_provider)
    assert np.isnan(out.ndarray).all()


def _translation_cache_key(halo: HaloDescription) -> str:
    translator = dace_factory.make_dace_translator(
        dace_factory.DaCeConfig(cached_translation=False), halo=halo
    )
    cached = workflow.CachedStep.in_memory(step=translator, input_fingerprinter=lambda _: "input")
    return cached.cache_key(None)


def test_halo_description_is_picklable_and_part_of_translation_cache_key() -> None:
    halo = _halo()
    assert pickle.loads(pickle.dumps(halo)) == halo

    key = _translation_cache_key(halo)
    assert _translation_cache_key(dataclasses.replace(halo)) == key
    assert (
        _translation_cache_key(dataclasses.replace(halo, rank_dependent_params={"limit": 1})) != key
    )
    assert (
        _translation_cache_key(
            dataclasses.replace(halo, is_available=_Availability(max_chain_length=2))
        )
        != key
    )
