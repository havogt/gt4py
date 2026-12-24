# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py import eve
from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import split_halo_exchanges as sh
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.otf import arguments
from gt4py.next.type_system import type_specifications as ts


Cell = common.Dimension("Cell")
Edge = common.Dimension("Edge")
Vertex = common.Dimension("Vertex")
K = common.Dimension("K", kind=common.DimensionKind.VERTICAL)

float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
CELL_FIELD = ts.FieldType(dims=[Cell], dtype=float64)
EDGE_FIELD = ts.FieldType(dims=[Edge], dtype=float64)
CELL_K_FIELD = ts.FieldType(dims=[Cell, K], dtype=float64)

OFFSETS = {
    "E2C": (Edge, Cell),
    "C2E": (Cell, Edge),
    "E2V": (Edge, Vertex),
    "V2E": (Vertex, Edge),
}
OFFSET_PROVIDER_TYPE = {
    name: common.NeighborConnectivityType(
        domain=(origin, common.Dimension(name, kind=common.DimensionKind.LOCAL)),
        codomain=codomain,
        skip_value=None,
        dtype=np.dtype(np.int32),
        max_neighbors=2,
    )
    for name, (origin, codomain) in OFFSETS.items()
}

OWNED = {
    Cell: im.literal_from_value(3),
    Edge: im.literal_from_value(4),
    Vertex: im.literal_from_value(5),
}


class _Pool(utils.IDGeneratorPool):
    # the names must not collide with the ones the backend pipeline generates
    def value_factory(self, prefix):
        return super().value_factory("__placement" + prefix)


def _program(
    expr: itir.Expr, params: dict[str, ts.TypeSpec], *out_dims: tuple[common.Dimension, ...]
) -> itir.Program:
    domains = [
        im.domain(common.GridType.UNSTRUCTURED, {dim: (0, 1) for dim in dims}) for dims in out_dims
    ]
    out_types = [ts.FieldType(dims=list(dims), dtype=float64) for dims in out_dims]
    single = len(out_dims) == 1
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym(name, type_) for name, type_ in params.items()]
        + [im.sym("out", out_types[0] if single else ts.TupleType(types=out_types))],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=domains[0] if single else im.make_tuple(*domains),
                target=im.ref("out"),
            )
        ],
    )
    return type_inference.infer(program, offset_provider_type=OFFSET_PROVIDER_TYPE)


def _split(program: itir.Program) -> list[sh.Segment | sh.Exchange]:
    return sh.split_at_halo_exchanges(
        program,
        offset_provider_type=OFFSET_PROVIDER_TYPE,
        uids=_Pool(),
        owned_domains=OWNED,
    )


def _stencil(constant: float, *steps: str | None, num_results: int = 1):
    """Sum the constant and the arguments, each read at a neighbor or in place."""
    args = [f"a{i}" for i in range(len(steps))]
    result: itir.Expr = im.literal_from_value(constant)
    for arg, step in zip(args, steps, strict=True):
        result = im.plus(result, im.deref(arg if step is None else im.shift(step, 0)(arg)))
    if num_results > 1:
        result = im.make_tuple(*(im.plus(result, float(i)) for i in range(num_results)))
    return im.as_fieldop(im.lambda_(*args)(result))


def _read_at(step: str, expr: itir.Expr | str) -> itir.Expr:
    return im.as_fieldop(im.lambda_("a0")(im.deref(im.shift(step, 0)("a0"))))(expr)


def _kinds(items: list[sh.Segment | sh.Exchange]) -> list[str]:
    return [type(item).__name__ for item in items]


def _params(segment: sh.Segment) -> list[str]:
    return [str(param.id) for param in segment.program.params]


def _has_exchange(program: itir.Program) -> bool:
    return any(
        cpm.is_call_to(node, "halo_exchange")
        for node in program.pre_walk_values().if_isinstance(itir.FunCall)
    )


def test_structure():
    items = _split(
        _program(
            im.let("c", _stencil(1.0, "C2E")("a"))(
                _stencil(3.0, "C2E")(im.halo_exchange(_stencil(2.0, "E2C")("c"), [("C2E",)]))
            ),
            {"a": EDGE_FIELD},
            (Cell,),
        )
    )
    segment, exchange, final = items
    assert isinstance(segment, sh.Segment) and isinstance(exchange, sh.Exchange)
    assert isinstance(final, sh.Segment)
    assert exchange.extent == (("C2E",),)
    assert exchange.names == segment.outputs
    # the exchanged value is computed on the owned points of its own dimension
    assert not _has_exchange(segment.program)
    assert str(segment.program.body[0].domain) == "u⟨ Edgeₕ: [0, 4[ ⟩"
    assert _params(segment) == ["a", *segment.outputs]
    # the final segment writes the original output on its owned points, reading the exchange
    assert not _has_exchange(final.program)
    assert str(final.program.body[0].domain) == "u⟨ Cellₕ: [0, 1[ ⟩"
    assert final.outputs == ("out",)
    assert _params(final) == ["a", "out", *exchange.names]


def test_independent_exchanges_with_same_extent_are_merged():
    items = _split(
        _program(
            _stencil(1.0, "C2E", "C2E")(
                im.halo_exchange(_stencil(2.0, "E2C")(_stencil(1.0, "C2E")("a")), [("C2E",)]),
                im.halo_exchange(_stencil(4.0, "E2C")(_stencil(1.0, "C2E")("a")), [("C2E",)]),
            ),
            {"a": EDGE_FIELD},
            (Cell,),
        )
    )
    assert _kinds(items) == [
        "Segment",
        "Segment",
        "Exchange",
        "Segment",
    ]
    (segment, other, exchange, final) = items
    assert exchange.names == segment.outputs + other.outputs
    assert exchange.extent == (("C2E",),)
    assert _params(final) == ["out", *exchange.names]


def test_order_follows_dependencies():
    # the second exchange reads the first one's result
    items = _split(
        _program(
            _stencil(3.0, "C2E")(
                im.halo_exchange(
                    _stencil(2.0, "E2C")(im.halo_exchange(_stencil(1.0, "C2E")("a"), [("E2C",)])),
                    [("C2E",)],
                )
            ),
            {"a": EDGE_FIELD},
            (Cell,),
        )
    )
    assert _kinds(items) == ["Segment", "Exchange", "Segment", "Exchange", "Segment"]
    inner_segment, inner, outer_segment, outer, final = items
    assert inner.extent == (("E2C",),)
    assert outer.extent == (("C2E",),)
    assert not set(_params(inner_segment)) - set(inner_segment.outputs) & set(inner.names)
    assert set(_params(outer_segment)) >= set(inner.names)
    assert not set(_params(outer_segment)) - set(outer_segment.outputs) & set(outer.names)
    assert _params(final) == ["out", *outer.names]


def test_tuple_value():
    items = _split(
        _program(
            im.let("t", im.halo_exchange(_stencil(1.0, None, num_results=2)("a"), [("C2E",)]))(
                _stencil(3.0, "C2E", "C2E")(im.tuple_get(0, "t"), im.tuple_get(1, "t"))
            ),
            {"a": EDGE_FIELD},
            (Cell,),
        )
    )
    segment, exchange, final = items
    assert exchange.extent == (("C2E",),)
    assert segment.outputs == exchange.names
    (param,) = [p for p in segment.program.params if str(p.id) == exchange.names[0]]
    assert isinstance(param.type, ts.TupleType)
    assert str(segment.program.body[0].domain) == "{u⟨ Edgeₕ: [0, 4[ ⟩, u⟨ Edgeₕ: [0, 4[ ⟩}"
    assert _params(final) == ["out", *exchange.names]


def test_value_used_before_and_after_exchange():
    items = _split(
        _program(
            im.let("c", _stencil(1.0, "C2E")("a"))(
                _stencil(1.0, None, "C2E")(
                    "c", im.halo_exchange(_stencil(2.0, "E2C")("c"), [("C2E",)])
                )
            ),
            {"a": EDGE_FIELD},
            (Cell,),
        )
    )
    segment, exchange, final = items
    # the direct use of `c` is recomputed in the final segment, the exchanged use is a parameter
    assert _params(segment) == ["a", *exchange.names]
    assert _params(final) == ["a", "out", *exchange.names]
    assert final.program.params[-1].type == segment.program.params[-1].type


def test_input_exchange():
    items = _split(
        _program(
            _stencil(3.0, "C2E")(im.halo_exchange("a", [("C2E",)])), {"a": EDGE_FIELD}, (Cell,)
        )
    )
    segment, exchange, final = items
    assert exchange.extent == (("C2E",),)
    assert _params(segment) == ["a", *exchange.names]
    assert _params(final) == ["out", *exchange.names]


def test_no_exchange():
    items = _split(
        _program(
            im.let("c", _stencil(1.0, "C2E")("a"))(
                im.let("e", _stencil(2.0, "E2C")("c"))(_stencil(3.0, "C2E")("e"))
            ),
            {"a": EDGE_FIELD},
            (Cell,),
        )
    )
    (final,) = items
    assert isinstance(final, sh.Segment)
    assert final.outputs == ("out",)
    assert str(final.program.body[0].domain) == "u⟨ Cellₕ: [0, 1[ ⟩"


def test_vertical_dimension_of_exchange_segment():
    items = _split(
        _program(
            _stencil(3.0, None, "C2E")(
                "a", im.halo_exchange(_stencil(2.0, "E2C")("a"), [("C2E",)])
            ),
            {"a": CELL_K_FIELD},
            (Cell, K),
        )
    )
    segment, exchange, _ = items
    (output,) = exchange.names
    assert str(segment.program.body[0].domain) == (
        f"u⟨ Edgeₕ: [0, 4[, Kᵥ: [get_domain_range({output}, Kᵥ)[0], "
        f"get_domain_range({output}, Kᵥ)[1][ ⟩"
    )


# ----------------------------------------------------------------------------------
# numeric test: two fake ranks on a ring, run with gtfn_cpu, against the undecomposed result

RingDim = common.Dimension("Ring")
NextDim = common.Dimension("Next", kind=common.DimensionKind.LOCAL)
RING_FLOAT = ts.FieldType(dims=[RingDim], dtype=float64)
NEXT = "Next"
RING_OFFSET_PROVIDER_TYPE = {
    NEXT: common.NeighborConnectivityType(
        domain=(RingDim, NextDim),
        codomain=RingDim,
        skip_value=None,
        dtype=np.dtype(np.int32),
        max_neighbors=1,
    )
}


def _ring_program(expr: itir.Expr) -> itir.Program:
    program = itir.Program(
        id="ring",
        function_definitions=[],
        params=[im.sym("a", RING_FLOAT), im.sym("out", RING_FLOAT)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.get_field_domain(common.GridType.UNSTRUCTURED, "out", [RingDim]),
                target=im.ref("out"),
            )
        ],
    )
    return type_inference.infer(program, offset_provider_type=RING_OFFSET_PROVIDER_TYPE)


def _ring_connectivity(owned: int, halo: int, offset: int, size: int):
    """The local next-neighbour table of a rank owning `owned` points of a ring of `size`."""
    local_of = {(offset + local) % size: local for local in range(owned + halo)}
    table = np.full((owned + halo, 1), -1, dtype=np.int32)
    for local in range(owned + halo):
        target = (offset + local + 1) % size
        if target in local_of:
            table[local, 0] = local_of[target]
    return gtx.as_connectivity((RingDim, NextDim), RingDim, table, skip_value=None)


def _run_program(program: itir.Program, values: dict[str, gtx.Field], connectivity) -> None:
    args = [values[str(param.id)] for param in program.params]
    compile_time_args = arguments.CompileTimeArgs(
        args=tuple(param.type for param in program.params),
        kwargs={},
        offset_provider={NEXT: connectivity},
        column_axis=None,
        argument_descriptor_contexts={},
    )
    compiled = gtx.gtfn_cpu.compile(program, compile_time_args)
    compiled(*args, offset_provider={NEXT: connectivity})


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ring_numeric():
    size, owned, halo = 8, 4, 2
    rng = np.random.default_rng(0)
    a_global = rng.normal(size=size)

    # the undecomposed result: out[i] = a[(i + 2) % size]
    out_field = gtx.as_field([RingDim], np.full(size, np.nan))
    _run_program(
        _ring_program(_read_at(NEXT, _read_at(NEXT, "a"))),
        {"a": gtx.as_field([RingDim], a_global), "out": out_field},
        _ring_connectivity(size, 0, 0, size),
    )
    np.testing.assert_allclose(out_field.asnumpy(), np.roll(a_global, -2))

    # the placed program, split at the exchange
    placed = _ring_program(_read_at(NEXT, im.halo_exchange(_read_at(NEXT, "a"), [(NEXT,)])))
    items = sh.split_at_halo_exchanges(
        placed,
        offset_provider_type=RING_OFFSET_PROVIDER_TYPE,
        uids=_Pool(),
        owned_domains={RingDim: im.literal_from_value(owned)},
    )
    segment, exchange, final = items
    assert _kinds(items) == ["Segment", "Exchange", "Segment"]
    assert exchange.extent == ((NEXT,),)

    ranks = []
    for rank in range(size // owned):
        offset = rank * owned
        gidx = np.array([(offset + local) % size for local in range(owned + halo)])
        ranks.append(
            {
                "connectivity": _ring_connectivity(owned, halo, offset, size),
                "gidx": gidx,
                "a": gtx.as_field([RingDim], a_global[gidx]),
                "exchanged": gtx.as_field([RingDim], np.full(owned + halo, np.nan)),
                "out": gtx.as_field([RingDim], np.full(owned + halo, np.nan)),
            }
        )

    for rank in ranks:
        _run_program(
            segment.program,
            {"a": rank["a"], segment.outputs[0]: rank["exchanged"]},
            rank["connectivity"],
        )

    # the fake exchange: fill the extent points, the non-owned points reached from the owned
    # ones, with the value the rank owning them computed
    for rank in ranks:
        table = rank["connectivity"].asnumpy().reshape(-1)
        owned_locals = set(range(owned))
        for target in {int(table[local]) for local in owned_locals} - owned_locals:
            assert target >= 0
            global_target = int(rank["gidx"][target])
            donor = global_target // owned
            rank["exchanged"].asnumpy()[target] = ranks[donor]["exchanged"].asnumpy()[
                global_target % owned
            ]

    for rank in ranks:
        _run_program(
            final.program,
            {"out": rank["out"], exchange.names[0]: rank["exchanged"]},
            rank["connectivity"],
        )

    for rank, offset in zip(ranks, (0, owned), strict=True):
        got = rank["out"].asnumpy()[:owned]
        expected = np.roll(a_global, -2)[offset : offset + owned]
        np.testing.assert_allclose(got, expected)
        # nothing was computed outside the owned points, and no exchange filled them
    assert all(np.isnan(rank["out"].asnumpy()[owned:]).all() for rank in ranks)


def _run_with_identity_exchanges(expr: itir.Expr, domain: itir.Expr | None = None):
    """Run the split program on one rank, and the program in which no exchange is left."""
    size = 6

    @dataclasses.dataclass
    class RemoveExchanges(eve.NodeTranslator):
        def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
            node = self.generic_visit(node)
            return node.args[0] if cpm.is_call_to(node, "halo_exchange") else node

    def program(expr: itir.Expr) -> itir.Program:
        result = itir.Program(
            id="ring",
            function_definitions=[],
            params=[im.sym(name, RING_FLOAT) for name in ("a", "x", "out")],
            declarations=[],
            body=[
                itir.SetAt(
                    expr=expr,
                    domain=domain
                    or im.get_field_domain(common.GridType.UNSTRUCTURED, "out", [RingDim]),
                    target=im.ref("out"),
                )
            ],
        )
        return type_inference.infer(result, offset_provider_type=RING_OFFSET_PROVIDER_TYPE)

    def values() -> dict[str, gtx.Field]:
        arrays = {"a": np.arange(1.0, size + 1), "x": np.full(size, -7.0)}
        arrays["out"] = np.full(size, -99.0)
        return {name: gtx.as_field([RingDim], array) for name, array in arrays.items()}

    connectivity = _ring_connectivity(size, 0, 0, size)
    expected = values()
    _run_program(program(RemoveExchanges().visit(expr)), expected, connectivity)

    result = values()
    for item in sh.split_at_halo_exchanges(
        program(expr),
        offset_provider_type=RING_OFFSET_PROVIDER_TYPE,
        uids=_Pool(),
        owned_domains={RingDim: im.literal_from_value(size)},
    ):
        if isinstance(item, sh.Segment):
            for name in item.outputs:
                result.setdefault(name, gtx.as_field([RingDim], np.full(size, np.nan)))
            _run_program(item.program, result, connectivity)
    return result["out"].asnumpy(), expected["out"].asnumpy()


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "expr",
    [
        # the name of an input is bound to another value
        im.let("x", _stencil(5.0, None)("a"))(_read_at(NEXT, im.halo_exchange("x", [(NEXT,)]))),
        im.let("y", _stencil(1.0, None)("a"))(
            im.let("x", _stencil(2.0, None)("y"))(
                im.let("x", _stencil(3.0, None)("x"))(
                    _read_at(NEXT, im.halo_exchange(_stencil(4.0, None)("x"), [(NEXT,)]))
                )
            )
        ),
        # both values of a let are evaluated outside of it
        im.let(("x", _stencil(5.0, None)("a")), ("y", _stencil(6.0, None)("x")))(
            _read_at(NEXT, im.halo_exchange(_stencil(0.0, None, None)("x", "y"), [(NEXT,)]))
        ),
    ],
    ids=["projection", "shadowed", "parallel"],
)
def test_scopes(expr):
    result, expected = _run_with_identity_exchanges(expr)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_output_domain_is_kept():
    result, expected = _run_with_identity_exchanges(
        _read_at(NEXT, im.halo_exchange("a", [(NEXT,)])),
        domain=im.domain(common.GridType.UNSTRUCTURED, {RingDim: (2, 4)}),
    )
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(np.nonzero(expected != -99.0)[0], [2, 3])
