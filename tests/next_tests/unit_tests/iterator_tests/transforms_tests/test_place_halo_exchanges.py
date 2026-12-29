# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import itertools
import os
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from typing import TypeAlias

import numpy as np
import pytest

from gt4py import eve
from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import (
    concat_where,
    dead_code_elimination,
    expand_tuple_maps,
    group_halo_exchanges,
    inline_fundefs,
    inline_lifts,
    trace_shifts,
)
from gt4py.next.iterator.transforms.merge_let import MergeLet
from gt4py.next.iterator.transforms.normalize_shifts import NormalizeShifts
from gt4py.next.iterator.transforms.place_halo_exchanges import (
    Chain,
    HaloDescription,
    InfeasibleHaloExchangeError,
    IsAvailable,
    place_halo_exchanges,
)
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_info, type_specifications as ts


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
    "C2V": (Cell, Vertex),
    "V2C": (Vertex, Cell),
    "C2E2C": (Cell, Cell),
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


def _program(
    expr: itir.Expr, params: dict[str, ts.TypeSpec], *out_dims: tuple[common.Dimension, ...]
) -> itir.Program:
    domains = [
        im.domain(common.GridType.UNSTRUCTURED, {dim: (0, 1) for dim in dims}) for dims in out_dims
    ]
    out_types = [ts.FieldType(dims=list(dims), dtype=float64) for dims in out_dims]
    single = len(out_dims) == 1
    return itir.Program(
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


def _stencil(
    constant: float,
    *steps: str | None,
    num_results: int = 1,
    domain: common.Dimension | None = None,
) -> Callable[..., itir.FunCall]:
    args = [f"a{i}" for i in range(len(steps))]
    result: itir.Expr = im.literal_from_value(constant)
    for arg, step in zip(args, steps, strict=True):
        result = im.plus(result, im.deref(arg if step is None else im.shift(step, 0)(arg)))
    if num_results > 1:
        result = im.make_tuple(*(im.plus(result, float(i)) for i in range(num_results)))
    domain_expr = (
        im.domain(common.GridType.UNSTRUCTURED, {domain: (0, 1)}) if domain is not None else None
    )
    return im.as_fieldop(im.lambda_(*args)(result), domain_expr)


def _up_to(length: int, **input_length: int) -> IsAvailable:
    return lambda name, chain: len(chain) <= input_length.get(name, length)


def _normalize(program: itir.Program) -> itir.Program:
    program = MergeLet().visit(program)
    program = inline_fundefs.inline_fundefs(program)
    program = NormalizeShifts().visit(program)
    program = inline_lifts.InlineLifts().visit(program)
    program = concat_where.expand_tuple_args(program, offset_provider_type=OFFSET_PROVIDER_TYPE)
    program = expand_tuple_maps.ExpandTupleMaps.apply(
        program, uids=utils.IDGeneratorPool(), offset_provider_type=OFFSET_PROVIDER_TYPE
    )
    return dead_code_elimination.dead_code_elimination(
        program, uids=utils.IDGeneratorPool(), offset_provider_type=OFFSET_PROVIDER_TYPE
    )


def _place_unchecked(
    program: itir.Program, is_available: IsAvailable, output_extents: _OutputExtents = ()
) -> itir.Program:
    return place_halo_exchanges(
        _normalize(program),
        offset_provider_type=OFFSET_PROVIDER_TYPE,
        uids=utils.IDGeneratorPool(),
        halo=HaloDescription(
            is_available=is_available,
            owned_domains={},
            local_domains={},
            output_extents=output_extents,
        ),
    )


def _place(
    program: itir.Program, is_available: IsAvailable, output_extents: _OutputExtents = ()
) -> itir.Program:
    result = _place_unchecked(program, is_available, output_extents)
    _assert_valid_and_minimal(result, is_available, output_extents)
    return result


def _exchanges(program: itir.Program) -> list[itir.FunCall]:
    return [
        node
        for node in program.body[0].expr.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_call_to(node, "halo_exchange")
    ]


def _extent(exchange: itir.FunCall) -> list[Chain]:
    return [tuple(offset.value for offset in chain.args) for chain in exchange.args[1].args]


_Accesses: TypeAlias = "frozenset[Chain] | tuple[_Accesses, ...]"
_AccessesBySymbol: TypeAlias = dict[str, _Accesses]
_OutputExtents: TypeAlias = tuple[tuple[Chain, ...], ...]


def _flatten_accesses(accesses: _Accesses) -> frozenset[Chain]:
    return frozenset().union(*utils.flatten_nested_tuple((accesses,)))


def _union_accesses(*accesses: _Accesses) -> _Accesses:
    if not any(isinstance(a, tuple) for a in accesses):
        return frozenset().union(*accesses)
    length = max(len(a) for a in accesses if isinstance(a, tuple))
    promoted = [
        (*a, *([frozenset()] * (length - len(a)))) if isinstance(a, tuple) else (a,) * length
        for a in accesses
    ]
    return tuple(_union_accesses(*elements) for elements in zip(*promoted))


def _merge_accesses(a: _AccessesBySymbol, b: _AccessesBySymbol) -> _AccessesBySymbol:
    result = dict(a)
    for key, value in b.items():
        result[key] = _union_accesses(result[key], value) if key in result else value
    return result


def _shift_chain(shift: tuple) -> Chain:
    return tuple(
        offset.value
        for offset in shift[::2]
        if isinstance(offset, itir.OffsetLiteral)
        and isinstance(
            common.get_offset_type(OFFSET_PROVIDER_TYPE, offset.value),
            common.NeighborConnectivityType,
        )
    )


def _owned_accesses(accesses: _Accesses) -> _Accesses:
    if isinstance(accesses, tuple):
        return tuple(_owned_accesses(a) for a in accesses)
    return frozenset({()}) if accesses else accesses


_CONSTANT_PREFIX = "__constant_without_reads_"


def _trace_accesses(expr: itir.Expr, accesses: _Accesses) -> _AccessesBySymbol:
    if isinstance(expr, itir.SymRef):
        return {str(expr.id): accesses}
    if isinstance(expr, (itir.Literal, itir.AxisLiteral, itir.OffsetLiteral)):
        return {}
    if cpm.is_applied_as_fieldop(expr):
        outer = _flatten_accesses(accesses)
        shifts_per_arg = trace_shifts.trace_stencil(expr.fun.args[0], num_args=len(expr.args))
        result: _AccessesBySymbol = {}
        for arg, shifts in zip(expr.args, shifts_per_arg, strict=True):
            shifted = frozenset(
                (*outer_chain, *_shift_chain(shift)) for outer_chain in outer for shift in shifts
            )
            result = _merge_accesses(result, _trace_accesses(arg, shifted))
        if (
            not result
            and expr.type is not None
            and any(
                dim.kind == common.DimensionKind.HORIZONTAL
                for element in type_info.primitive_constituents(expr.type)
                for dim in type_info.extract_dims(element)
            )
        ):
            result[f"{_CONSTANT_PREFIX}{id(expr)}"] = accesses
        return result
    if cpm.is_let(expr):
        body_accesses = _trace_accesses(expr.fun.expr, accesses)
        params = [str(param.id) for param in expr.fun.params]
        result = {k: v for k, v in body_accesses.items() if k not in params}
        for param, arg in zip(params, expr.args, strict=True):
            if param in body_accesses and _flatten_accesses(body_accesses[param]):
                result = _merge_accesses(result, _trace_accesses(arg, body_accesses[param]))
        return result
    if cpm.is_call_to(expr, "make_tuple"):
        elements = accesses if isinstance(accesses, tuple) else (accesses,) * len(expr.args)
        result = {}
        for arg, element_accesses in zip(expr.args, elements, strict=True):
            result = _merge_accesses(result, _trace_accesses(arg, element_accesses))
        return result
    if cpm.is_call_to(expr, "tuple_get"):
        index = int(expr.args[0].value)
        tuple_accesses = tuple(accesses if i == index else frozenset() for i in range(index + 1))
        return _trace_accesses(expr.args[1], tuple_accesses)
    if cpm.is_call_to(expr, "if_"):
        cond, true_branch, false_branch = expr.args
        result = _trace_accesses(cond, _flatten_accesses(accesses))
        for branch in (true_branch, false_branch):
            result = _merge_accesses(result, _trace_accesses(branch, accesses))
        return result
    if cpm.is_call_to(expr, "concat_where"):
        return _merge_accesses(
            _trace_accesses(expr.args[1], accesses), _trace_accesses(expr.args[2], accesses)
        )
    if cpm.is_call_to(expr, "broadcast"):
        return _trace_accesses(expr.args[0], accesses)
    if cpm.is_call_to(expr, "halo_exchange"):
        return _trace_accesses(expr.args[0], _owned_accesses(accesses))
    if cpm.is_call_to(expr, ("index", "unstructured_domain", "cartesian_domain")):
        return {}
    if cpm.is_call_to(expr, ("plus", "minus", "multiplies", "divides", "cast_")):
        result = {}
        for arg in expr.args:
            result = _merge_accesses(result, _trace_accesses(arg, _flatten_accesses(accesses)))
        return result
    raise ValueError(f"Unsupported expression: '{expr}'.")


@dataclasses.dataclass(frozen=True)
class _Violation:
    value: str
    chain: Chain
    reason: str


@dataclasses.dataclass
class _LabelExchanges(eve.NodeTranslator):
    extents: dict[str, list[Chain]] = dataclasses.field(default_factory=dict)

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        node = self.generic_visit(node)
        if not cpm.is_call_to(node, "halo_exchange"):
            return node
        label = f"exchange_{len(self.extents)}"
        self.extents[label] = _extent(node)
        return im.if_(True, itir.SymRef(id=label), node)


def _available_on_whole_chain(is_available: IsAvailable, name: str | None, chain: Chain) -> bool:
    return all(is_available(None, chain[:i]) for i in range(1, len(chain))) and is_available(
        name, chain
    )


def _violations(
    program: itir.Program, is_available: IsAvailable, output_extents: _OutputExtents = ()
) -> list[_Violation]:
    labeler = _LabelExchanges()
    labeled = labeler.visit(program.body[0].expr)
    demanded_outputs = [frozenset({(), *extent}) for extent in output_extents or [()]]
    accesses = _trace_accesses(
        labeled, demanded_outputs[0] if len(demanded_outputs) == 1 else tuple(demanded_outputs)
    )
    violations = [
        _Violation(str(param.id), chain, "input not available")
        for param in program.params
        for chain in sorted(_flatten_accesses(accesses.get(str(param.id), frozenset())))
        if chain and not _available_on_whole_chain(is_available, str(param.id), chain)
    ]
    violations.extend(
        _Violation(name, chain, "computed value not available")
        for name, demanded in accesses.items()
        if name.startswith(_CONSTANT_PREFIX)
        for chain in sorted(_flatten_accesses(demanded))
        if chain and not _available_on_whole_chain(is_available, None, chain)
    )
    for label, extent in labeler.extents.items():
        violations.extend(
            _Violation(label, chain, "extent not in the local halo")
            for chain in extent
            if not _available_on_whole_chain(is_available, None, chain)
        )
        violations.extend(
            _Violation(label, chain, "read outside of the extent")
            for chain in sorted(_flatten_accesses(accesses.get(label, frozenset())))
            if chain and chain not in extent
        )
    return violations


def _ids_in_order_of_evaluation(expr: itir.Expr) -> list[int]:
    if not isinstance(expr, itir.FunCall):
        return []
    ids = [id_ for arg in expr.args for id_ in _ids_in_order_of_evaluation(arg)]
    if cpm.is_let(expr):
        ids += _ids_in_order_of_evaluation(expr.fun.expr)
    if cpm.is_call_to(expr, "halo_exchange"):
        ids.append(int(expr.args[2].value))
    return ids


@dataclasses.dataclass
class _ReplaceExchange(eve.NodeTranslator):
    index: int
    extent: list[Chain] | None
    count: int = 0

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        is_exchange = cpm.is_call_to(node, "halo_exchange")
        index = self.count
        self.count += is_exchange
        node = self.generic_visit(node)
        if not is_exchange or index != self.index:
            return node
        return (
            node.args[0] if self.extent is None else im.halo_exchange(node.args[0], self.extent, 0)
        )


class _SplitMessages(eve.NodeTranslator):
    """Exchange each value by itself, only values that are exchanged together are in a `make_tuple`."""

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        node = self.generic_visit(node)
        if cpm.is_call_to(node, "halo_exchange") and cpm.is_call_to(node.args[0], "make_tuple"):
            return im.make_tuple(
                *(im.call("halo_exchange")(value, *node.args[1:]) for value in node.args[0].args)
            )
        return node


def _split_messages(program: itir.Program) -> itir.Program:
    return type_inference.infer(
        _SplitMessages().visit(program), offset_provider_type=OFFSET_PROVIDER_TYPE
    )


def _num_values(exchange: itir.FunCall) -> int:
    arg = exchange.args[0]
    return len(arg.args) if cpm.is_call_to(arg, "make_tuple") else 1


def _assert_valid_and_minimal(
    program: itir.Program, is_available: IsAvailable, output_extents: _OutputExtents = ()
) -> None:
    assert _violations(program, is_available, output_extents) == []
    assert _ids_in_order_of_evaluation(program.body[0].expr) == list(
        range(len(_exchanges(program)))
    )
    program = _split_messages(program)
    assert _violations(program, is_available, output_extents) == []
    for i, exchange in enumerate(_exchanges(program)):
        assert _violations(_ReplaceExchange(i, None).visit(program), is_available, output_extents)
        extent = _extent(exchange)
        for chain in extent:
            others = [c for c in extent if c != chain]
            shortened = [*others, *([chain[:-1]] if len(chain) > 1 else [])]
            for reduced in (others, shortened):
                if reduced:
                    assert _violations(
                        _ReplaceExchange(i, reduced).visit(program), is_available, output_extents
                    )


def test_chain_of_stencils() -> None:
    testee = _program(
        im.let("c", _stencil(1.0, "C2E")("a"))(
            im.let("e", _stencil(2.0, "E2C")("c"))(_stencil(3.0, "C2E")("e"))
        ),
        {"a": EDGE_FIELD},
        (Cell,),
    )
    assert _exchanges(_place(testee, _up_to(3))) == []

    (exchange,) = _exchanges(_place(testee, _up_to(2)))
    assert _extent(exchange) == [("C2E",)]
    assert exchange.args[0].args[0].args[0] == im.ref("a")

    assert [_extent(e) for e in _exchanges(_place(testee, _up_to(1)))] == [
        [("C2E",)],
        [("E2C",)],
    ]


def test_exact_result() -> None:
    testee = _program(
        im.as_fieldop(im.lambda_("x")(im.deref(im.shift("E2C", 0)("x"))))(
            im.as_fieldop(im.lambda_("y")(im.deref(im.shift("C2E", 1)("y"))))("a")
        ),
        {"a": EDGE_FIELD},
        (Edge,),
    )
    result = _place(testee, _up_to(1))
    arg = "__stencil_arg0"
    assert result.body[0].expr == im.as_fieldop(im.lambda_(arg)(im.deref(im.shift("E2C", 0)(arg))))(
        im.let(
            "__halo_exchange_0",
            im.halo_exchange(
                im.as_fieldop(im.lambda_(arg)(im.deref(im.shift("C2E", 1)(arg))))("a"),
                [("E2C",)],
                0,
            ),
        )("__halo_exchange_0")
    )
    assert result.body[0].expr.type == EDGE_FIELD


def test_value_closest_to_the_output_is_preferred() -> None:
    testee = _program(
        _stencil(3.0, "E2C")(_stencil(2.0, None)(_stencil(1.0, "C2E")("a"))),
        {"a": EDGE_FIELD},
        (Edge,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert "2.0" in str(exchange.args[0].fun)


def test_equal_expressions_are_exchanged_once() -> None:
    def shared(param: str) -> itir.Expr:
        return im.as_fieldop(im.lambda_(param)(im.deref(im.shift("C2E", 0)(param))))("a")

    testee = _program(
        im.make_tuple(_stencil(1.0, "E2C")(shared("x")), _stencil(2.0, "C2E2C")(shared("y"))),
        {"a": EDGE_FIELD},
        (Edge,),
        (Cell,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert _extent(exchange) == [("C2E2C",), ("E2C",)]


def test_tuple_value_is_exchanged_as_a_whole() -> None:
    pair = im.as_fieldop(
        im.lambda_("x")(
            im.make_tuple(im.deref(im.shift("C2E", 0)("x")), im.deref(im.shift("C2E", 1)("x")))
        )
    )("a")
    testee = _program(
        im.let("t", pair)(
            _stencil(1.0, "E2C", "E2C", None)(
                im.tuple_get(0, "t"), im.tuple_get(1, "t"), _stencil(2.0, None)("a")
            )
        ),
        {"a": EDGE_FIELD},
        (Edge,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert exchange.type == ts.TupleType(types=[CELL_FIELD, CELL_FIELD])


def test_one_field_is_preferred_over_a_tuple() -> None:
    pair = im.as_fieldop(
        im.lambda_("x")(im.make_tuple(im.deref("x"), im.plus(im.deref("x"), 1.0)))
    )(_stencil(1.0, "C2E")("a"))
    testee = _program(
        im.let("t", pair)(_stencil(2.0, "E2C", "E2C")(im.tuple_get(0, "t"), im.tuple_get(1, "t"))),
        {"a": EDGE_FIELD},
        (Edge,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert exchange.type == CELL_FIELD


def test_demand_passes_through_if() -> None:
    bool_ = ts.ScalarType(kind=ts.ScalarKind.BOOL)
    testee = _program(
        _stencil(3.0, "E2C")(im.if_("flag", _stencil(1.0, "C2E")("a"), _stencil(2.0, None)("b"))),
        {"flag": bool_, "a": EDGE_FIELD, "b": CELL_FIELD},
        (Edge,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert "1.0" in str(exchange.args[0].fun)


def test_demand_passes_through_concat_where() -> None:
    testee = _program(
        _stencil(3.0, "C2E2C")(
            im.concat_where(
                im.domain(common.GridType.UNSTRUCTURED, {K: (0, 1)}),
                _stencil(1.0, "C2E2C")("a"),
                _stencil(2.0, None)("b"),
            )
        ),
        {"a": CELL_K_FIELD, "b": CELL_K_FIELD},
        (Cell, K),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert "1.0" in str(exchange.args[0].fun)


def test_vertical_offsets_and_fields_are_ignored() -> None:
    k_field = ts.FieldType(dims=[K], dtype=float64)
    stencil = im.as_fieldop(
        im.lambda_("x", "k")(
            im.plus(
                im.deref(im.shift(im.cartesian_offset(K), 1)(im.shift("C2E2C", 0)("x"))),
                im.deref("k"),
            )
        )
    )
    testee = _program(
        stencil(stencil("a", "k"), _stencil(1.0, None)("k")),
        {"a": CELL_K_FIELD, "k": k_field},
        (Cell, K),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert _extent(exchange) == [("C2E2C",)]


def test_values_with_neighbors_are_not_exchanged() -> None:
    neighbors = im.as_fieldop(im.lambda_("x")(im.neighbors("C2E", "x")))("a")
    total = im.as_fieldop(
        im.lambda_("x")(
            im.call(im.call("reduce")("plus", im.literal_from_value(0.0)))(im.deref("x"))
        )
    )(neighbors)
    testee = _program(_stencil(1.0, "E2C")(total), {"a": EDGE_FIELD}, (Edge,))
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert exchange.type == CELL_FIELD


def test_input_is_exchanged() -> None:
    testee = _program(
        _stencil(1.0, "C2E", "C2E", None)(im.tuple_get(0, "t"), im.tuple_get(1, "t"), "b"),
        {"t": ts.TupleType(types=[EDGE_FIELD, EDGE_FIELD]), "b": CELL_FIELD},
        (Cell,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1, t=0)))
    assert exchange.args[0] == im.make_tuple(im.tuple_get(0, "t"), im.tuple_get(1, "t"))

    testee = _program(_stencil(1.0, "C2E")("a"), {"a": EDGE_FIELD}, (Cell,))
    (exchange,) = _exchanges(_place(testee, _up_to(1, a=0)))
    assert exchange.args[0] == im.ref("a")
    assert _extent(exchange) == [("C2E",)]


def _canonical(constant: float, *steps: str | None) -> Callable[..., itir.FunCall]:
    """The stencil given by `_stencil` with the names of the parameters it has in the result."""
    args = [f"__stencil_arg{i}" for i in range(len(steps))]
    reads = [im.deref(a if s is None else im.shift(s, 0)(a)) for a, s in zip(args, steps)]
    result = im.plus(reads[0], constant)
    for read in reads[1:]:
        result = im.plus(result, read)
    return im.as_fieldop(im.lambda_(*args)(result))


def _message(id_: int, chain: Chain, *values: itir.Expr | str) -> tuple[str, itir.Expr]:
    return f"__halo_exchange_{id_}", im.halo_exchange(im.make_tuple(*values), [chain], id_)


def _element(id_: int, index: int) -> itir.Expr:
    return im.tuple_get(index, f"__halo_exchange_{id_}")


def test_independent_values_are_exchanged_together() -> None:
    testee = _program(
        _stencil(3.0, "C2E", "C2E")(_stencil(1.0, "E2C")("b"), _stencil(2.0, "E2C")("b")),
        {"b": CELL_FIELD},
        (Cell,),
    )
    result = _place(testee, _up_to(1))
    assert result.body[0].expr == im.let(
        *_message(0, ("C2E",), _canonical(1.0, "E2C")("b"), _canonical(2.0, "E2C")("b"))
    )(_canonical(3.0, "C2E", "C2E")(_element(0, 0), _element(0, 1)))


def test_exchanges_of_two_levels_give_two_messages() -> None:
    vertices = [_stencil(float(i), "V2E")("a") for i in (1, 2)]
    testee = _program(
        im.let(("u", vertices[0]), ("v", vertices[1]))(
            im.let("w", _stencil(3.0, "E2V", "E2V")("u", "v"))(
                im.let("x", _stencil(4.0, "V2E", None)("w", "u"))(
                    im.let("y", _stencil(5.0, "V2E", None)("w", "v"))(
                        _stencil(6.0, "C2V", "C2V")("x", "y")
                    )
                )
            )
        ),
        {"a": EDGE_FIELD},
        (Cell,),
    )
    result = _place(testee, lambda _, chain: len(chain) <= 1 or chain == ("V2E", "E2V"))
    first = _message(0, ("V2E", "E2V"), *(_canonical(float(i), "V2E")("a") for i in (1, 2)))
    second = _message(
        1,
        ("C2V",),
        *(
            _canonical(constant, "V2E", None)("w", _element(0, i))
            for i, constant in enumerate((4.0, 5.0))
        ),
    )
    w = _canonical(3.0, "E2V", "E2V")(_element(0, 0), _element(0, 1))
    assert result.body[0].expr == im.let(*first)(
        im.let("w", w)(
            im.let(*second)(_canonical(6.0, "C2V", "C2V")(_element(1, 0), _element(1, 1)))
        )
    )


def _dependent() -> itir.Expr:
    return _stencil(3.0, "C2E")(_stencil(2.0, "E2C")(_stencil(1.0, "C2E")("a")))


def _different_extents() -> itir.Expr:
    return im.let("v", _stencil(1.0, "E2C")("b"))(
        _stencil(2.0, "C2E", "C2E2C")("v", _stencil(3.0, "C2E")("a"))
    )


def _different_dimensions() -> itir.Expr:
    return _stencil(3.0, "C2E", "C2V")(_stencil(1.0, "E2C")("b"), _stencil(2.0, "V2E")("a"))


def _in_branches() -> itir.Expr:
    return im.if_(
        "flag",
        _stencil(3.0, "C2E", "C2E")(_stencil(1.0, "E2C")("b"), _stencil(2.0, "E2C")("b")),
        _stencil(4.0, "C2E")(_stencil(5.0, "E2C")("b")),
    )


@pytest.mark.parametrize(
    ("make_expr", "num_exchanges"),
    [(_dependent, 2), (_different_extents, 2), (_different_dimensions, 2), (_in_branches, 3)],
)
def test_not_exchanged_together(
    make_expr: Callable[[], itir.Expr], num_exchanges: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {
        "flag": ts.ScalarType(kind=ts.ScalarKind.BOOL),
        "a": EDGE_FIELD,
        "b": CELL_FIELD,
    }
    testee = _program(make_expr(), params, (Cell,))
    result = _place(testee, _up_to(1))
    assert [_num_values(exchange) for exchange in _exchanges(result)] == [1] * num_exchanges

    monkeypatch.setattr(group_halo_exchanges, "group_halo_exchanges", lambda expr, uids: expr)
    assert _place(testee, _up_to(1)) == result


def test_exchanges_in_a_branch_next_to_a_message() -> None:
    conditional = im.if_("flag", _stencil(1.0, "C2E")(_stencil(2.0, "E2C")("b")), "b")
    testee = _program(
        _stencil(3.0, "C2E", "C2E")(
            _stencil(4.0, "E2C")("b"), _stencil(5.0, None)(_stencil(6.0, "E2C")(conditional))
        ),
        {"flag": ts.ScalarType(kind=ts.ScalarKind.BOOL), "b": CELL_FIELD},
        (Cell,),
    )
    exchanges = _exchanges(_place(testee, _up_to(1)))
    # the exchanges in the branch are evaluated before, as an argument of the message needs them
    assert [(e.args[2].value, _num_values(e)) for e in exchanges] == [("2", 2), ("1", 1), ("0", 1)]


def test_inputs_and_computed_values_are_exchanged_together() -> None:
    testee = _program(
        _stencil(1.0, "C2E", "C2E", "C2E", None)(
            _stencil(2.0, "E2C")("b"), im.tuple_get(1, "t"), "a", im.tuple_get(0, "t")
        ),
        {"a": EDGE_FIELD, "b": CELL_FIELD, "t": ts.TupleType(types=[CELL_FIELD, EDGE_FIELD])},
        (Cell,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1, a=0, t=0)))
    assert exchange.args[0] == im.make_tuple("a", im.tuple_get(1, "t"), _canonical(2.0, "E2C")("b"))


def test_tuple_value_and_field_are_exchanged_together() -> None:
    testee = _program(
        im.let("t", _stencil(1.0, "E2C", num_results=2)("b"))(
            _stencil(2.0, "C2E", "C2E", "C2E")(
                im.tuple_get(0, "t"), im.tuple_get(1, "t"), _stencil(3.0, "E2C")("b")
            )
        ),
        {"b": CELL_FIELD},
        (Cell,),
    )
    (exchange,) = _exchanges(_place(testee, _up_to(1)))
    assert exchange.type == ts.TupleType(
        types=[ts.TupleType(types=[EDGE_FIELD, EDGE_FIELD]), EDGE_FIELD]
    )


def test_value_in_a_branch_of_concat_where_is_exchanged_together_with_others() -> None:
    condition = im.domain(common.GridType.UNSTRUCTURED, {K: (0, 1)})
    edge_k_field = ts.FieldType(dims=[Edge, K], dtype=float64)
    testee = _program(
        im.concat_where(
            condition,
            im.let("v", _stencil(1.0, "E2C")("b"))(_stencil(2.0, "C2E")("v")),
            _stencil(3.0, "C2E")("a"),
        ),
        {"a": edge_k_field, "b": CELL_K_FIELD},
        (Cell, K),
    )
    result = _place(testee, _up_to(1, a=0))
    assert result.body[0].expr == im.let(*_message(0, ("C2E",), "a", _canonical(1.0, "E2C")("b")))(
        im.concat_where(
            condition,
            _canonical(2.0, "C2E")(_element(0, 1)),
            _canonical(3.0, "C2E")(_element(0, 0)),
        )
    )


def test_output_in_the_halo() -> None:
    testee = _program(
        im.let("c", _stencil(1.0, "C2E")("a"))(im.make_tuple("c", _stencil(2.0, "E2C")("c"))),
        {"a": EDGE_FIELD},
        (Cell,),
        (Edge,),
    )
    assert _exchanges(_place(testee, _up_to(2))) == []
    assert _exchanges(_place(testee, _up_to(2), ((("E2C",),), ()))) == []

    (exchange,) = _exchanges(_place(testee, _up_to(2), ((("C2E", "E2C"),), ())))
    assert _extent(exchange) == [("C2E", "E2C"), ("E2C",)]
    assert "1.0" in str(exchange.args[0].fun)


def test_unchanged_input_is_exchanged_for_an_output_in_the_halo() -> None:
    testee = _program(im.ref("a"), {"a": EDGE_FIELD}, (Edge,))
    assert _exchanges(_place(testee, _up_to(1, a=0))) == []
    assert _exchanges(_place(testee, _up_to(1), ((("C2E",),),))) == []

    (exchange,) = _exchanges(_place(testee, _up_to(1, a=0), ((("C2E",),),)))
    assert _extent(exchange) == [("C2E",)]


def test_output_outside_of_the_halo_is_infeasible() -> None:
    testee = _program(_stencil(1.0, None)("a"), {"a": EDGE_FIELD}, (Edge,))
    with pytest.raises(InfeasibleHaloExchangeError, match=r"\('C2E',\)"):
        _place(testee, _up_to(0), ((("C2E",),),))


def test_number_of_output_extents_is_checked() -> None:
    testee = _program(im.ref("a"), {"a": EDGE_FIELD}, (Edge,))
    with pytest.raises(ValueError, match="extents of 1 outputs, got 2"):
        _place(testee, _up_to(1), ((), ()))


@pytest.mark.parametrize("chain", [("E2C",), ("E2C", "E2C"), ("C2E", "V2E"), ("unknown",), ()])
def test_output_extent_must_end_at_the_output(chain: Chain) -> None:
    testee = _program(im.ref("a"), {"a": EDGE_FIELD}, (Edge,))
    _place(testee, _up_to(2), ((("E2C", "C2E"),),))
    with pytest.raises(ValueError, match="does not end at points of output 0"):
        _place(testee, _up_to(2), ((chain,),))


def test_infeasible() -> None:
    testee = _program(_stencil(1.0, "C2E")("a"), {"a": EDGE_FIELD}, (Cell,))
    with pytest.raises(InfeasibleHaloExchangeError, match=r"input 'a'.*\('C2E',\)") as exc_info:
        _place(testee, _up_to(0))
    assert (exc_info.value.input_name, exc_info.value.chain) == ("a", ("C2E",))


def test_infeasible_field_of_a_tuple_input_is_reported() -> None:
    list_type = ts.ListType(
        element_type=float64,
        offset_type=common.Dimension("C2E", kind=common.DimensionKind.LOCAL),
    )
    list_field = ts.FieldType(dims=[Cell], dtype=list_type)
    lists = [im.list_get(0, im.deref(im.shift("E2C", 0)(name))) for name in ("x", "z")]
    stencil = im.lambda_("x", "y", "z")(
        im.plus(im.plus(lists[0], im.deref(im.shift("E2C", 0)("y"))), lists[1])
    )
    testee = _program(
        im.as_fieldop(stencil)(im.tuple_get(0, "t"), im.tuple_get(1, "t"), "b"),
        {"t": ts.TupleType(types=[list_field, CELL_FIELD]), "b": list_field},
        (Edge,),
    )
    with pytest.raises(InfeasibleHaloExchangeError, match="input 't'"):
        _place(testee, lambda name, chain: name is None)


@pytest.mark.parametrize("dim", [Cell, K])
def test_scipy_is_not_needed_without_exchanges(
    dim: common.Dimension, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "scipy", None)
    testee = _program(
        _stencil(1.0, None)("a"), {"a": ts.FieldType(dims=[dim], dtype=float64)}, (dim,)
    )
    assert _exchanges(_place(testee, _up_to(0))) == []


def test_unread_computed_value_is_not_silently_accepted() -> None:
    constant = _stencil(1.0, domain=Edge)()
    testee = _program(_stencil(2.0, "C2E")(constant), {}, (Cell,))

    with pytest.raises(
        InfeasibleHaloExchangeError, match="computed value without inputs"
    ) as exc_info:
        _place(testee, _up_to(0))
    assert (exc_info.value.input_name, exc_info.value.chain) == (None, ("C2E",))


def test_points_on_the_way_must_be_in_the_local_halo() -> None:
    testee = _program(
        _stencil(3.0, "C2E")(_stencil(2.0, "E2C")(_stencil(1.0, "C2E")("a"))),
        {"a": EDGE_FIELD},
        (Cell,),
    )

    def is_available(name: str | None, chain: Chain) -> bool:
        return name is not None or chain != ("C2E", "E2C")

    assert [v.chain for v in _violations(testee, is_available)] == [("C2E", "E2C", "C2E")]
    (exchange,) = _exchanges(_place(testee, is_available))
    assert _extent(exchange) == [("C2E",)]


def test_stencil_parameters_do_not_capture_symbols() -> None:
    stencil = im.lambda_("x")(im.plus(im.deref("x"), im.ref("__stencil_arg0")))
    testee = _program(
        im.as_fieldop(stencil)("a"), {"a": CELL_FIELD, "__stencil_arg0": float64}, (Cell,)
    )
    with pytest.raises(ValueError, match="Undefined symbol __stencil_arg0"):
        _place(testee, _up_to(1))


@pytest.mark.parametrize("dynamic_index", [False, True])
def test_horizontal_cartesian_offset_is_refused(dynamic_index: bool) -> None:
    index = im.ref("i") if dynamic_index else 1
    testee = _program(
        im.as_fieldop(im.lambda_("x")(im.deref(im.shift(im.cartesian_offset(Cell), index)("x"))))(
            "a"
        ),
        {"a": CELL_FIELD, "i": ts.ScalarType(kind=ts.ScalarKind.INT32)},
        (Cell,),
    )
    with pytest.raises(NotImplementedError, match="Cartesian offsets in horizontal"):
        place_halo_exchanges(
            _normalize(testee),
            offset_provider_type=OFFSET_PROVIDER_TYPE,
            uids=utils.IDGeneratorPool(),
            halo=HaloDescription(is_available=_up_to(1), owned_domains={}, local_domains={}),
        )


NUM_RANDOM_GRAPHS = 40


@dataclasses.dataclass
class _RandomCase:
    """A random data flow graph, with the reads as `(source, tuple element, offset)`."""

    seed: int
    dims: list[common.Dimension] = dataclasses.field(default_factory=list)
    num_fields: list[int] = dataclasses.field(default_factory=list)
    reads: list[list[tuple[int, int, str | None]]] = dataclasses.field(default_factory=list)
    num_inputs: int = 2
    num_computed: int = 6
    num_outputs: int = 2
    #: Number of consecutive values on the same dimension, `None` for random dimensions.
    layer_width: int | None = None
    has_output_extents: bool = False

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        for i in range(self.num_inputs + self.num_computed):
            if self.layer_width is None:
                dim = rng.choice([Cell, Edge, Vertex])
            else:
                dim = [Edge, Vertex][i // self.layer_width % 2]
            reads = []
            if i >= self.num_inputs and rng.random() >= 0.2:
                for _ in range(rng.choice([1, 2, 2, 3])):
                    source = rng.randrange(max(0, i - 4), i)
                    steps = [n for n, dims in OFFSETS.items() if dims == (dim, self.dims[source])]
                    if self.dims[source] == dim:
                        steps.append(None)
                    if steps:
                        element = rng.randrange(self.num_fields[source])
                        reads.append((source, element, rng.choice(steps)))
            self.dims.append(dim)
            self.num_fields.append(1 if i < self.num_inputs else rng.choice([1, 1, 1, 2]))
            self.reads.append(reads)
        last = len(self.dims) - 1
        self.outputs = [last - i for i in range(self.num_outputs)]
        self.output_extents: _OutputExtents = ()
        if self.has_output_extents:
            self.output_extents = tuple(
                self._random_extent(rng, self.dims[output]) for output in self.outputs
            )

    def _random_extent(self, rng: random.Random, dim: common.Dimension) -> tuple[Chain, ...]:
        chains = [(name,) for name, (_, codomain) in OFFSETS.items() if codomain == dim]
        chains += [
            (name, *chain)
            for chain in chains
            for name, (_, codomain) in OFFSETS.items()
            if codomain == OFFSETS[chain[0]][0]
        ]
        return tuple(rng.sample(chains, rng.choice([0, 1, 1, 2])))

    def is_available(self, name: str | None, chain: Chain) -> bool:
        def answer(key: str | None, likelihood: float) -> bool:
            return random.Random(f"{self.seed} {key} {chain}").random() < likelihood

        likelihoods = {1: 0.98, 2: 0.9, 3: 0.7} if self.has_output_extents else {1: 0.95, 2: 0.6}
        in_halo = answer(None, likelihoods.get(len(chain), 0.2))
        return in_halo and (name is None or answer(name, 0.8))

    def _ref(self, value: int, element: int) -> itir.Expr:
        name = im.ref(f"v{value}")
        return name if self.num_fields[value] == 1 else im.tuple_get(element, name)

    def program(self) -> itir.Program:
        expr: itir.Expr = im.make_tuple(*(self._ref(o, 0) for o in self.outputs))
        for i in reversed(range(self.num_inputs, len(self.dims))):
            stencil = _stencil(
                float(i),
                *(step for _, _, step in self.reads[i]),
                num_results=self.num_fields[i],
                domain=self.dims[i] if not self.reads[i] else None,
            )
            expr = im.let(f"v{i}", stencil(*(self._ref(s, e) for s, e, _ in self.reads[i])))(expr)
        params = {
            f"v{i}": ts.FieldType(dims=[self.dims[i]], dtype=float64)
            for i in range(self.num_inputs)
        }
        return _program(expr, params, *((self.dims[o],) for o in self.outputs))

    def brute_force_cost(self) -> tuple[int, int, int] | None:
        costs = [
            cost
            for size in range(len(self.dims) + 1)
            for subset in itertools.combinations(range(len(self.dims)), size)
            if (cost := self._cost(set(subset))) is not None
        ]
        return min(costs, default=None)

    def message_sizes(self, exchanges: list[itir.FunCall]) -> list[int]:
        """Count the exchanges with the same extent and number of exchanges they depend on."""
        extents = {}
        for exchange in exchanges:
            value = exchange.args[0]
            if isinstance(value, itir.SymRef):
                index = int(value.id.removeprefix("v"))
            else:  # the first constant in a stencil is the index of the value
                literals = value.fun.args[0].pre_walk_values().if_isinstance(itir.Literal)
                index = min(int(float(li.value)) for li in literals if int(float(li.value)) > 1)
            extents[index] = tuple(_extent(exchange))
        levels = []
        for i, reads in enumerate(self.reads):
            levels.append(max((levels[s] + (s in extents) for s, _, _ in reads), default=0))
        messages = Counter((levels[index], extent) for index, extent in extents.items())
        return sorted(messages.values())

    def _cost(self, exchanged: set[int]) -> tuple[int, int, int] | None:
        needed: list[set[Chain]] = [set() for _ in self.dims]
        for output, extent in zip(
            self.outputs, self.output_extents or [()] * len(self.outputs), strict=True
        ):
            needed[output] |= {(), *extent}
        for i in range(len(self.dims) - 1, -1, -1):
            computed_at = {()} if i in exchanged and needed[i] else needed[i]
            for source, _, step in self.reads[i]:
                needed[source] |= {(*c, step) if step else c for c in computed_at}
        for i, chains in enumerate(needed):
            is_computed_constant = i >= self.num_inputs and not self.reads[i]
            name = None if i in exchanged or is_computed_constant else f"v{i}"
            if (i in exchanged or i < self.num_inputs or is_computed_constant) and not all(
                self.is_available(name, c)
                and all(self.is_available(None, c[:length]) for length in range(1, len(c)))
                for c in chains
                if c
            ):
                return None
        extents = [c for i in exchanged for c in needed[i] if c]
        return sum(self.num_fields[i] for i in exchanged), sum(map(len, extents)), len(extents)


@pytest.mark.parametrize("has_output_extents", [False, True])
@pytest.mark.parametrize("seed", range(NUM_RANDOM_GRAPHS))
def test_optimal_on_random_graphs(seed: int, has_output_extents: bool) -> None:
    case = _RandomCase(seed, has_output_extents=has_output_extents)
    expected = case.brute_force_cost()
    if expected is None:
        with pytest.raises(InfeasibleHaloExchangeError):
            _place(case.program(), case.is_available, case.output_extents)
        return
    placed = _place(case.program(), case.is_available, case.output_extents)
    exchanges = _exchanges(_split_messages(placed))
    extents = [chain for exchange in exchanges for chain in _extent(exchange)]
    num_fields = sum(len(list(type_info.primitive_constituents(e.type))) for e in exchanges)
    assert (num_fields, sum(map(len, extents)), len(extents)) == expected
    assert sorted(map(_num_values, _exchanges(placed))) == case.message_sizes(exchanges)


def _case_with_messages(seed: int) -> _RandomCase:
    """A random graph with many values that can be exchanged together."""
    case = _RandomCase(seed, num_inputs=3, num_computed=9, num_outputs=3, layer_width=3)
    case.is_available = _up_to(1)
    return case


@pytest.mark.parametrize("seed", range(NUM_RANDOM_GRAPHS))
def test_messages_of_random_graphs(seed: int) -> None:
    case = _case_with_messages(seed)
    placed = _place(case.program(), case.is_available)
    exchanges = _exchanges(_split_messages(placed))
    assert sorted(map(_num_values, _exchanges(placed))) == case.message_sizes(exchanges)


@pytest.mark.parametrize("has_output_extents", [False, True])
def test_random_graphs_are_not_trivial(has_output_extents: bool) -> None:
    costs = [
        _RandomCase(seed, has_output_extents=has_output_extents).brute_force_cost()
        for seed in range(NUM_RANDOM_GRAPHS)
    ]
    num_fields = [cost[0] for cost in costs if cost is not None]
    assert costs.count(None) >= 3
    assert all(num_fields.count(n) >= 3 for n in (0, 1, 2))
    assert max(num_fields) >= 3
    sizes = [
        sorted(map(_num_values, _exchanges(_place(case.program(), case.is_available))))
        for case in map(_case_with_messages, range(NUM_RANDOM_GRAPHS // 2))
    ]
    assert sum(len(s) > 1 and max(s) > 1 for s in sizes) >= 3


def test_deterministic() -> None:
    outputs = {
        subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for seed in (0, 1, 42)
    }
    assert len(outputs) == 1
    assert "halo_exchange" in outputs.pop()


if __name__ == "__main__":
    for seed in range(5):
        case = _RandomCase(seed)
        if case.brute_force_cost() is not None:
            print(_place_unchecked(case.program(), case.is_available))
        case = _case_with_messages(seed)
        print(_place_unchecked(case.program(), case.is_available))
