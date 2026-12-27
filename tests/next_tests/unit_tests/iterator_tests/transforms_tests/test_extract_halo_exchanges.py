# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np
import pytest

from gt4py.next import common, constructors, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import extract_halo_exchanges, infer_domain
from gt4py.next.type_system import type_specifications as ts


Cell = common.Dimension("Cell")
Edge = common.Dimension("Edge")
C2EDim = common.Dimension("C2E", kind=common.DimensionKind.LOCAL)
E2CDim = common.Dimension("E2C", kind=common.DimensionKind.LOCAL)

float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
EDGE_FIELD = ts.FieldType(dims=[Edge], dtype=float64)
CELL_FIELD = ts.FieldType(dims=[Cell], dtype=float64)

OFFSET_PROVIDER = {
    "C2E": constructors.as_connectivity(
        domain={Cell: 6, C2EDim: 2},
        codomain=Edge,
        data=np.array([[i, i + 1] for i in range(6)], dtype=np.int32),
    ),
    "E2C": constructors.as_connectivity(
        domain={Edge: 7, E2CDim: 2},
        codomain=Cell,
        data=np.array([[0, 0], *[[i, i + 1] for i in range(6)]], dtype=np.int32),
    ),
}
OFFSET_PROVIDER_TYPE = common.offset_provider_to_type(OFFSET_PROVIDER)
OWNED_DOMAINS = domain_utils.SymbolicDomain.from_expr(
    im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 4), Edge: (0, 4)})
).ranges
LOCAL_DOMAINS = domain_utils.SymbolicDomain.from_expr(
    im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 6), Edge: (0, 6)})
).ranges


def _domain(start: int = 0, stop: int = 2) -> domain_utils.SymbolicDomain:
    return domain_utils.SymbolicDomain.from_expr(
        im.domain(common.GridType.UNSTRUCTURED, {Cell: (start, stop)})
    )


def _program(
    expr: itir.Expr,
    params: dict[str, ts.TypeSpec],
    out_type: ts.TypeSpec = CELL_FIELD,
    domain: itir.Expr | None = None,
) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[*(im.sym(name, type_) for name, type_ in params.items()), im.sym("out", out_type)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=domain or _domain().as_expr(),
                target=im.ref("out"),
            )
        ],
    )


def _infer(program: itir.Program) -> itir.Program:
    return infer_domain.infer_program(
        program,
        offset_provider=OFFSET_PROVIDER,
        owned_domains=OWNED_DOMAINS,
        local_domains=LOCAL_DOMAINS,
    )


def _extract(program: itir.Program) -> itir.Program:
    return extract_halo_exchanges.extract_halo_exchanges(
        _infer(program),
        offset_provider_type=OFFSET_PROVIDER_TYPE,
        uids=utils.IDGeneratorPool(),
    )


def _exchanges(program: itir.Program) -> list[itir.FunCall]:
    return [
        node
        for node in program.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_call_to(node, "halo_exchange")
    ]


def test_single_exchange() -> None:
    result = _extract(_program(im.halo_exchange("a", [("C2E",)], 0), {"a": CELL_FIELD}))

    assert len(result.body) == 2
    exchange_stmt, original_stmt = result.body
    assert isinstance(exchange_stmt, itir.SetAt)
    assert cpm.is_call_to(exchange_stmt.expr, "halo_exchange")
    assert exchange_stmt.expr.args[0] == im.ref("a")
    assert domain_utils.SymbolicDomain.from_expr(exchange_stmt.domain) == _domain(0, 6)
    assert original_stmt == itir.SetAt(
        expr=exchange_stmt.target, domain=_domain().as_expr(), target=im.ref("out")
    )
    assert [declaration.id for declaration in result.declarations] == ["__tmp_0"]
    assert result.declarations[0].dtype == float64


def test_nested_exchanges_are_extracted_inner_first() -> None:
    testee = im.halo_exchange(im.halo_exchange("a", [("C2E",)], 0), [("E2C",)], 1)
    result = _extract(_program(testee, {"a": CELL_FIELD}))

    assert len(result.body) == 3
    inner, outer, original = result.body
    assert isinstance(inner, itir.SetAt) and isinstance(outer, itir.SetAt)
    assert isinstance(original, itir.SetAt)
    assert inner.expr.args[0] == im.ref("a")
    assert outer.expr.args[0] == inner.target
    assert original.expr == outer.target
    assert not cpm.is_call_to(original.expr, "halo_exchange")


def test_let_arguments_are_extracted_before_let_body() -> None:
    testee = im.let("x", im.halo_exchange("a", [("C2E",)], 0))(im.halo_exchange("x", [("E2C",)], 1))
    result = _extract(_program(testee, {"a": CELL_FIELD}))

    assert len(result.body) == 3
    first, second, original = result.body
    assert isinstance(first, itir.SetAt) and isinstance(second, itir.SetAt)
    assert first.expr.args[0] == im.ref("a")
    assert [exchange.args[2].value for exchange in _exchanges(result)] == ["0", "1"]
    assert second.expr.args[0] == im.let("x", first.target)("x")
    assert original.expr == second.target


def test_only_needed_values_are_stored() -> None:
    owned_cell = im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 4)})
    add = im.as_fieldop(im.lambda_("p", "q")(im.plus(im.deref("p"), im.deref("q"))))
    testee = im.let("other", im.as_fieldop("deref")("b"))(
        im.let("x", "a")(
            im.let("y", im.as_fieldop("deref")("x"))(
                add(im.halo_exchange("y", [("C2E",)], 0), "other")
            )
        )
    )
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    value, exchange, original = result.body
    assert value.expr == im.let("x", "a")(im.as_fieldop("deref", owned_cell)("x"))
    assert value.domain == owned_cell
    assert exchange.expr == im.halo_exchange(im.let("y", value.target)("y"), [("C2E",)], 0)
    assert cpm.is_let(original.expr)
    assert original.expr.fun.expr.args == [exchange.target, im.ref("other")]
    assert len(result.declarations) == 2


def test_value_read_by_exchange_and_body_is_computed_once() -> None:
    value = im.as_fieldop("deref")("a")
    testee = im.let("x", value)(
        im.as_fieldop(im.lambda_("p", "q")(im.plus(im.deref("p"), im.deref("q"))))(
            "x", im.halo_exchange("x", [("C2E",)], 0)
        )
    )
    result = _extract(_program(testee, {"a": CELL_FIELD}))

    stored, exchange, original = result.body
    assert cpm.is_applied_as_fieldop(stored.expr)
    assert domain_utils.SymbolicDomain.from_expr(stored.domain) == _domain(0, 4)
    assert exchange.expr.args[0] == im.let("x", stored.target)("x")
    assert original.expr.args[0] == stored.target


def test_tuple_elements_are_stored_on_their_own_domains() -> None:
    pair = im.make_tuple(im.as_fieldop("deref")("a"), im.as_fieldop("deref")("b"))
    testee = im.let("t", pair)(
        im.make_tuple(im.halo_exchange(im.tuple_get(0, "t"), [("C2E",)], 0), im.tuple_get(1, "t"))
    )
    result = _extract(
        _program(
            testee,
            {"a": CELL_FIELD, "b": CELL_FIELD},
            out_type=ts.TupleType(types=[CELL_FIELD, CELL_FIELD]),
            domain=im.make_tuple(_domain().as_expr(), _domain().as_expr()),
        )
    )

    domains = [domain_utils.SymbolicDomain.from_expr(stmt.domain) for stmt in result.body[:2]]
    assert domains == [_domain(0, 4), _domain()]


def test_tuple_computed_as_a_whole_with_different_domains_raises() -> None:
    pair = lambda: im.make_tuple(im.as_fieldop("deref")("a"), im.as_fieldop("deref")("b"))  # noqa: E731
    testee = im.let("t", im.if_("flag", pair(), pair()))(
        im.make_tuple(im.halo_exchange(im.tuple_get(0, "t"), [("C2E",)], 0), im.tuple_get(1, "t"))
    )
    program = _program(
        testee,
        {"a": CELL_FIELD, "b": CELL_FIELD, "flag": ts.ScalarType(kind=ts.ScalarKind.BOOL)},
        out_type=ts.TupleType(types=[CELL_FIELD, CELL_FIELD]),
        domain=im.make_tuple(_domain().as_expr(), _domain().as_expr()),
    )
    with pytest.raises(NotImplementedError, match="different domains"):
        _extract(program)


def test_enclosing_lets_respect_shadowing() -> None:
    testee = im.let("x", "a")(im.let("x", "b")(im.halo_exchange("x", [("C2E",)], 0)))
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert result.body[0].expr == im.halo_exchange(im.let("x", "b")("x"), [("C2E",)], 0)


def test_exchange_read_twice_is_extracted_once() -> None:
    testee = im.let("x", im.halo_exchange("a", [("C2E",)], 0))(im.make_tuple("x", "x"))
    result = _extract(
        _program(
            testee,
            {"a": CELL_FIELD},
            out_type=ts.TupleType(types=[CELL_FIELD, CELL_FIELD]),
            domain=im.make_tuple(_domain().as_expr(), _domain().as_expr()),
        )
    )

    assert len(_exchanges(result)) == 1
    assert len(result.declarations) == 1
    assert len(result.body) == 2


def test_tuple_with_never_element_is_stored_as_a_whole() -> None:
    pair = im.make_tuple("a", "b")
    testee = im.tuple_get(0, im.halo_exchange(pair, [("C2E",)], 0))
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert len(result.declarations) == 2
    assert all(
        domain_utils.SymbolicDomain.from_expr(declaration.domain) == _domain(0, 6)
        for declaration in result.declarations
    )
    assert cpm.is_call_to(result.body[0].target, "make_tuple")
    assert result.body[1].expr == im.tuple_get(0, result.body[0].target)


def test_tuple_read_on_different_domains_is_stored_on_all_local_points() -> None:
    pair = im.make_tuple("a", "b")
    domains = im.make_tuple(_domain(0, 2).as_expr(), _domain(2, 4).as_expr())
    result = _extract(
        _program(
            im.halo_exchange(pair, [("C2E",)], 0),
            {"a": CELL_FIELD, "b": CELL_FIELD},
            out_type=ts.TupleType(types=[CELL_FIELD, CELL_FIELD]),
            domain=domains,
        )
    )

    assert domain_utils.SymbolicDomain.from_expr(result.body[0].domain) == _domain(0, 6)
    assert all(
        domain_utils.SymbolicDomain.from_expr(declaration.domain) == _domain(0, 6)
        for declaration in result.declarations
    )


def test_fields_with_different_dimensions_are_stored_on_their_own_domains() -> None:
    k_dim = common.Dimension("K", kind=common.DimensionKind.VERTICAL)
    cell_k_domain = im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 2), k_dim: (1, 3)})
    cell_k_field = ts.FieldType(dims=[Cell, k_dim], dtype=float64)
    result = _extract(
        _program(
            im.halo_exchange(im.make_tuple("a", "b"), [("C2E",)], 0),
            {"a": CELL_FIELD, "b": cell_k_field},
            out_type=ts.TupleType(types=[CELL_FIELD, cell_k_field]),
            domain=im.make_tuple(_domain().as_expr(), cell_k_domain),
        )
    )

    stored = [
        _domain(0, 6).as_expr(),
        im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 6), k_dim: (1, 3)}),
    ]
    assert result.body[0].domain == im.make_tuple(*stored)
    assert [declaration.domain for declaration in result.declarations] == stored


def test_exchange_in_concat_where_branch_becomes_unconditional() -> None:
    condition = im.domain(common.GridType.UNSTRUCTURED, {Cell: (1, itir.InfinityLiteral.POSITIVE)})
    testee = im.concat_where(condition, im.halo_exchange("a", [("C2E",)], 0), "b")
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert len(result.body) == 2
    assert cpm.is_call_to(result.body[0].expr, "halo_exchange")
    assert cpm.is_call_to(result.body[1].expr, "concat_where")
    assert not cpm.is_call_to(result.body[1].expr.args[1], "halo_exchange")


def test_unknown_domain_raises() -> None:
    program = _infer(_program(im.halo_exchange("a", [("C2E",)], 0), {"a": CELL_FIELD}))
    (exchange,) = _exchanges(program)
    exchange.annex.domain = infer_domain.DomainAccessDescriptor.UNKNOWN

    with pytest.raises(NotImplementedError, match="unknown domain"):
        extract_halo_exchanges.extract_halo_exchanges(
            program,
            offset_provider_type=OFFSET_PROVIDER_TYPE,
            uids=utils.IDGeneratorPool(),
        )


def test_exchanged_tuple_bound_next_to_a_computed_value() -> None:
    exchanged = im.halo_exchange(im.make_tuple("a", "b"), [("C2E",)], 0)
    testee = im.let("t", im.make_tuple(exchanged, im.as_fieldop("deref")("a")))(
        im.as_fieldop(im.lambda_("p", "q")(im.plus(im.deref("p"), im.deref("q"))))(
            im.halo_exchange(im.tuple_get(0, im.tuple_get(0, "t")), [("C2E",)], 1),
            im.tuple_get(1, "t"),
        )
    )
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert len(_exchanges(result)) == 2
