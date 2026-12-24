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
    result = _extract(_program(im.halo_exchange("a", [("C2E",)]), {"a": CELL_FIELD}))

    assert len(result.body) == 2
    exchange_stmt, original_stmt = result.body
    assert isinstance(exchange_stmt, itir.SetAt)
    assert cpm.is_call_to(exchange_stmt.expr, "halo_exchange")
    assert exchange_stmt.expr.args[0] == im.ref("a")
    assert domain_utils.SymbolicDomain.from_expr(exchange_stmt.domain) == _domain()
    assert original_stmt == itir.SetAt(
        expr=exchange_stmt.target, domain=_domain().as_expr(), target=im.ref("out")
    )
    assert [declaration.id for declaration in result.declarations] == ["__tmp_0"]
    assert result.declarations[0].dtype == float64


def test_nested_exchanges_are_extracted_inner_first() -> None:
    testee = im.halo_exchange(im.halo_exchange("a", [("C2E",)]), [("E2C",)])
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
    testee = im.let("x", im.halo_exchange("a", [("C2E",)]))(im.halo_exchange("x", [("E2C",)]))
    result = _extract(_program(testee, {"a": CELL_FIELD}))

    assert len(result.body) == 3
    first, second, original = result.body
    assert isinstance(first, itir.SetAt) and isinstance(second, itir.SetAt)
    assert first.expr.args[0] == im.ref("a")
    assert second.expr.args[0] == im.let("x", first.target)("x")
    assert original.expr.args[0] == first.target


def test_enclosing_lets_include_only_transitive_dependencies() -> None:
    testee = im.let("unused", "b")(
        im.let("x", "a")(
            im.let("y", im.as_fieldop("deref")("x"))(im.halo_exchange("y", [("C2E",)]))
        )
    )
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    exchange = result.body[0].expr
    owned_cell = im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 4)})
    arg = im.let("x", "a")(im.let("y", im.as_fieldop("deref", owned_cell)("x"))("y"))
    assert exchange == im.halo_exchange(arg, [("C2E",)])
    assert "unused" not in str(exchange)
    assert len(result.declarations) == 1


def test_enclosing_lets_respect_shadowing() -> None:
    testee = im.let("x", "a")(im.let("x", "b")(im.halo_exchange("x", [("C2E",)])))
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert result.body[0].expr == im.halo_exchange(im.let("x", "b")("x"), [("C2E",)])


def test_exchange_read_twice_is_extracted_once() -> None:
    testee = im.let("x", im.halo_exchange("a", [("C2E",)]))(im.make_tuple("x", "x"))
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


def test_tuple_with_never_element_uses_read_domain_for_all_elements() -> None:
    pair = im.make_tuple("a", "b")
    testee = im.tuple_get(0, im.halo_exchange(pair, [("C2E",)]))
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert len(result.declarations) == 2
    assert all(
        domain_utils.SymbolicDomain.from_expr(declaration.domain) == _domain()
        for declaration in result.declarations
    )
    assert cpm.is_call_to(result.body[0].target, "make_tuple")
    assert result.body[1].expr == im.tuple_get(0, result.body[0].target)


def test_tuple_with_different_domains_uses_their_union() -> None:
    pair = im.make_tuple("a", "b")
    domains = im.make_tuple(_domain(0, 2).as_expr(), _domain(2, 4).as_expr())
    result = _extract(
        _program(
            im.halo_exchange(pair, [("C2E",)]),
            {"a": CELL_FIELD, "b": CELL_FIELD},
            out_type=ts.TupleType(types=[CELL_FIELD, CELL_FIELD]),
            domain=domains,
        )
    )

    assert domain_utils.SymbolicDomain.from_expr(result.body[0].domain) == _domain(0, 4)
    assert all(
        domain_utils.SymbolicDomain.from_expr(declaration.domain) == _domain(0, 4)
        for declaration in result.declarations
    )


def test_exchange_in_concat_where_branch_becomes_unconditional() -> None:
    condition = im.domain(common.GridType.UNSTRUCTURED, {Cell: (1, itir.InfinityLiteral.POSITIVE)})
    testee = im.concat_where(condition, im.halo_exchange("a", [("C2E",)]), "b")
    result = _extract(_program(testee, {"a": CELL_FIELD, "b": CELL_FIELD}))

    assert len(result.body) == 2
    assert cpm.is_call_to(result.body[0].expr, "halo_exchange")
    assert cpm.is_call_to(result.body[1].expr, "concat_where")
    assert not cpm.is_call_to(result.body[1].expr.args[1], "halo_exchange")


def test_unknown_domain_raises() -> None:
    program = _infer(_program(im.halo_exchange("a", [("C2E",)]), {"a": CELL_FIELD}))
    (exchange,) = _exchanges(program)
    exchange.annex.domain = infer_domain.DomainAccessDescriptor.UNKNOWN

    with pytest.raises(NotImplementedError, match="unknown domain"):
        extract_halo_exchanges.extract_halo_exchanges(
            program,
            offset_provider_type=OFFSET_PROVIDER_TYPE,
            uids=utils.IDGeneratorPool(),
        )
