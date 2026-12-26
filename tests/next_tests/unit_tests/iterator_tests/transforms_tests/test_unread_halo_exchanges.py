# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest

from gt4py import eve
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import domain_utils, ir_makers as im
from gt4py.next.iterator.transforms import infer_domain, unread_halo_exchanges
from gt4py.next.iterator.transforms.prune_empty_concat_where import prune_empty_concat_where
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_specifications as ts


Edge = common.Dimension("Edge")
K = common.Dimension("K", kind=common.DimensionKind.VERTICAL)

float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
EDGE_K_FIELD = ts.FieldType(dims=[Edge, K], dtype=float64)
EXTENT = [("C2E",)]
INFINITY = itir.InfinityLiteral.POSITIVE


def _domain(
    edges: tuple[int, int], levels: tuple[int, int] = (0, 9)
) -> domain_utils.SymbolicDomain:
    return domain_utils.SymbolicDomain.from_expr(
        im.domain(common.GridType.UNSTRUCTURED, {Edge: edges, K: levels})
    )


READ = _domain((0, 4))
OWNED = _domain((0, 5))
LOCAL = _domain((0, 7))
HALO_DOMAINS = {
    "owned_domains": {Edge: OWNED.ranges[Edge]},
    "local_domains": {Edge: LOCAL.ranges[Edge]},
}


def _ref(name: str) -> itir.SymRef:
    return im.ref(name, EDGE_K_FIELD)


def _infer(expr: itir.Expr, domain: infer_domain.DomainAccess = READ) -> itir.Expr:
    return infer_domain.infer_expr(
        expr,
        domain,
        offset_provider={},
        **HALO_DOMAINS,
    )[0]


def _add(*args: itir.Expr | str, constant: float = 1.0) -> itir.Expr:
    names = [f"x{i}" for i in range(len(args))]
    result: itir.Expr = im.literal_from_value(constant)
    for name in names:
        result = im.plus(result, im.deref(name))
    return im.as_fieldop(im.lambda_(*names)(result))(*args)


def _exchange(expr: itir.Expr | str, id_: int) -> itir.Expr:
    return im.halo_exchange(expr, EXTENT, id_)


def _strip(expr: itir.Expr) -> itir.Expr:
    """Remove the domains of all `as_fieldop`."""

    class Strip(eve.NodeTranslator):
        def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
            node = self.generic_visit(node)
            is_as_fieldop = node.fun == im.ref("as_fieldop")
            return im.call("as_fieldop")(node.args[0]) if is_as_fieldop else node

    return Strip().visit(expr)


a, b = _ref("a"), _ref("b")
FLAG = im.ref("flag", ts.ScalarType(kind=ts.ScalarKind.BOOL))


def _constant(
    value: itir.Literal, domain: domain_utils.SymbolicDomain | None = None
) -> itir.FunCall:
    return im.as_fieldop(im.lambda_()(value), domain.as_expr() if domain else None)()


ZEROS = _constant(im.literal_from_value(0.0))


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        pytest.param(_add(a), None, id="none"),
        pytest.param(_add(_exchange(_add(a), 0)), _exchange(_add(a), 0), id="single"),
        pytest.param(
            _add(_exchange(_add(_exchange(a, 0)), 1)),
            _exchange(_add(_exchange(a, 0)), 1),
            id="nested",
        ),
        pytest.param(
            _add(_exchange(a, 0), _add(_exchange(b, 1))),
            im.make_tuple(_exchange(a, 0), _exchange(b, 1)),
            id="several",
        ),
        pytest.param(
            im.let(("v", _add(a)), ("w", _add(b)))(
                _add("v", "w", _exchange("v", 0), _add(_exchange(_add("v"), 1)))
            ),
            im.let("v", _add(a))(im.make_tuple(_exchange("v", 0), _exchange(_add("v"), 1))),
            id="value_needed_by_two_exchanges_is_computed_once",
        ),
        pytest.param(
            im.let("v", _add(_exchange(a, 0)))(_add("v")),
            _exchange(a, 0),
            id="in_value_that_is_not_needed",
        ),
        pytest.param(
            im.let("v", _exchange(a, 0))(_add("v", _exchange(_add("v"), 1))),
            im.let("v", _exchange(a, 0))(_exchange(_add("v"), 1)),
            id="needed_by_another_exchange",
        ),
        pytest.param(
            im.let(("v", _add(_exchange(a, 0))), ("w", _add(b)))(_add("v", _exchange("w", 1))),
            im.let(("v", _exchange(a, 0)), ("w", _add(b)))(_exchange("w", 1)),
            id="order_in_let_with_several_values",
        ),
        pytest.param(
            _add(im.if_(FLAG, _add(_exchange(_add(a), 0)), b)),
            im.if_(FLAG, _exchange(_add(a), 0), ZEROS),
            id="if_true_branch",
        ),
        pytest.param(
            im.if_(FLAG, _exchange(a, 0), _exchange(_add(_exchange(b, 1)), 2)),
            im.make_tuple(
                im.if_(FLAG, _exchange(a, 0), ZEROS),
                im.if_(FLAG, ZEROS, _exchange(_add(_exchange(b, 1)), 2)),
            ),
            id="if_both_branches",
        ),
    ],
)
def test_only_halo_exchanges(expr: itir.Expr, expected: itir.Expr | None) -> None:
    actual = unread_halo_exchanges.only_halo_exchanges(_infer(expr))
    assert (actual if actual is None else _strip(actual)) == expected


def test_only_halo_exchanges_keeps_and_sets_domains() -> None:
    expr = _infer(_add(_exchange(_add(a), 0), im.if_(FLAG, _exchange(_add(b), 1), b)))
    actual = unread_halo_exchanges.only_halo_exchanges(expr)

    exchange, conditional = actual.args
    assert exchange.annex.domain == LOCAL
    assert exchange.args[0].fun.args[1] == OWNED.as_expr()
    assert conditional.args[2].fun.args[1] == LOCAL.as_expr()
    assert conditional.annex.domain == LOCAL
    assert actual.annex.domain == (LOCAL, LOCAL)


def test_other_branch_of_a_conditional_exchange_of_a_tuple() -> None:
    stencil = im.lambda_("x")(
        im.make_tuple(im.deref("x"), im.make_tuple(im.literal_from_value(True), 1))
    )
    exchange = _exchange(im.as_fieldop(stencil)(a), 0)
    first = im.tuple_get(0, im.if_(FLAG, exchange, im.as_fieldop(stencil)(b)))
    actual = unread_halo_exchanges.only_halo_exchanges(_infer(first))

    # the second element is never read
    assert actual.annex.domain[0] == LOCAL
    assert actual.args[2] == im.make_tuple(
        _constant(im.literal("0.0", float64), LOCAL),
        im.make_tuple(
            _constant(im.literal_from_value(False), LOCAL),
            _constant(im.literal_from_value(0), LOCAL),
        ),
    )
    type_ = type_inference.reinfer(actual, offset_provider_type={}).type
    assert type_ == type_inference.reinfer(exchange, offset_provider_type={}).type


def _concat_where(start: int, true_branch: itir.Expr, false_branch: itir.Expr) -> itir.Expr:
    """Select `true_branch` from edge `start` on."""
    condition = im.domain(common.GridType.UNSTRUCTURED, {Edge: (start, INFINITY)})
    return im.concat_where(condition, true_branch, false_branch)


def _prune(expr: itir.Expr) -> itir.Expr:
    expr = prune_empty_concat_where(expr, offset_provider={}, **HALO_DOMAINS)
    return unread_halo_exchanges.RemoveUnreadValues().visit(expr)


@pytest.mark.parametrize("empty_branch", [True, False])
def test_exchange_in_empty_branch_is_kept(empty_branch: bool) -> None:
    exchange = _exchange(_add(a), 3)
    if empty_branch:
        testee = _concat_where(4, _add(exchange), _add(b))
    else:
        testee = _concat_where(0, _add(b), _add(exchange))
    actual = _prune(_infer(testee))

    assert _strip(actual) == im.let("__halo_exchange_3", exchange)(_add(b))
    assert actual.annex.domain == READ
    assert actual.args[0].annex.domain == LOCAL


@pytest.mark.parametrize("empty_branch", [True, False])
def test_order_of_exchanges_in_both_branches_is_kept(empty_branch: bool) -> None:
    exchanges = [_exchange(_add(a), 0), _exchange(_add(b), 1)]
    start = 4 if empty_branch else 0
    actual = _prune(_infer(_concat_where(start, *(_add(e) for e in exchanges))))

    if empty_branch:
        expected = im.let("__halo_exchange_0", exchanges[0])(_add(exchanges[1]))
    else:
        expected = im.let("__halo_exchange_1_selected", _add(exchanges[0]))(
            im.let("__halo_exchange_1", exchanges[1])("__halo_exchange_1_selected")
        )
    assert _strip(actual) == expected
    assert actual.annex.domain == READ


def test_kept_exchange_does_not_capture_symbols() -> None:
    testee = im.let("v", a)(
        _concat_where(4, im.let("v", _add(b))(_add("v", _exchange("v", 0))), _add("v"))
    )
    actual = _prune(_infer(testee))
    assert _strip(actual) == im.let("v", a)(
        im.let("__halo_exchange_0", im.let("v", _add(b))(_exchange("v", 0)))(_add("v"))
    )


def test_nested_empty_branches() -> None:
    testee = _concat_where(
        4, _add(_exchange(a, 0)), _concat_where(5, _add(_exchange(b, 1)), _add(b))
    )
    actual = _prune(_infer(testee))
    assert _strip(actual) == im.let("__halo_exchange_0", _exchange(a, 0))(
        im.let("__halo_exchange_1", _exchange(b, 1))(_add(b))
    )


def test_equal_branches_with_the_same_exchange() -> None:
    levels = im.domain(common.GridType.UNSTRUCTURED, {K: (2, INFINITY)})
    branch = _exchange(a, 0)
    actual = _prune(_infer(im.concat_where(levels, branch, branch)))

    assert actual == branch
    assert actual.annex.domain == LOCAL


def test_equal_branches_with_different_exchanges_are_not_merged() -> None:
    testee = _concat_where(2, _exchange(a, 0), _exchange(a, 1))
    assert _strip(_prune(_infer(testee))) == testee


def test_unread_values_are_reduced_to_their_exchanges() -> None:
    testee = im.let(("v", _add(_exchange(a, 0))), ("w", _add(a)), ("read", _add(b)))(
        im.let("x", _add("v", "w"))(_concat_where(4, "x", _add("read")))
    )
    actual = _prune(_infer(testee))

    assert _strip(actual) == im.let(("v", _exchange(a, 0)), ("read", _add(b)))(_add("read"))
    assert actual.annex.domain == READ
    assert actual.args[0].annex.domain == LOCAL
    assert _prune(actual) == actual


def test_unread_values_inside_of_stencils_are_not_touched() -> None:
    stencil = im.lambda_("x")(im.let("unread", im.deref("x"))(im.literal_from_value(1.0)))
    testee = _infer(im.as_fieldop(stencil)(_exchange(a, 0)))
    assert _prune(testee) == testee


@pytest.mark.parametrize(("levels", "is_read"), [((0, 9), True), ((3, 3), False), ((5, 3), False)])
def test_halo_exchanges_without_levels(levels: tuple[int, int], is_read: bool) -> None:
    exchange = _exchange(_add(a), 0)
    testee = _infer(_add(exchange), _domain((0, 4), levels))
    without_levels = unread_halo_exchanges.halo_exchanges_without_levels(testee)
    assert [_strip(e) for e in without_levels] == ([] if is_read else [exchange])


def test_exchange_on_empty_horizontal_domain_has_levels() -> None:
    testee = _infer(_exchange(a, 0), _domain((4, 4)))
    testee.annex.domain = _domain((0, 0))
    assert not unread_halo_exchanges.halo_exchanges_without_levels(testee)


def test_remove_halo_exchanges() -> None:
    testee = _infer(_add(_exchange(_add(_exchange(a, 0)), 1), _exchange(b, 2)))
    ids = {im.literal_from_value(1), im.literal_from_value(2)}
    actual = unread_halo_exchanges.RemoveHaloExchanges(ids=ids).visit(testee)
    assert _strip(actual) == _add(_add(_exchange(a, 0)), b)
    assert actual.annex.domain == READ
