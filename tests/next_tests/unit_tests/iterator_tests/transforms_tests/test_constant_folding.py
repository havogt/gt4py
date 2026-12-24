# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py import eve
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import constant_folding
from gt4py.next.type_system import type_specifications as ts


float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)


@pytest.mark.parametrize(
    "test_case",
    (
        # expr, simplified expr
        (im.plus(1, 1), 2),
        (im.not_(True), False),
        (im.not_(False), True),
        (im.plus(4, im.plus(7, im.minus(7, 5))), 13),
        (im.if_(True, im.plus(im.ref("a"), 2), im.minus(9, 5)), im.plus("a", 2)),
        (im.minimum("a", "a"), "a"),
        (im.maximum(1, 2), 2),
        # canonicalization
        (im.plus("a", 1), im.plus("a", 1)),
        (im.plus(1, "a"), im.plus("a", 1)),
        # nested plus
        (im.plus(im.plus("a", 1), 1), im.plus("a", 2)),
        (im.plus(1, im.plus("a", 1)), im.plus("a", 2)),
        # nested maximum
        (im.maximum(im.maximum("a", 1), 1), im.maximum("a", 1)),
        (im.maximum(im.maximum(1, "a"), 1), im.maximum("a", 1)),
        (im.maximum("a", im.maximum(1, "a")), im.maximum("a", 1)),
        (im.maximum(im.maximum(1, "a"), im.maximum(1, "a")), im.maximum("a", 1)),
        (im.maximum(im.maximum(1, "a"), im.maximum("a", 1)), im.maximum("a", 1)),
        (im.maximum(im.minimum("a", 1), "a"), im.maximum(im.minimum("a", 1), "a")),
        # maximum & plus
        (im.maximum(im.plus("a", 1), im.plus("a", 0)), im.plus("a", 1)),
        (
            im.maximum(im.plus("a", 1), im.plus(im.plus("a", 1), 0)),
            im.plus("a", 1),
        ),
        (im.maximum("a", im.plus("a", 1)), im.plus("a", 1)),
        (im.maximum("a", im.plus("a", im.literal_from_value(-1))), im.ref("a")),
        (
            im.plus("a", im.maximum(0, im.literal_from_value(-1))),
            im.ref("a"),
        ),
        # plus & minus
        (im.minus(im.plus("a", 1), im.plus(1, 1)), im.minus("a", 1)),
        (im.plus(im.minus("a", 1), 2), im.plus("a", 1)),
        (im.plus(im.minus(1, "a"), 1), im.minus(2, "a")),
        # nested plus
        (im.plus(im.plus("a", 1), im.plus(1, 1)), im.plus("a", 3)),
        (
            im.plus(im.plus("a", im.literal_from_value(-1)), im.plus("a", 3)),
            im.plus(im.minus("a", 1), im.plus("a", 3)),
        ),
        # maximum & minus
        (im.maximum(im.minus("a", 1), "a"), im.ref("a")),
        (im.maximum("a", im.minus("a", im.literal_from_value(-1))), im.plus("a", 1)),
        (
            im.maximum(im.plus("a", im.literal_from_value(-1)), 1),
            im.maximum(im.minus("a", 1), 1),
        ),
        # minimum & plus & minus
        (im.minimum(im.plus("a", 1), "a"), im.ref("a")),
        (im.minimum("a", im.plus("a", im.literal_from_value(-1))), im.minus("a", 1)),
        (im.minimum(im.minus("a", 1), "a"), im.minus("a", 1)),
        (im.minimum("a", im.minus("a", im.literal_from_value(-1))), im.ref("a")),
        # nested maximum
        (im.maximum("a", im.maximum("b", "a")), im.maximum("b", "a")),
        # maximum & plus on complicated expr (tuple_get)
        (
            im.maximum(
                im.plus(im.tuple_get(1, "a"), 1),
                im.maximum(im.tuple_get(1, "a"), im.plus(im.tuple_get(1, "a"), 1)),
            ),
            im.plus(im.tuple_get(1, "a"), 1),
        ),
        # nested maximum & plus
        (
            im.maximum(im.maximum(im.plus(1, "a"), 1), im.plus(1, "a")),
            im.maximum(im.plus("a", 1), 1),
        ),
        # sanity check that no strange things happen
        # complex tests
        (
            # 1 - max(max(1, max(1, sym), min(1, sym), sym), 1 + (min(-1, 2) + max(-1, 1 - sym)))
            im.minus(
                1,
                im.maximum(
                    im.maximum(
                        im.maximum(1, im.maximum(1, "a")),
                        im.maximum(im.maximum(1, "a"), "a"),
                    ),
                    im.plus(
                        1,
                        im.plus(
                            im.minimum(im.literal_from_value(-1), 2),
                            im.maximum(im.literal_from_value(-1), im.minus(1, "a")),
                        ),
                    ),
                ),
            ),
            # 1 - maximum(maximum(sym, 1), maximum(1 - sym, -1))
            im.minus(
                1,
                im.maximum(
                    im.maximum("a", 1),
                    im.maximum(im.minus(1, "a"), im.literal_from_value(-1)),
                ),
            ),
        ),
        (
            # maximum(sym, 1 + sym) + (maximum(1, maximum(1, sym)) + (sym - 1 + (1 + (sym + 1) + 1))) - 2
            im.minus(
                im.plus(
                    im.maximum("a", im.plus(1, "a")),
                    im.plus(
                        im.maximum(1, im.maximum(1, "a")),
                        im.plus(im.minus("a", 1), im.plus(im.plus(1, im.plus("a", 1)), 1)),
                    ),
                ),
                2,
            ),
            # sym + 1 + (maximum(sym, 1) + (sym - 1 + (sym + 3))) - 2
            im.minus(
                im.plus(
                    im.plus("a", 1),
                    im.plus(
                        im.maximum("a", 1),
                        im.plus(im.minus("a", 1), im.plus("a", 3)),
                    ),
                ),
                2,
            ),
        ),
        (
            # minimum(1 - sym, 1 + sym) + (maximum(maximum(1 - sym, 1 + sym), 1 - sym) + maximum(1 - sym, 1 - sym))
            im.plus(
                im.minimum(im.minus(1, "a"), im.plus(1, "a")),
                im.plus(
                    im.maximum(im.maximum(im.minus(1, "a"), im.plus(1, "a")), im.minus(1, "a")),
                    im.maximum(im.minus(1, "a"), im.minus(1, "a")),
                ),
            ),
            # minimum(1 - sym, sym + 1) + (maximum(1 - sym, sym + 1) + (1 - sym))
            im.plus(
                im.minimum(im.minus(1, "a"), im.plus("a", 1)),
                im.plus(im.maximum(im.minus(1, "a"), im.plus("a", 1)), im.minus(1, "a")),
            ),
        ),
        # InfinityLiteral folding
        (
            im.call("maximum")(im.literal_from_value(1), itir.InfinityLiteral.POSITIVE),
            itir.InfinityLiteral.POSITIVE,
        ),
        (
            im.call("maximum")(itir.InfinityLiteral.POSITIVE, im.literal_from_value(1)),
            itir.InfinityLiteral.POSITIVE,
        ),
        (
            im.call("maximum")(im.literal_from_value(1), itir.InfinityLiteral.NEGATIVE),
            im.literal_from_value(1),
        ),
        (
            im.call("maximum")(itir.InfinityLiteral.NEGATIVE, im.literal_from_value(1)),
            im.literal_from_value(1),
        ),
        (
            im.call("minimum")(im.literal_from_value(1), itir.InfinityLiteral.POSITIVE),
            im.literal_from_value(1),
        ),
        (
            im.call("minimum")(itir.InfinityLiteral.POSITIVE, im.literal_from_value(1)),
            im.literal_from_value(1),
        ),
        (
            im.call("minimum")(im.literal_from_value(1), itir.InfinityLiteral.NEGATIVE),
            itir.InfinityLiteral.NEGATIVE,
        ),
        (
            im.call("minimum")(itir.InfinityLiteral.NEGATIVE, im.literal_from_value(1)),
            itir.InfinityLiteral.NEGATIVE,
        ),
        (
            im.call("greater")(im.literal_from_value(1), itir.InfinityLiteral.POSITIVE),
            im.literal_from_value(False),
        ),
        (
            im.call("greater")(im.literal_from_value(1), itir.InfinityLiteral.NEGATIVE),
            im.literal_from_value(True),
        ),
        (
            im.call("less")(im.literal_from_value(1), itir.InfinityLiteral.POSITIVE),
            im.literal_from_value(True),
        ),
        (
            im.call("less")(im.literal_from_value(1), itir.InfinityLiteral.NEGATIVE),
            im.literal_from_value(False),
        ),
        (
            im.call("greater")(itir.InfinityLiteral.POSITIVE, im.literal_from_value(1)),
            im.literal_from_value(True),
        ),
        (
            im.call("greater")(itir.InfinityLiteral.NEGATIVE, im.literal_from_value(1)),
            im.literal_from_value(False),
        ),
        (
            im.call("less")(itir.InfinityLiteral.POSITIVE, im.literal_from_value(1)),
            im.literal_from_value(False),
        ),
        (
            im.call("less")(itir.InfinityLiteral.NEGATIVE, im.literal_from_value(1)),
            im.literal_from_value(True),
        ),
    ),
    ids=lambda x: str(x[0]),
)
def test_constant_folding(test_case):
    testee, expected = test_case
    actual = constant_folding.ConstantFolding.apply(testee)
    assert actual == im.ensure_expr(expected)


@pytest.mark.parametrize(
    "testee",
    [
        im.call("f")("a", 1),
        im.minus("a", "b"),
        im.lambda_("a")(im.make_tuple(im.minus("a", 1), im.minus(im.call("neg")("a"), "b"))),
    ],
    ids=str,
)
def test_no_change_returns_same_object(testee):
    assert constant_folding.ConstantFolding.apply(testee) is testee


def test_no_change_keeps_type():
    testee = im.minus("a", "b")
    testee.type = float_type
    assert constant_folding.ConstantFolding.apply(testee) is testee
    assert testee.type == float_type


def test_lost_domain_is_a_change():
    # the literal is rebuilt without the domain, which `==` does not see
    testee = im.minus("a", 1)
    testee.args[1].annex.domain = "domain"
    actual = constant_folding.ConstantFolding.apply(testee)
    assert actual == testee
    assert actual is not testee
    assert testee.args[1].annex.domain == "domain"


def test_minus_keeps_domain_and_location():
    testee = im.minus("a", "b")
    testee.annex.domain = "domain"
    testee.location = eve.SourceLocation("file", 1, 1)
    actual = constant_folding.ConstantFolding.apply(im.make_tuple(testee, im.plus(1, 1)))
    assert actual == im.make_tuple(im.minus("a", "b"), 2)
    assert actual.args[0].annex.domain == "domain"
    assert actual.args[0].location == testee.location


@pytest.mark.parametrize(
    "testee",
    [
        im.call("maximum")("a", itir.InfinityLiteral.POSITIVE),
        im.call("minimum")("a", itir.InfinityLiteral.NEGATIVE),
        im.plus("a", itir.InfinityLiteral.POSITIVE),
    ],
    ids=str,
)
def test_infinity_literal_not_modified(testee):
    testee.annex.domain = "domain"
    testee.location = eve.SourceLocation("file", 1, 1)
    actual = constant_folding.ConstantFolding.apply(testee)
    assert actual.annex.domain == "domain"
    for literal in (itir.InfinityLiteral.POSITIVE, itir.InfinityLiteral.NEGATIVE):
        assert not hasattr(getattr(literal, "__node_annex__", None), "domain")
        assert literal.location is None


def test_returned_child_not_modified():
    child = im.ref("a")
    testee = im.plus(child, 0)
    testee.annex.domain = "domain"
    testee.location = eve.SourceLocation("file", 1, 1)
    actual = constant_folding.ConstantFolding.apply(testee)
    assert actual == im.ref("a")
    assert actual.annex.domain == "domain"
    assert not hasattr(child.annex, "domain")
    assert child.location is None


def test_infinity_plus_infinity_raises():
    with pytest.raises(AssertionError):
        constant_folding.ConstantFolding.apply(
            im.plus(itir.InfinityLiteral.POSITIVE, itir.InfinityLiteral.POSITIVE)
        )


@pytest.mark.parametrize(
    "testee, expected",
    [
        # `canonicalize_minus`, `fold_neutral_op` before `fold_arithmetic_builtins`, which promotes
        (im.minus(im.literal("2", "uint64"), im.literal("0", "int64")), im.literal("2", "uint64")),
        (im.plus(im.literal("1", "int32"), im.literal("0", "int64")), im.literal("1", "int32")),
    ],
    ids=str,
)
def test_rule_order(testee, expected):
    assert constant_folding.ConstantFolding.apply(testee) == expected


def test_minus_in_changed_expression_loses_type():
    minus = im.minus("a", "b")
    minus.type = float_type
    actual = constant_folding.ConstantFolding.apply(im.make_tuple(minus, im.plus(1, 1)))
    assert actual == im.make_tuple(im.minus("a", "b"), 2)
    assert actual.args[0].type is None
    assert minus.type == float_type
