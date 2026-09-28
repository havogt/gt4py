# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from gt4py.next import common
import pytest
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import (
    concat_where,
    inline_lambdas,
)
from gt4py.next.type_system import type_specifications as ts
from next_tests.integration_tests.cases_utils import IDim

int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
field_type = ts.FieldType(dims=[IDim], dtype=int_type)


def cases():
    return [
        # testee, expected
        (
            im.concat_where(im.and_("cond1", "cond2"), "a", "b"),
            im.concat_where("cond1", im.concat_where("cond2", "a", "b"), "b"),
        ),
        (
            im.concat_where(im.or_("cond1", "cond2"), "a", "b"),
            im.concat_where("cond1", "a", im.concat_where("cond2", "a", "b")),
        ),
        (
            im.concat_where(im.domain(common.GridType.CARTESIAN, {IDim: (0, 1)}), "a", "b"),
            im.concat_where(
                im.domain(common.GridType.CARTESIAN, {IDim: (itir.InfinityLiteral.NEGATIVE, 0)}),
                "b",
                im.concat_where(
                    im.domain(
                        common.GridType.CARTESIAN, {IDim: (1, itir.InfinityLiteral.POSITIVE)}
                    ),
                    "b",
                    "a",
                ),
            ),
        ),
        (  # not transformed
            im.concat_where(
                im.domain(common.GridType.CARTESIAN, {IDim: (0, itir.InfinityLiteral.POSITIVE)}),
                "a",
                "b",
            ),
            im.concat_where(
                im.domain(common.GridType.CARTESIAN, {IDim: (0, itir.InfinityLiteral.POSITIVE)}),
                "a",
                "b",
            ),
        ),
    ]


@pytest.mark.parametrize("testee, expected", cases())
def test_nested_concat_where(testee, expected):
    actual = concat_where.canonicalize_domain_argument(testee)
    actual = inline_lambdas.InlineLambdas.apply(actual, opcount_preserving=True)

    assert actual == expected


def test_keep_evaluation_order():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 1)})
    testee = im.concat_where(domain, im.ref("a"), im.ref("b"))
    actual = concat_where.canonicalize_domain_argument(testee, keep_evaluation_order=True)

    assert [str(arg) for arg in actual.args] == ["a", "b"]
    default = concat_where.canonicalize_domain_argument(testee)
    assert inline_lambdas.InlineLambdas.apply(
        actual, opcount_preserving=True
    ) == inline_lambdas.InlineLambdas.apply(default, opcount_preserving=True)


def test_let_bound_domain_used_twice():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (itir.InfinityLiteral.NEGATIVE, 2)})
    testee = im.let("d", domain)(
        im.plus(im.concat_where("d", "a", "b"), im.concat_where("d", "b", "a"))
    )

    actual = concat_where.canonicalize_domain_argument(testee)

    assert actual == im.plus(im.concat_where(domain, "a", "b"), im.concat_where(domain, "b", "a"))
