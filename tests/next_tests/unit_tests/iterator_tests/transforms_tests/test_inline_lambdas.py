# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

from gt4py.next.type_system import type_specifications as ts
from gt4py.eve import SourceLocation
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.inline_lambdas import InlineLambdas, inline_lambda


test_data = [
    ("identity1", im.call(im.lambda_("x")("x"))("y"), im.ref("y")),
    ("identity2", im.call(im.lambda_("x")("x"))(im.plus("y", "y")), im.plus("y", "y")),
    ("unused_param", im.call(im.lambda_("x", "y")("x"))("x", "y"), im.ref("x")),
    (
        "composed_addition",
        im.call(im.lambda_("x")(im.plus("x", "x")))(im.plus("y", "y")),
        {
            True: im.call(im.lambda_("x")(im.plus("x", "x")))(im.plus("y", "y")),  # stays as is
            False: im.plus(im.plus("y", "y"), im.plus("y", "y")),
        },
    ),
    (
        "name_collision",
        im.call(im.lambda_("x")(im.plus("x", "x")))(im.plus("x", "y")),
        {
            True: im.call(im.lambda_("x")(im.plus("x", "x")))(im.plus("x", "y")),  # stays as is
            False: im.plus(im.plus("x", "y"), im.plus("x", "y")),
        },
    ),
    (
        "name_shadowing",
        im.call(im.lambda_("x")(im.multiplies_(im.call(im.lambda_("x")(im.plus("x", 1)))(2), "x")))(
            im.plus("x", "x")
        ),
        im.multiplies_(im.plus(2, 1), im.plus("x", "x")),
    ),
    (
        # ensure opcount preserving option works whether `itir.SymRef` has a type or not
        "typed_ref",
        im.let("a", im.call("opaque")())(
            im.plus(im.ref("a", ts.ScalarType(kind=ts.ScalarKind.FLOAT32)), im.ref("a", None))
        ),
        {
            True: im.let("a", im.call("opaque")())(
                im.plus(  # stays as is
                    im.ref("a", ts.ScalarType(kind=ts.ScalarKind.FLOAT32)), im.ref("a", None)
                )
            ),
            False: im.plus(im.call("opaque")(), im.call("opaque")()),
        },
    ),
    (
        # symbol clash when partially inlining (opcount preserving)
        "symbol_clash",
        # (λ(x, y) → f(x, x + y))(y + y, x)
        im.call(im.lambda_("x", "y")(im.call("f")("x", im.plus("x", "y"))))(im.plus("y", "y"), "x"),
        {
            # (λ(x_) → f(x_, x_ + x))(y + y)
            True: im.call(im.lambda_("x_")(im.call("f")("x_", im.plus("x_", "x"))))(
                im.plus("y", "y")
            ),
            # f(y + y, (y + y) + x)  # noqa: ERA001
            False: im.call("f")(im.plus("y", "y"), im.plus(im.plus("y", "y"), "x")),
        },
    ),
]


@pytest.mark.parametrize("opcount_preserving", [True, False])
@pytest.mark.parametrize("name,testee,expected", test_data)
def test(name, opcount_preserving, testee, expected):
    if isinstance(expected, dict):
        expected = expected[opcount_preserving]

    inlined = InlineLambdas.apply(testee, opcount_preserving=opcount_preserving)
    assert inlined == expected


def test_inline_lambda_args():
    testee = im.let("reduce_step", im.lambda_("x", "y")(im.plus("x", "y")))(
        im.lambda_("a")(
            im.call("reduce_step")(im.call("reduce_step")(im.call("reduce_step")("a", 1), 2), 3)
        )
    )
    expected = im.lambda_("a")(
        im.call(im.lambda_("x", "y")(im.plus("x", "y")))(
            im.call(im.lambda_("x", "y")(im.plus("x", "y")))(
                im.call(im.lambda_("x", "y")(im.plus("x", "y")))("a", 1), 2
            ),
            3,
        )
    )
    inlined = InlineLambdas.apply(testee, opcount_preserving=True, force_inline_lambda_args=True)
    assert inlined == expected


def test_type_preservation():
    testee = im.let("a", "b")("a")
    testee.type = testee.annex.type = ts.ScalarType(kind=ts.ScalarKind.FLOAT32)
    inlined = InlineLambdas.apply(testee)
    assert inlined.type == inlined.annex.type == ts.ScalarType(kind=ts.ScalarKind.FLOAT32)


def _metadata(node):
    return copy.deepcopy(
        [
            (n.type, n.location, dict(getattr(n, "__node_annex__", {}) and n.annex.__dict__))
            for n in node.pre_walk_values()
            if isinstance(n, ir.Node)
        ]
    )


@pytest.mark.parametrize("body", [im.plus("b", 1), im.ref("x")], ids=["unchanged_body", "argument"])
def test_input_metadata_is_not_modified(body):
    arg = im.plus("c", 1)
    body.location = arg.location = SourceLocation("file", 1, 1)
    testee = im.let("x", arg)(body)
    testee.annex.domain = "domain"
    expected = _metadata(testee)
    inline_lambda(testee)
    assert _metadata(testee) == expected
