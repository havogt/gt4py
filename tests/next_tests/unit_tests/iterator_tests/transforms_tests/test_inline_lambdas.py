# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next.type_system import type_specifications as ts
from gt4py.eve import SourceLocation
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.inline_lambdas import (
    InlineLambdas,
    inline_lambda,
)

from next_tests.unit_tests.iterator_tests.transforms_tests.utils import metadata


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


@pytest.mark.parametrize(
    "body", [im.plus("b", 1), im.ref("x"), im.plus("x", "x")], ids=["unused", "argument", "twice"]
)
def test_input_metadata_is_not_modified(body):
    arg = im.plus("c", 1)
    body.location = arg.location = SourceLocation("file", 1, 1)
    testee = im.let("x", arg)(body)
    testee.location = SourceLocation("file", 2, 1)
    testee.annex.domain = "domain"
    expected = metadata(testee)
    result = inline_lambda(testee)
    assert result.location == testee.location and result.annex.domain == "domain"
    assert metadata(testee) == expected


@pytest.mark.parametrize("params", ["xx", "xy"], ids=["same_param", "same_arg"])
def test_result_has_no_node_twice(params):
    arg = im.plus("a", "b")
    result = inline_lambda(
        im.let(*((param, arg) for param in sorted(set(params))))(im.call("f")(*params))
    )
    nodes = [node for node in result.pre_walk_values() if isinstance(node, ir.Node)]
    assert len({id(node) for node in nodes}) == len(nodes)


def test_unchanged_subtrees_are_shared():
    unchanged = im.lambda_("y")(im.plus("y", "b"))
    result = inline_lambda(im.let("x", "a")(im.call("f")("x", unchanged)))
    assert result.args[1] is unchanged


def test_rename_keeps_type_of_symbol():
    int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
    # `y` is renamed to not capture the argument
    result = inline_lambda(
        im.let("x", "y")(im.lambda_(im.sym("y", int_type))(im.plus("x", im.ref("y", int_type))))
    )
    assert result == im.lambda_("y_")(im.plus("y", "y_"))
    assert result.params[0].type == result.expr.args[1].type == int_type


def test_renamed_param_does_not_capture_name_in_body():
    testee = im.let("a", im.make_tuple("a", "b"))(im.plus(im.tuple_get(0, "a"), "a_"))
    assert inline_lambda(testee) == im.plus(im.tuple_get(0, im.make_tuple("a", "b")), "a_")


def test_renamed_inner_param_does_not_capture_name_in_body():
    # `y` is renamed to not capture the argument
    testee = im.let("x", "y")(im.lambda_("y")(im.call("f")("x", "y", "y_")))
    assert inline_lambda(testee) == im.lambda_("y__")(im.call("f")("y", "y__", "y_"))


def test_renamed_param_is_not_a_builtin():
    # `cast_` is a builtin
    testee = im.let("x", "cast")(im.lambda_("cast")(im.plus("x", "cast")))
    assert inline_lambda(testee) == im.lambda_("cast__")(im.plus("cast", "cast__"))


def test_opcount_preserving_param_named_like_builtin():
    testee = im.let("log", im.plus("x", 1))(im.multiplies_("log", "log"))
    assert inline_lambda(testee, opcount_preserving=True) == testee
