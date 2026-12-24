# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.eve.concepts import SourceLocation
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import inline_and_fold as inline_and_fold_module
from gt4py.next.iterator.transforms.inline_and_fold import inline_and_fold
from gt4py.next.iterator.type_system import inference
from gt4py.next.type_system import type_specifications as ts

from next_tests.unit_tests.iterator_tests.transforms_tests.utils import metadata


int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)


def op(*args):
    return im.call("opaque")(*args)


@pytest.mark.parametrize(
    "testee, expected",
    [
        pytest.param(im.let("x", op("a"))(op("x")), op(op("a")), id="single_use"),
        pytest.param(
            im.let("x", op("a"))(op("x", "x")), im.let("x", op("a"))(op("x", "x")), id="multi_use"
        ),
        pytest.param(im.let("x", op("a"))("b"), im.ref("b"), id="unused"),
        pytest.param(
            im.let("x", op("a"))(im.as_fieldop("deref")(im.if_("c", "x", "b"))),
            im.as_fieldop("deref")(im.if_("c", op("a"), "b")),
            id="single_use_in_branch_of_as_fieldop_arg",
        ),
        pytest.param(im.let("x", "a")(op("x", "x")), op("a", "a"), id="trivial"),
        pytest.param(
            im.let(("x", op("a")), ("y", op("b")), ("z", "c"))(op("x", "x", "y", "z", "z")),
            im.let("x", op("a"))(op("x", "x", op("b"), "c", "c")),
            id="partial",
        ),
        pytest.param(
            # `y` is only used by the unused `z`
            im.let("y", op("a"))(im.let("z", op("y"))(op("y"))),
            op(op("a")),
            id="reference_in_unused_arg",
        ),
        pytest.param(
            im.let("x", op("a"))(im.if_(im.eq(8, 8), "x", op("x", "x"))),
            op("a"),
            id="reference_in_dead_branch",
        ),
        pytest.param(
            im.let("x", op("a"))(
                im.let("c", im.eq(8, 8))(im.if_("c", op("x"), im.let("y", "x")(op("y", "y"))))
            ),
            op(op("a")),
            id="reference_in_branch_dead_after_inlining",
        ),
        pytest.param(
            im.let("f", im.lambda_("p")(im.plus("p", "p")))(im.call("f")(op("a"))),
            im.let("p", op("a"))(im.plus("p", "p")),
            id="opcount_of_function_arg",
        ),
        pytest.param(
            # `x` is referenced once, but `p` twice
            im.let("x", op("a"))(
                im.let("f", im.lambda_("p")(im.plus("p", "p")))(im.call("f")("x"))
            ),
            im.let("p", op("a"))(im.plus("p", "p")),
            id="opcount_of_aliased_function_arg",
        ),
        pytest.param(
            im.let("x", op("a"))(
                im.let("f", im.lambda_("p")(op("p", "x")))(op(im.call("f")(1), im.call("f")(2)))
            ),
            im.let("x", op("a"))(op(op(1, "x"), op(2, "x"))),
            id="opcount_of_name_in_function",
        ),
        pytest.param(
            im.let("x", op("a"))(
                im.let("f", im.if_(im.eq(8, 8), im.lambda_("p")(op("p", "x")), "g"))(
                    op(im.call("f")(1), im.call("f")(2))
                )
            ),
            im.let("x", op("a"))(op(op(1, "x"), op(2, "x"))),
            id="opcount_of_name_in_function_in_branch",
        ),
        pytest.param(
            im.let("x", op("a"))(
                im.let("f", im.call(im.lambda_("q")(im.lambda_("p")(op("p", "x"))))("b"))(
                    op(im.call("f")(1), im.call("f")(2))
                )
            ),
            im.let("x", op("a"))(op(op(1, "x"), op(2, "x"))),
            id="opcount_of_name_in_returned_function",
        ),
        pytest.param(
            im.let("x", op("a"))(
                im.let("h", im.lambda_("g")(op(im.call("g")(1), im.call("g")(2))))(
                    im.call("h")(im.lambda_("p")(op("p", "x")))
                )
            ),
            im.let("x", op("a"))(op(op(1, "x"), op(2, "x"))),
            id="opcount_of_name_in_function_passed_to_function",
        ),
        pytest.param(
            im.let("x", op("a"))(im.let("y", "x")(im.plus("y", "y"))),
            im.let("x", op("a"))(im.plus("x", "x")),
            id="opcount_of_alias",
        ),
        pytest.param(
            im.let("f", im.lambda_("g", "x")(im.call("g")(im.call("g")("x"))))(
                im.call("f")(im.lambda_("y")(op("y")), "a")
            ),
            op(op("a")),
            id="higher_order",
        ),
        pytest.param(
            im.call(im.if_(True, im.lambda_("x")(op("x")), im.lambda_("x")("x")))("a"),
            op("a"),
            id="function_from_branch",
        ),
        pytest.param(
            im.call(im.let("z", op("b"))(im.lambda_("x")(op("x", "z"))))("a"),
            op("a", op("b")),
            id="function_from_let",
        ),
        pytest.param(
            im.let("x", im.plus("a", 1))(im.plus("x", 1)), im.plus("a", 2), id="fold_after_inline"
        ),
        pytest.param(im.minus(im.minus("a", 1), 1), im.minus("a", 2), id="minus"),
        pytest.param(
            im.plus(im.plus("a", 1), 1), im.plus("a", 2), id="fold_with_unchanged_children"
        ),
        pytest.param(
            im.call(im.lambda_()(op("a")))(),
            op("a"),
            id="no_params",
        ),
        pytest.param(
            im.let("f", im.lambda_("p")(op("p", op("a"))))(op(im.call("f")(1), im.call("f")(2))),
            op(op(1, op("a")), op(2, op("a"))),
            id="function_called_twice",
        ),
        # name collisions
        pytest.param(
            im.let("x", "y")(im.lambda_("y")(op("x", "y"))),
            im.lambda_("y_")(op("y", "y_")),
            id="capture_by_lambda",
        ),
        pytest.param(
            im.let("x", op("y"))(im.lambda_("y")(op("x", "y"))),
            im.lambda_("y_")(op(op("y"), "y_")),
            id="capture_of_suspended_arg",
        ),
        pytest.param(
            im.let("x", "y")(im.let("y", op("a"))(op("x", "y", "y"))),
            im.let("y_", op("a"))(op("y", "y_", "y_")),
            id="capture_by_let",
        ),
        pytest.param(
            im.let("x", "y")(im.lambda_("y")(im.lambda_("y_")(op("x", "y", "y_")))),
            im.lambda_("y_")(im.lambda_("y__")(op("y", "y_", "y__"))),
            id="capture_of_renamed",
        ),
        pytest.param(
            # `x` is not referenced in the lambda, so renaming `y` is not needed
            im.let("x", "y")(op("x", im.lambda_("y")("y"))),
            op("y", im.lambda_("y")("y")),
            id="no_needless_renaming",
        ),
        pytest.param(
            im.let("x", "a")(op("x", im.let("x", op("x"))(op("x", "x")))),
            op("a", im.let("x", op("a"))(op("x", "x"))),
            id="shadowing",
        ),
        pytest.param(
            # the arguments of a let are not in the scope of its parameters
            im.let(("x", "y"), ("y", "x"))(op("x", "y")),
            op("y", "x"),
            id="swap",
        ),
        pytest.param(
            # `z` in `f` is the outer one
            im.let("f", im.lambda_("x")(op("x", "z")))(im.lambda_("z")(im.call("f")("z"))),
            im.lambda_("z_")(op("z_", "z")),
            id="capture_of_free_name_of_function",
        ),
    ],
)
def test_inline_and_fold(testee, expected):
    before = metadata(testee)
    actual = inline_and_fold(testee)
    assert actual == expected
    assert inline_and_fold(actual) == actual
    assert metadata(testee) == before
    nodes = [node for node in actual.pre_walk_values() if isinstance(node, itir.Node)]
    assert len({id(node) for node in nodes}) == len(nodes)


def test_unchanged_nodes_are_shared():
    unchanged = im.let("x", op("a"))(im.plus("x", "x"))
    assert inline_and_fold(unchanged) is unchanged
    result = inline_and_fold(op(im.plus(1, 1), unchanged))
    assert result.args[1] is unchanged


def test_program():
    domain = im.domain(common.GridType.CARTESIAN, {common.Dimension("IDim"): (0, im.plus(1, 1))})
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a"), im.sym("out")],
        declarations=[],
        body=[itir.SetAt(expr=im.let("x", "a")(im.not_("x")), domain=domain, target=im.ref("out"))],
    )
    result = inline_and_fold(program)
    assert result.body[0].expr == im.not_("a")
    assert result.body[0].domain == im.domain(
        common.GridType.CARTESIAN, {common.Dimension("IDim"): (0, 2)}
    )
    assert inline_and_fold(result) is result


def test_types():
    a, b = im.ref("a", int_type), im.ref("b", int_type)
    testee = im.let(("x", im.plus(a, b)), ("y", a), ("z", im.minus(b, 1)))(
        im.plus(im.multiplies_("x", "x"), im.minus("y", im.plus("z", 1)))
    )
    testee = inference.infer(testee, offset_provider_type={}, allow_undeclared_symbols=True)
    actual = inline_and_fold(testee)
    assert actual == im.let("x", im.plus("a", "b"))(
        im.plus(im.multiplies_("x", "x"), im.minus("a", "b"))
    )
    expected = inference.infer(actual, offset_provider_type={}, allow_undeclared_symbols=True)
    # a folded expression can be untyped, but the type must not be wrong
    for node, ref in zip(actual.pre_walk_values(), expected.pre_walk_values(), strict=True):
        assert getattr(node, "type", None) in (None, getattr(ref, "type", None))
    # the let lost two parameters
    assert actual.fun.type == expected.fun.type


def test_domain_is_preserved():
    testee = op(op(im.plus(1, 1)))
    testee.annex.domain = "outer"
    testee.args[0].annex.domain = "inner"
    result = inline_and_fold(testee)
    assert result == op(op(2))
    assert result.annex.domain == "outer" and result.args[0].annex.domain == "inner"


@pytest.mark.parametrize(
    "testee",
    [
        im.if_(True, op("a"), "b"),
        im.let("x", op("a"))("x"),
        im.let("x", "b")(op("a")),
        im.if_(True, itir.InfinityLiteral.POSITIVE, "b"),
    ],
    ids=["branch", "argument", "body", "infinity"],
)
def test_metadata_of_removed_call(testee):
    testee.annex.domain = "domain"
    testee.location = SourceLocation("file", 1, 1)
    before = metadata(testee)
    result = inline_and_fold(testee)
    assert result.annex.domain == "domain" and result.location == testee.location
    assert metadata(testee) == before


@pytest.mark.parametrize("name", ["POSITIVE", "NEGATIVE"])
def test_infinity_literals_are_not_shared(name):
    infinity = getattr(itir.InfinityLiteral, name)
    testee = im.plus("a", infinity)
    testee.annex.domain = "domain"
    before = metadata(infinity)
    result = inline_and_fold(op(testee, im.plus("a", infinity)))
    assert result == op(infinity, infinity)
    assert all(arg is not infinity for arg in result.args)
    assert metadata(infinity) == before


def _nested_lets(depth):
    expr = im.ref(f"x{depth}")
    for i in reversed(range(depth)):
        expr = im.let(f"x{i + 1}", op(f"x{i}", f"x{i}"))(expr)
    return expr


def _nested_calls(depth):
    expr = im.ref("a")
    for _ in range(depth):
        expr = im.call("f")(expr)
    return im.let("f", im.lambda_("x")(im.not_("x")))(expr)


@pytest.mark.parametrize("factory", [_nested_lets, _nested_calls])
def test_linear_in_nesting_depth(monkeypatch, factory):
    visits = 0

    def count_calls(cls, name):
        original = getattr(cls, name)

        def visit(self, *args, **kwargs):
            nonlocal visits
            visits += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, visit)

    count_calls(inline_and_fold_module._InlineAndFold, "visit")
    count_calls(inline_and_fold_module._Uses, "_visit")

    def count(depth):
        nonlocal visits
        expr = factory(depth)
        visits = 0
        inline_and_fold(expr)
        return visits

    assert count(40) < 2.2 * count(20)


def test_param_named_like_builtin_is_renamed():
    # `cast_` is a builtin, too
    testee = im.lambda_("log", "cast_", "a")(im.call("f")("log", "cast_", "a", "log_"))
    expected = im.lambda_("log__", "cast__", "a")(im.call("f")("log__", "cast__", "a", "log_"))
    assert inline_and_fold(testee) == expected
    assert inline_and_fold(expected) is expected


def test_let_param_named_like_builtin_is_renamed():
    testee = im.let("log", im.call("f")("x"))(im.plus("log", im.call("log")(im.plus("log", 1))))
    # the callee is the parameter, not the builtin
    expected = im.let("log_", im.call("f")("x"))(
        im.plus("log_", im.call("log_")(im.plus("log_", 1)))
    )
    assert inline_and_fold(testee) == expected
