# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

from gt4py.eve import SourceLocation
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import simplify
from gt4py.next.iterator.transforms.simplify import Simplify
from gt4py.next.iterator.type_system import inference
from gt4py.next.type_system import type_specifications as ts

T = ts.ScalarType(kind=ts.ScalarKind.INT32)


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
            im.let("x", op("a"))(im.let("y", "x")(im.plus("y", "y"))),
            im.let("y", op("a"))(im.plus("y", "y")),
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
def test_simplify(testee, expected):
    before = str(testee)
    actual = Simplify.apply(testee)
    assert actual == expected
    assert Simplify.apply(actual) == actual
    assert str(testee) == before


def test_types_are_preserved():
    a, b = im.ref("a", T), im.ref("b", T)
    testee = im.let(("x", im.plus(a, b)), ("y", a), ("z", im.minus(b, 1)))(
        im.plus(im.multiplies_("x", "x"), im.minus("y", im.plus("z", 1)))
    )
    testee = inference.infer(testee, offset_provider_type={}, allow_undeclared_symbols=True)
    actual = Simplify.apply(testee)
    assert actual == im.let("x", im.plus("a", "b"))(
        im.plus(im.multiplies_("x", "x"), im.minus("a", "b"))
    )
    expected = inference.infer(actual, offset_provider_type={}, allow_undeclared_symbols=True)
    for node, ref in zip(actual.pre_walk_values(), expected.pre_walk_values(), strict=True):
        assert getattr(node, "type", None) == getattr(ref, "type", None)


def test_input_is_not_modified():
    a = im.ref("a", T)
    testee = im.plus(a, 0)
    testee.type = T
    testee.location = SourceLocation("file", 1, 1)
    assert Simplify.apply(testee) == a
    assert a.location is None


def _folded_to_child_with_domain():
    testee = im.plus(im.ref("a", T), 0)
    testee.type = T
    testee.annex.domain = "domain"
    return testee


def _partially_typed():
    testee = im.minus("a", "b")
    testee.type = T
    return testee


@pytest.mark.parametrize("factory", [_folded_to_child_with_domain, _partially_typed])
def test_input_metadata_is_not_modified(factory):
    testee = factory()
    expected = _metadata(testee)
    Simplify.apply(testee)
    assert _metadata(testee) == expected


def _metadata(node):
    return copy.deepcopy(
        [
            (n.type, n.location, dict(getattr(n, "__node_annex__", {}) and n.annex.__dict__))
            for n in node.pre_walk_values()
            if isinstance(n, ir.Node)
        ]
    )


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

    def count_calls(cls):
        orig = cls.visit

        def visit(self, *args, **kwargs):
            nonlocal visits
            visits += 1
            return orig(self, *args, **kwargs)

        monkeypatch.setattr(cls, "visit", visit)

    count_calls(Simplify)
    count_calls(simplify._Occurrences)

    def count(depth):
        nonlocal visits
        expr = factory(depth)
        visits = 0
        Simplify.apply(expr)
        return visits

    assert count(40) < 2.2 * count(20)
