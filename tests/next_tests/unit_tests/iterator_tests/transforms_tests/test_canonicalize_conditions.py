# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import pytest

import gt4py.next as gtx
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.canonicalize_conditions import CanonicalizeConditions


Transformation = CanonicalizeConditions.Transformation

IDim = gtx.Dimension("IDim")


def test_if_not_swap():
    testee = im.if_(im.not_("c"), "a", "b")
    expected = im.if_("c", "b", "a")

    assert CanonicalizeConditions.apply(testee, Transformation.IF_NOT_SWAP) == expected


def test_if_not_swap_only_at_the_head():
    testee = im.if_("c", im.not_("a"), "b")

    assert CanonicalizeConditions.apply(testee, Transformation.IF_NOT_SWAP) == testee


@pytest.mark.parametrize(
    "op, negated",
    [
        ("less", "greater_equal"),
        ("less_equal", "greater"),
        ("greater", "less_equal"),
        ("greater_equal", "less"),
        ("eq", "not_eq"),
        ("not_eq", "eq"),
    ],
)
def test_negation_normal_form_comparisons(op, negated):
    testee = im.not_(im.call(op)("a", "b"))
    expected = im.call(negated)("a", "b")

    assert CanonicalizeConditions.apply(testee, Transformation.NEGATION_NORMAL_FORM) == expected


def test_negation_normal_form_double_negation():
    testee = im.not_(im.not_(im.less("a", "b")))

    assert CanonicalizeConditions.apply(testee, Transformation.NEGATION_NORMAL_FORM) == im.less(
        "a", "b"
    )


def test_negation_normal_form_de_morgan():
    testee = im.not_(im.and_(im.less("a", "b"), im.or_("c", im.not_("d"))))
    # the negations are pushed all the way in, in place
    expected = im.or_(im.greater_equal("a", "b"), im.and_(im.not_("c"), "d"))

    assert CanonicalizeConditions.apply(testee, Transformation.NEGATION_NORMAL_FORM) == expected


def test_negation_normal_form_keeps_an_atomic_negation():
    testee = im.not_(im.deref("m"))

    assert CanonicalizeConditions.apply(testee, Transformation.NEGATION_NORMAL_FORM) == testee


@pytest.mark.parametrize("op, flipped", [("greater", "less"), ("greater_equal", "less_equal")])
def test_comparison_orientation(op, flipped):
    testee = im.call(op)("a", "b")
    expected = im.call(flipped)("b", "a")

    assert CanonicalizeConditions.apply(testee, Transformation.COMPARISON_ORIENTATION) == expected


@pytest.mark.parametrize("op", ["less", "less_equal", "eq", "not_eq"])
def test_comparison_orientation_keeps_the_canonical_operators(op):
    testee = im.call(op)("a", "b")

    assert CanonicalizeConditions.apply(testee, Transformation.COMPARISON_ORIENTATION) == testee


def test_if_not_swap_precedes_negation_normal_form():
    testee = im.if_(im.not_(im.or_(im.less("a", "b"), im.less_equal("c", "d"))), "x", "y")
    expected = im.if_(im.or_(im.less("a", "b"), im.less_equal("c", "d")), "y", "x")

    assert CanonicalizeConditions.apply(testee) == expected


def test_the_two_spellings_of_a_negated_condition_agree():
    # `where(c, a, b)` and `where(not c, b, a)` normalize to the same term
    cond = im.or_(im.greater("a", "b"), im.less_equal("c", "d"))

    assert CanonicalizeConditions.apply(im.if_(cond, "x", "y")) == CanonicalizeConditions.apply(
        im.if_(im.not_(cond), "y", "x")
    )


def test_all_rules_together():
    testee = im.if_(im.not_(im.or_(im.greater("a", "b"), im.less_equal("c", "d"))), "x", "y")
    expected = im.if_(im.or_(im.less("b", "a"), im.less_equal("c", "d")), "y", "x")

    assert CanonicalizeConditions.apply(testee) == expected


def test_idempotent():
    testee = im.if_(
        im.not_(im.and_(im.greater_equal("a", "b"), im.not_(im.eq("c", "d")))), "x", "y"
    )

    once = CanonicalizeConditions.apply(testee)
    assert CanonicalizeConditions.apply(once) == once


def _negate(field):
    return im.as_fieldop(im.lambda_("q")(im.not_(im.deref("q"))))(field)


def _where(cond, true_branch, false_branch):
    return im.as_fieldop(
        im.lambda_("c", "x", "y")(im.if_(im.deref("c"), im.deref("x"), im.deref("y")))
    )(cond, true_branch, false_branch)


def test_field_if_not_swap():
    testee = _where(_negate("m"), "a", "b")
    expected = _where("m", "b", "a")

    assert CanonicalizeConditions.apply(testee, Transformation.FIELD_IF_NOT_SWAP) == expected


def test_field_if_not_swap_falls_back_to_the_body_when_a_branch_is_not_a_bare_deref():
    testee = im.as_fieldop(
        im.lambda_("c", "x", "y")(im.if_(im.deref("c"), im.plus(im.deref("x"), 1), im.deref("y")))
    )(_negate("m"), "a", "b")
    expected = im.as_fieldop(
        im.lambda_("c", "x", "y")(im.if_(im.deref("c"), im.deref("y"), im.plus(im.deref("x"), 1)))
    )("m", "a", "b")

    assert CanonicalizeConditions.apply(testee, Transformation.FIELD_IF_NOT_SWAP) == expected


def test_the_two_field_level_spellings_of_a_mask_agree():
    # `where(m, a, b)` and `where(~m, b, a)`, as the frontend lowers them
    assert CanonicalizeConditions.apply(
        _where(_negate("m"), "b", "a")
    ) == CanonicalizeConditions.apply(_where("m", "a", "b"))


def test_field_if_not_swap_needs_a_single_use_of_the_condition():
    # `c` is read twice, so dropping the negation would change the other read
    testee = im.as_fieldop(
        im.lambda_("c", "x", "y")(
            im.if_(im.deref("c"), im.deref("x"), im.and_(im.deref("c"), im.deref("y")))
        )
    )(_negate("m"), "a", "b")

    assert CanonicalizeConditions.apply(testee, Transformation.FIELD_IF_NOT_SWAP) == testee


def test_field_if_not_swap_leaves_a_negation_carrying_a_domain():
    domain = im.domain("cartesian_domain", {IDim: (0, 10)})
    negation = im.as_fieldop(im.lambda_("q")(im.not_(im.deref("q"))), domain)("m")
    testee = _where(negation, "a", "b")

    assert CanonicalizeConditions.apply(testee, Transformation.FIELD_IF_NOT_SWAP) == testee


def test_field_if_not_swap_leaves_a_non_negation_argument():
    testee = _where(im.as_fieldop(im.lambda_("q")(im.deref("q")))("m"), "a", "b")

    assert CanonicalizeConditions.apply(testee, Transformation.FIELD_IF_NOT_SWAP) == testee


def test_field_if_not_swap_idempotent():
    once = CanonicalizeConditions.apply(_where(_negate("m"), "a", "b"))

    assert CanonicalizeConditions.apply(once) == once


def test_let_field_if_not_swap():
    # `where(~m, (a, b), (c, d))`: the tuple path shares one let-bound negation
    testee = im.let("cond", _negate("m"))(
        im.make_tuple(_where("cond", "a", "b"), _where("cond", "c", "d"))
    )
    # the binding is trivial after the rewrite, so it is inlined: nothing on the field-view
    # driver would do it later, and the two spellings would differ by a bare redex
    expected = im.make_tuple(_where("m", "b", "a"), _where("m", "d", "c"))

    assert CanonicalizeConditions.apply(testee, Transformation.LET_FIELD_IF_NOT_SWAP) == expected


def test_let_field_if_not_swap_keeps_a_non_trivial_binding():
    mask = im.as_fieldop(im.lambda_("q")(im.deref("q")))("m")
    testee = im.let("cond", _negate(mask))(
        im.make_tuple(_where("cond", "a", "b"), _where("cond", "c", "d"))
    )
    expected = im.let("cond", mask)(
        im.make_tuple(_where("cond", "b", "a"), _where("cond", "d", "c"))
    )

    assert CanonicalizeConditions.apply(testee, Transformation.LET_FIELD_IF_NOT_SWAP) == expected


def test_the_two_tuple_spellings_of_a_mask_agree():
    negated = im.let("cond", _negate("m"))(
        im.make_tuple(_where("cond", "b", "a"), _where("cond", "d", "c"))
    )
    # what `where(m, (a, c), (b, d))` lowers to: the mask is a parameter, so there is no let
    plain = im.make_tuple(_where("m", "a", "b"), _where("m", "c", "d"))

    assert CanonicalizeConditions.apply(negated) == CanonicalizeConditions.apply(plain)


def test_let_field_if_not_swap_needs_every_use_to_be_a_mask_condition():
    testee = im.let("cond", _negate("m"))(im.make_tuple(_where("cond", "a", "b"), "cond"))

    assert CanonicalizeConditions.apply(testee, Transformation.LET_FIELD_IF_NOT_SWAP) == testee


def test_let_field_if_not_swap_declines_on_a_shadowed_binder():
    testee = im.let("cond", _negate("m"))(
        im.as_fieldop(im.lambda_("cond")(im.deref("cond")))(_where("cond", "a", "b"))
    )

    assert CanonicalizeConditions.apply(testee, Transformation.LET_FIELD_IF_NOT_SWAP) == testee
