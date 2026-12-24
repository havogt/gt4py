# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import re

import pytest

import gt4py.next as gtx
from gt4py.next import common, utils
from gt4py.next.ffront import source_utils
from gt4py.next.ffront.foast_to_gtir import FieldOperatorLowering
from gt4py.next.ffront.func_to_foast import FieldOperatorParser
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import conditions, merge_let, pass_manager, rewriting
from gt4py.next.iterator.type_system import inference
from gt4py.next.type_system import type_specifications as ts


IDim = gtx.Dimension("IDim")
float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
bool_type = ts.ScalarType(kind=ts.ScalarKind.BOOL)
i_field_type = ts.FieldType(dims=[IDim], dtype=float_type)
i_mask_type = ts.FieldType(dims=[IDim], dtype=bool_type)

NEGATED_COMPARISONS = [
    ("less", "greater_equal"),
    ("less_equal", "greater"),
    ("greater", "less_equal"),
    ("greater_equal", "less"),
    ("eq", "not_eq"),
    ("not_eq", "eq"),
]


def _apply_rule(rule: rewriting.Rule, expr: itir.Expr) -> itir.Expr:
    return rewriting.Walk([rule]).visit(expr)


def _negate(mask):
    return im.op_as_fieldop("not_")(mask)


def _compare(op, a="a", b="b"):
    return im.op_as_fieldop(op)(a, b)


def _where(mask, true_branch, false_branch):
    return im.op_as_fieldop("if_")(mask, true_branch, false_branch)


def test_swap_if_branches_negation():
    testee = im.if_(im.not_("c"), "a", "b")

    assert _apply_rule(conditions.swap_if_branches, testee) == im.if_("c", "b", "a")


def test_swap_if_branches_comparison():
    rule = conditions.swap_if_branches

    assert _apply_rule(rule, im.if_(im.less_equal("a", "b"), "x", "y")) == im.if_(
        im.less("b", "a"), "y", "x"
    )
    assert _apply_rule(rule, im.if_(im.not_eq("a", "b"), "x", "y")) == im.if_(
        im.eq("a", "b"), "y", "x"
    )


@pytest.mark.parametrize("cond", ["c", im.less("a", "b"), im.eq("a", "b"), im.and_("a", "b")])
def test_swap_if_branches_keeps_canonical_condition(cond):
    testee = im.if_(cond, im.not_("a"), "b")

    assert _apply_rule(conditions.swap_if_branches, testee) is testee


@pytest.mark.parametrize("op, negated", NEGATED_COMPARISONS)
def test_push_negation_inward_comparison(op, negated):
    testee = im.not_(im.call(op)("a", "b"))

    assert _apply_rule(conditions.push_negation_inward, testee) == im.call(negated)("a", "b")


def test_push_negation_inward_double_negation():
    testee = im.not_(im.not_(im.less("a", "b")))

    assert _apply_rule(conditions.push_negation_inward, testee) == im.less("a", "b")


def test_push_negation_inward_connectives():
    testee = im.not_(im.and_(im.less("a", "b"), im.or_("c", im.not_("d"))))
    expected = im.or_(im.greater_equal("a", "b"), im.and_(im.not_("c"), "d"))

    assert _apply_rule(conditions.push_negation_inward, testee) == expected


def test_push_negation_inward_keeps_other_negations():
    testee = im.not_(im.deref("m"))

    assert _apply_rule(conditions.push_negation_inward, testee) is testee


@pytest.mark.parametrize("op, flipped", [("greater", "less"), ("greater_equal", "less_equal")])
def test_orient_comparison(op, flipped):
    testee = im.call(op)("a", "b")

    assert _apply_rule(conditions.orient_comparison, testee) == im.call(flipped)("b", "a")


@pytest.mark.parametrize("op", ["less", "less_equal", "eq", "not_eq"])
def test_orient_comparison_keeps_canonical_operators(op):
    testee = im.call(op)("a", "b")

    assert _apply_rule(conditions.orient_comparison, testee) is testee


def test_if_branches_are_swapped_before_negation_is_pushed_inward():
    cond = im.or_(im.less("a", "b"), im.less_equal("c", "d"))

    assert conditions.canonicalize_conditions(im.if_(im.not_(cond), "x", "y")) == im.if_(
        cond, "y", "x"
    )


def test_if_branches_are_swapped_after_condition_changed():
    # only `b <= a` tells that the branches have to be swapped
    testee = im.if_(im.greater_equal("a", "b"), "x", "y")

    assert conditions.canonicalize_conditions(testee) == im.if_(im.less("a", "b"), "y", "x")


def test_all_scalar_rules():
    cond = im.or_(im.greater("a", "b"), im.less_equal("c", "d"))
    expected = im.if_(im.or_(im.less("b", "a"), im.less_equal("c", "d")), "y", "x")

    assert conditions.canonicalize_conditions(im.if_(im.not_(cond), "x", "y")) == expected
    assert conditions.canonicalize_conditions(im.if_(cond, "y", "x")) == expected


@pytest.mark.parametrize(
    "testee",
    [
        im.if_(im.not_(im.and_(im.greater_equal("a", "b"), im.not_(im.eq("c", "d")))), "x", "y"),
        _where(_negate("m"), "a", "b"),
        _where(_compare("greater_equal"), "a", "b"),
        im.let("m", _negate(_compare("less")))(_where("m", "a", "b")),
    ],
)
def test_second_application_returns_same_object(testee):
    once = conditions.canonicalize_conditions(testee)

    assert once != testee
    assert conditions.canonicalize_conditions(once) is once


def test_swap_mask_branches_negation():
    testee = _where(_negate("m"), "a", "b")

    assert _apply_rule(conditions.swap_mask_branches, testee) == _where("m", "b", "a")


def test_swap_mask_branches_comparison():
    rule = conditions.swap_mask_branches

    assert _apply_rule(rule, _where(_compare("not_eq"), "x", "y")) == _where(
        _compare("eq"), "y", "x"
    )
    less = im.as_fieldop(
        im.lambda_("__arg0", "__arg1")(im.less(im.deref("__arg1"), im.deref("__arg0")))
    )("a", "b")
    assert _apply_rule(rule, _where(_compare("less_equal"), "x", "y")) == _where(less, "y", "x")


def test_swap_mask_branches_in_stencil():
    # one branch is not just a `deref`, hence swapping the arguments is not sufficient
    def stencil(true_branch, false_branch):
        return im.as_fieldop(
            im.lambda_("c", "x", "y")(im.if_(im.deref("c"), true_branch, false_branch))
        )

    x, y = im.plus(im.deref("x"), 1), im.deref("y")
    testee = stencil(x, y)(_negate("m"), "a", "b")

    assert _apply_rule(conditions.swap_mask_branches, testee) == stencil(y, x)("m", "a", "b")


def test_swap_mask_branches_uses_positions_of_params():
    where = im.as_fieldop(
        im.lambda_("y", "unused", "c", "x")(im.if_(im.deref("c"), im.deref("x"), im.deref("y")))
    )
    testee = where("b", "u", _negate("m"), "a")

    assert _apply_rule(conditions.swap_mask_branches, testee) == where("a", "u", "m", "b")


def test_swap_mask_branches_needs_single_use_of_mask():
    testee = im.as_fieldop(
        im.lambda_("c", "x", "y")(
            im.if_(im.deref("c"), im.deref("x"), im.and_(im.deref("c"), im.deref("y")))
        )
    )(_negate("m"), "a", "b")

    assert conditions.canonicalize_conditions(testee) is testee


def test_swap_mask_branches_keeps_domain():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    where = im.op_as_fieldop("if_", domain)

    assert conditions.canonicalize_conditions(where(_negate("m"), "a", "b")) == where("m", "b", "a")


def test_swap_mask_branches_declines_on_mask_with_domain():
    domain = im.domain(common.GridType.CARTESIAN, {IDim: (0, 10)})
    testee = _where(im.op_as_fieldop("not_", domain)("m"), "a", "b")

    assert conditions.canonicalize_conditions(testee) is testee


def test_swap_mask_branches_keeps_other_masks():
    testee = _where(im.op_as_fieldop("deref")("m"), "a", "b")

    assert conditions.canonicalize_conditions(testee) is testee


def test_swap_mask_branches_of_typed_expr():
    def infer(node):
        return inference.infer(node, offset_provider_type={}, allow_undeclared_symbols=True)

    def param_types(node):
        return [param.type for param in node.fun.args[0].params]

    # the parameters of the stencil have different types
    expr = _where(
        _negate(im.ref("m", i_mask_type)), im.ref("s", float_type), im.ref("f", i_field_type)
    )
    typed_expr = infer(expr)

    canonicalized = conditions.canonicalize_conditions(typed_expr)
    stencil = canonicalized.fun.args[0]
    assert all(node.type is None for node in stencil.walk_values().if_isinstance(itir.Node))

    result = infer(canonicalized)
    expected = infer(
        _where(im.ref("m", i_mask_type), im.ref("f", i_field_type), im.ref("s", float_type))
    )
    assert result == expected
    assert result.type == typed_expr.type
    assert param_types(result) == param_types(expected) != param_types(typed_expr)


def test_push_negation_into_let_inlines_symbol():
    testee = im.let("cond", _negate("m"))(
        im.make_tuple(_where("cond", "a", "b"), _where("cond", "c", "d"))
    )
    expected = im.make_tuple(_where("m", "b", "a"), _where("m", "d", "c"))

    result = conditions.canonicalize_conditions(testee)
    assert result == expected
    refs = result.pre_walk_values().if_isinstance(itir.SymRef).filter(lambda n: n.id == "m")
    assert len({id(ref) for ref in refs}) == 2


def test_push_negation_into_let_keeps_other_binding():
    mask = im.op_as_fieldop("deref")("m")
    testee = im.let("cond", _negate(mask))(
        im.make_tuple(_where("cond", "a", "b"), _where("cond", "c", "d"))
    )
    expected = im.let("cond", mask)(
        im.make_tuple(_where("cond", "b", "a"), _where("cond", "d", "c"))
    )

    assert conditions.canonicalize_conditions(testee) == expected


def test_push_negation_into_let_of_typed_expr():
    def infer(node):
        return inference.infer(node, offset_provider_type={}, allow_undeclared_symbols=True)

    def types(node):
        return [n.type for n in node.pre_walk_values().if_isinstance(itir.Expr, itir.Sym)]

    m, a, b = im.ref("m", bool_type), im.ref("a", i_field_type), im.ref("b", i_field_type)
    # `not_(s)` is a field, but the scalar `s` is bound after the rewrite
    scalar = im.let("s", m)("s")
    typed_expr = infer(im.let("cond", _negate(scalar))(_where("cond", a, b)))
    expected = im.let("cond", scalar)(_where("cond", b, a))

    canonicalized = conditions.canonicalize_conditions(typed_expr)

    assert canonicalized == expected
    assert canonicalized.fun.params[0].type is None
    assert types(infer(canonicalized)) == types(infer(expected))


def test_push_negation_into_let_treats_each_param():
    mask = im.op_as_fieldop("deref")("m")
    testee = im.let(("m1", _negate("p")), ("x", "a"), ("m2", _negate(mask)))(
        im.make_tuple(_where("m1", "x", "b"), _where("m2", "x", "b"))
    )
    expected = im.let(("x", "a"), ("m2", mask))(
        im.make_tuple(_where("p", "b", "x"), _where("m2", "b", "x"))
    )

    assert conditions.canonicalize_conditions(testee) == expected


def test_push_negation_into_let_needs_every_use_to_be_a_mask():
    testee = im.let("cond", _negate("m"))(im.make_tuple(_where("cond", "a", "b"), "cond"))

    assert conditions.canonicalize_conditions(testee) is testee


def test_push_negation_into_let_declines_if_param_is_shadowed():
    testee = im.let("cond", _negate("m"))(
        im.as_fieldop(im.lambda_("cond")(im.deref("cond")))(_where("cond", "a", "b"))
    )

    assert conditions.canonicalize_conditions(testee) is testee


def test_push_negation_into_let_declines_if_all_uses_refer_to_inner_symbol():
    testee = im.let("cond", _negate("m"))(im.let("cond", "other")(_where("cond", "a", "b")))

    assert conditions.canonicalize_conditions(testee) is testee


def test_push_negation_into_let_declines_if_mask_is_captured_in_body():
    testee = im.let("k", _negate("m"))(
        im.let("m", "other")(im.make_tuple(_where("k", "m", "a"), _where("k", "b", "m")))
    )

    assert conditions.canonicalize_conditions(testee) is testee


def test_push_negation_into_let_declines_if_mask_is_captured_by_other_param():
    testee = im.let(("k", _negate("m")), ("m", "p"))(_where("k", "m", "a"))

    assert conditions.canonicalize_conditions(testee) is testee


def _canonicalized_in_prefix(
    body: str, *, tuple_result: bool, scalar_operands: bool, merge_lets: bool = False
) -> str:
    field = gtx.Field[[IDim], gtx.float64]
    operand = gtx.float64 if scalar_operands else field
    annotations = {
        "a": operand,
        "b": operand,
        "x": field,
        "y": field,
        "return": tuple[field, field] if tuple_result else field,
    }
    source = f"def testee(a: A, b: A, x: X, y: X) -> R:\n    {body}\n"
    foast_node = FieldOperatorParser.apply(
        source_utils.SourceDefinition(source), {"where": gtx.where}, annotations
    )
    operand_type = float_type if scalar_operands else i_field_type
    result_type = ts.TupleType(types=[i_field_type] * 2) if tuple_result else i_field_type
    program = itir.Program(
        id="testee_program",
        function_definitions=[FieldOperatorLowering.apply(foast_node)],
        params=[
            im.sym("a", operand_type),
            im.sym("b", operand_type),
            im.sym("x", i_field_type),
            im.sym("y", i_field_type),
            im.sym("out", result_type),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.call("testee")("a", "b", "x", "y"),
                domain=im.domain(common.GridType.CARTESIAN, {IDim: (0, 5)}),
                target=im.ref("out"),
            )
        ],
    )
    if merge_lets:
        program = merge_let.MergeLet().visit(program)
    program = pass_manager._shared_prefix(
        program,
        offset_provider={},
        symbolic_domain_sizes=None,
        uids=utils.IDGeneratorPool(),
        fold_constants=True,
    )
    # the frontend puts a hash of the mask into the name of its symbol
    names: dict[str, str] = {}
    return re.sub(
        r"__cond_\w+", lambda match: names.setdefault(match[0], f"cond{len(names)}"), str(program)
    )


_PYTHON_OPS = {
    "less": "<",
    "less_equal": "<=",
    "greater": ">",
    "greater_equal": ">=",
    "eq": "==",
    "not_eq": "!=",
}
_PYTHON_NEGATED_COMPARISONS = [
    (_PYTHON_OPS[op], _PYTHON_OPS[negated]) for op, negated in NEGATED_COMPARISONS
]


@pytest.mark.parametrize("scalar_operands", [False, True])
@pytest.mark.parametrize("tuple_result", [False, True])
@pytest.mark.parametrize("op, negated", _PYTHON_NEGATED_COMPARISONS)
def test_spellings_of_condition_agree(op, negated, tuple_result, scalar_operands):
    true, false = ("(x, y)", "(y, x)") if tuple_result else ("x", "y")
    if scalar_operands:
        spellings = [
            f"return {true} if not (a {op} b) else {false}",
            f"return {true} if a {negated} b else {false}",
            f"return {false} if a {op} b else {true}",
        ]
    else:
        spellings = [
            f"return where(~(a {op} b), {true}, {false})",
            f"return where(a {negated} b, {true}, {false})",
            f"return where(a {op} b, {false}, {true})",
        ]

    results = {
        _canonicalized_in_prefix(body, tuple_result=tuple_result, scalar_operands=scalar_operands)
        for body in spellings
    }
    assert len(results) == 1


@pytest.mark.parametrize("merge_lets", [False, True])
@pytest.mark.parametrize("op, negated", _PYTHON_NEGATED_COMPARISONS)
def test_spellings_of_two_masks_agree(op, negated, merge_lets):
    template = "t = {0}; u = {1}; return (t[0] * u[1], t[1] * u[0])"
    xy, yx = "(x, y), (y, x)", "(y, x), (x, y)"
    spellings = [
        template.format(f"where(~(a {op} b), {xy})", f"where(~(a {op} x), {xy})"),
        template.format(f"where(a {negated} b, {xy})", f"where(a {negated} x, {xy})"),
        template.format(f"where(a {op} b, {yx})", f"where(a {op} x, {yx})"),
    ]

    results = {
        _canonicalized_in_prefix(
            body, tuple_result=True, scalar_operands=False, merge_lets=merge_lets
        )
        for body in spellings
    }
    assert len(results) == 1
