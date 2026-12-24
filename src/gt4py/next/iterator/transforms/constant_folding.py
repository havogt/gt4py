# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any, Final

from gt4py.next.iterator import builtins, embedded, ir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    ir_makers as im,
    misc as ir_misc,
)
from gt4py.next.iterator.transforms import rewriting


_COMMUTATIVE_OPS = ("plus", "multiplies", "minimum", "maximum")


def canonicalize_op_funcall_symref_literal(node: ir.FunCall) -> ir.Expr | None:
    # `op(literal, symref|funcall)` -> `op(symref|funcall, literal)`
    # `op1(funcall, op2(...))` -> `op1(op2(...), funcall)` for `s[0] + (s[0] + 1)`
    if cpm.is_call_to(node, _COMMUTATIVE_OPS):
        a, b = node.args
        if (isinstance(a, ir.Literal) and not isinstance(b, ir.Literal)) or (
            not cpm.is_call_to(a, _COMMUTATIVE_OPS) and cpm.is_call_to(b, _COMMUTATIVE_OPS)
        ):
            return im.call(node.fun)(b, a)
    return None


def canonicalize_minus(node: ir.FunCall) -> ir.Expr | None:
    # `a - b` -> `a + (-b)`
    if cpm.is_call_to(node, "minus"):
        return im.plus(node.args[0], im.call("neg")(node.args[1]))
    return None


def canonicalize_min_max(node: ir.FunCall) -> ir.Expr | None:
    # `maximum(a, maximum(...))` -> `maximum(maximum(...), a)`
    if cpm.is_call_to(node, ("maximum", "minimum")):
        op = node.fun.id
        if cpm.is_call_to(node.args[1], op) and not cpm.is_call_to(node.args[0], op):
            return im.call(op)(node.args[1], node.args[0])
    return None


def fold_funcall_literal(node: ir.FunCall) -> ir.Expr | None:
    # `(a + 1) + 1` -> `a + (1 + 1)`
    if cpm.is_call_to(node, "plus"):
        if cpm.is_call_to(node.args[0], "plus") and isinstance(node.args[1], ir.Literal):
            (expr, lit1), lit2 = node.args[0].args, node.args[1]
            if isinstance(expr, (ir.SymRef, ir.FunCall)) and isinstance(lit1, ir.Literal):
                return im.plus(expr, im.plus(lit1, lit2))
    return None


def fold_min_max(node: ir.FunCall) -> ir.Expr | None:
    # `maximum(maximum(a, 1), a)` -> `maximum(a, 1)`
    # `maximum(maximum(a, 1), 1)` -> `maximum(a, 1)`
    if cpm.is_call_to(node, ("minimum", "maximum")):
        op = node.fun.id
        if cpm.is_call_to(node.args[0], op):
            fun_call, arg1 = node.args
            if arg1 in fun_call.args:  # type: ignore[attr-defined] # assured by if above
                return fun_call
    return None


def fold_min_max_plus(node: ir.FunCall) -> ir.Expr | None:
    if isinstance(node.fun, ir.SymRef) and cpm.is_call_to(node, ("minimum", "maximum")):
        arg0, arg1 = node.args
        # `maximum(a + 1, a)` -> `a + maximum(1, 0)`
        if cpm.is_call_to(arg0, "plus"):
            if arg0.args[0] == arg1:
                return im.plus(arg0.args[0], im.call(node.fun.id)(arg0.args[1], 0))
        # `maximum(a + 1, a + (-1))` -> `a + maximum(1, -1)`
        if cpm.is_call_to(arg0, "plus") and cpm.is_call_to(arg1, "plus"):
            if arg0.args[0] == arg1.args[0]:
                return im.plus(
                    arg0.args[0],
                    im.call(node.fun.id)(arg0.args[1], arg1.args[1]),
                )

    return None


def fold_neutral_op(node: ir.FunCall) -> ir.Expr | None:
    # `a + 0` -> `a`, `a * 1` -> `a`
    if (
        cpm.is_call_to(node, "plus")
        and isinstance(node.args[1], ir.Literal)
        and node.args[1].value.isdigit()
        and int(node.args[1].value) == 0
    ) or (
        cpm.is_call_to(node, "multiplies")
        and isinstance(node.args[1], ir.Literal)
        and node.args[1].value.isdigit()
        and int(node.args[1].value) == 1
    ):
        return node.args[0]
    return None


def fold_arithmetic_builtins(node: ir.FunCall) -> ir.Expr | None:
    # `1 + 1` -> `2`
    if (
        isinstance(node.fun, ir.SymRef)
        and len(node.args) > 0
        and all(isinstance(arg, ir.Literal) for arg in node.args)
    ):
        try:
            if node.fun.id in builtins.ARITHMETIC_BUILTINS:
                fun = getattr(embedded, str(node.fun.id))
                arg_values = [
                    ir_misc.value_from_literal(arg)  # type: ignore[arg-type] # arg type already established in if condition
                    for arg in node.args
                ]
                return im.literal_from_value(fun(*arg_values))
        except ValueError:
            pass  # happens for inf and neginf
    return None


def fold_min_max_literals(node: ir.FunCall) -> ir.Expr | None:
    # `minimum(a, a)` -> `a`
    if cpm.is_call_to(node, ("minimum", "maximum")):
        if node.args[0] == node.args[1]:
            return node.args[0]
    return None


def fold_if(node: ir.FunCall) -> ir.Expr | None:
    # `if_(True, true_branch, false_branch)` -> `true_branch`
    if cpm.is_call_to(node, "if_") and isinstance(node.args[0], ir.Literal):
        if node.args[0].value == "True":
            return node.args[1]
        else:
            assert node.args[0].value == "False"
            return node.args[2]
    return None


def fold_infinity_arithmetic(node: ir.FunCall) -> ir.Expr | None:
    if cpm.is_call_to(node, "plus"):
        # `a + +/-inf` -> `+/-inf`
        a, b = node.args
        assert not (isinstance(a, ir.InfinityLiteral) and isinstance(b, ir.InfinityLiteral))
        for arg in a, b:
            if isinstance(arg, ir.InfinityLiteral):
                return arg

    if cpm.is_call_to(node, "minimum"):
        if ir.InfinityLiteral.NEGATIVE in node.args:
            # `minimum(-inf, a)` -> `-inf`
            return ir.InfinityLiteral.NEGATIVE
        if ir.InfinityLiteral.POSITIVE in node.args:
            # `minimum(inf, a)` -> `a`
            a, b = node.args
            return b if a == ir.InfinityLiteral.POSITIVE else a

    if cpm.is_call_to(node, "maximum"):
        if ir.InfinityLiteral.POSITIVE in node.args:
            # `maximum(inf, a)` -> `inf`
            return ir.InfinityLiteral.POSITIVE
        if ir.InfinityLiteral.NEGATIVE in node.args:
            # `maximum(-inf, a)` -> `a`
            a, b = node.args
            return b if a == ir.InfinityLiteral.NEGATIVE else a

    if cpm.is_call_to(node, ("less", "less_equal")):
        a, b = node.args
        # we don't handle `inf < inf` or `-inf < -inf`.args
        assert a != b or not isinstance(a, ir.InfinityLiteral)

        # `-inf < v` -> `True`
        # `v < inf` -> `True`
        if a == ir.InfinityLiteral.NEGATIVE or b == ir.InfinityLiteral.POSITIVE:
            return im.literal_from_value(True)
        # `inf < v` -> `False`
        # `v < -inf ` -> `False`
        if a == ir.InfinityLiteral.POSITIVE or b == ir.InfinityLiteral.NEGATIVE:
            return im.literal_from_value(False)

    if cpm.is_call_to(node, ("greater", "greater_equal")):
        a, b = node.args
        # we don't handle `inf > inf` or `-inf > -inf`.args
        assert a != b or not isinstance(a, ir.InfinityLiteral)

        # `inf > v` -> `True`
        # `v > -inf ` -> `True`
        if a == ir.InfinityLiteral.POSITIVE or b == ir.InfinityLiteral.NEGATIVE:
            return im.literal_from_value(True)
        # `-inf > v` -> `False`
        # `v > inf` -> `False`
        if a == ir.InfinityLiteral.NEGATIVE or b == ir.InfinityLiteral.POSITIVE:
            return im.literal_from_value(False)

    return None


def undo_canonicalize_minus(node: ir.FunCall) -> ir.Expr | None:
    # `a + (-b)` -> `a - b` , `-a + b` -> `b - a`, `-a + (-b)` -> `-a - b`
    if cpm.is_call_to(node, "plus"):
        a, b = node.args
        if cpm.is_call_to(b, "neg"):
            return im.minus(a, b.args[0])
        if isinstance(b, ir.Literal) and (val := ir_misc.value_from_literal(b)) < 0:
            return im.minus(a, -val)  # type: ignore[operator] # if val would represent an unsigend int, `-` is not supported, but error would be somewhere else
        if cpm.is_call_to(a, "neg"):
            return im.minus(b, a.args[0])
        if isinstance(a, ir.Literal) and (val := ir_misc.value_from_literal(a)) < 0:
            return im.minus(b, -val)  # type: ignore[operator] # if val would represent an unsigend int, `-` is not supported, but error would be somewhere else
    return None


#: The first matching rule is applied, hence the order matters.
RULES: Final[tuple[rewriting.Rule, ...]] = (
    # `1 + a` -> `a + 1`, prerequisite for `fold_funcall_literal`, `fold_neutral_op`
    # `1 + f(...)` -> `f(...) + 1`, prerequisite for `fold_funcall_literal`, `fold_neutral_op`
    # `f(...) + (expr1 + expr2)` -> `(expr1 + expr2) + f(...)`, for `s[0] + (s[0] + 1)`, prerequisite for `fold_min_max_plus`
    canonicalize_op_funcall_symref_literal,
    # `a - b` -> `a + (-b)`, prerequisite for `fold_min_max_plus`
    canonicalize_minus,
    # `maximum(a, maximum(...))` -> `maximum(maximum(...), a)`, prerequisite for `fold_min_max`
    canonicalize_min_max,
    # `(a + 1) + 1` -> `a + (1 + 1)`
    fold_funcall_literal,
    # `maximum(maximum(a, 1), a)` -> `maximum(a, 1)`
    # `maximum(maximum(a, 1), 1)` -> `maximum(a, 1)`
    fold_min_max,
    # `maximum(a + 1, a)` -> `a + maximum(1, 0)`
    # `maximum(a + 1, a + (-1))` -> `a + maximum(1, -1)`
    fold_min_max_plus,
    # `a + 0` -> `a`, `a * 1` -> `a`
    fold_neutral_op,
    # `1 + 1` -> `2`
    fold_arithmetic_builtins,
    # `minimum(a, a)` -> `a`
    fold_min_max_literals,
    # `if_(True, true_branch, false_branch)` -> `true_branch`
    fold_if,
    # `a + inf` -> `inf`, `minimum(inf, a)` -> `a`, `a < inf` -> `True`
    fold_infinity_arithmetic,
)


class ConstantFolding(rewriting.UnchangedNodeTranslator):
    def __init__(self) -> None:
        self._fold = rewriting.Walk(RULES)
        # `canonicalize_minus` would undo this rule, hence the separate walk.
        self._undo_canonicalize_minus = rewriting.Walk([undo_canonicalize_minus])

    @classmethod
    def apply(cls, node: ir.Node) -> ir.Node:
        """
        Fold constant expressions.

        The input is not modified, but the result can share nodes with it. An expression to which
        the result is equal, including domains, is returned as is and keeps its types. Otherwise,
        each `minus` in it is rebuilt and loses its type.
        """
        return cls().visit(node)

    def visit_Expr(self, node: ir.Expr) -> ir.Expr:
        result = self._undo_canonicalize_minus.visit(self._fold.visit(node))
        return node if _is_equivalent(node, result) else result


def _is_equivalent(a: Any, b: Any) -> bool:
    """Compare including the types and domains, which `==` ignores. Types missing in `b` are equal."""
    if a is b:
        return True
    if isinstance(a, ir.Node):
        return (
            type(a) is type(b)
            and _domain(a) == _domain(b)
            and all(
                name == "location"
                or (name == "type" and child_b is None)
                or _is_equivalent(child_a, child_b)
                for (name, child_a), (_, child_b) in zip(
                    a.iter_children_items(), b.iter_children_items()
                )
            )
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(_is_equivalent(child_a, child_b) for child_a, child_b in zip(a, b))
        )
    return a == b


def _domain(node: ir.Node) -> Any:
    # accessing `node.annex` would create it
    return getattr(getattr(node, "__node_annex__", None), "domain", None)
