# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Rules that give different spellings of a condition the same form.

In the canonical form comparisons are `less`, `less_equal`, `eq` or `not_eq`, a negation is only
applied to expressions that are neither a comparison nor a logical connective nor a negation, and
the condition of an `if_` is not a negation, `less_equal` or `not_eq`. The latter also holds for a
mask, i.e. a condition that is computed by an `as_fieldop` of its own and read by the `if_` of
another one.

The order of the operands of `eq`, `not_eq`, `and_` and `or_` is preserved.

Comparisons are assumed to be total: `not (a < b)` becomes `b <= a`, which has a different value if
`a` or `b` is NaN.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Final

from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import rewriting


_NEGATED_COMPARISON: Final = {
    "less": "greater_equal",
    "less_equal": "greater",
    "greater": "less_equal",
    "greater_equal": "less",
    "eq": "not_eq",
    "not_eq": "eq",
}
_FLIPPED_COMPARISON: Final = {"greater": "less", "greater_equal": "less_equal"}
_DUAL_CONNECTIVE: Final = {"and_": "or_", "or_": "and_"}


def swap_if_branches(node: itir.FunCall) -> itir.Expr | None:
    # `if_(not_(c), a, b)` -> `if_(c, b, a)`
    # `if_(x <= y, a, b)` -> `if_(y < x, b, a)`, `if_(x != y, a, b)` -> `if_(x == y, b, a)`
    if cpm.is_call_to(node, "if_"):
        cond, true_branch, false_branch = node.args
        if (opposite := _opposite_condition(cond)) is not None:
            return im.if_(opposite, false_branch, true_branch)
    return None


def push_negation_inward(node: itir.FunCall) -> itir.Expr | None:
    # `not_(not_(a))` -> `a`
    # `not_(a < b)` -> `a >= b`
    # `not_(and_(a, b))` -> `or_(not_(a), not_(b))`
    if cpm.is_call_to(node, "not_"):
        (arg,) = node.args
        if cpm.is_call_to(arg, "not_"):
            return arg.args[0]
        if cpm.is_call_to(arg, _NEGATED_COMPARISON):
            return im.call(_NEGATED_COMPARISON[arg.fun.id])(*arg.args)
        if cpm.is_call_to(arg, _DUAL_CONNECTIVE):
            return im.call(_DUAL_CONNECTIVE[arg.fun.id])(*(im.not_(a) for a in arg.args))
    return None


def orient_comparison(node: itir.FunCall) -> itir.Expr | None:
    # `a > b` -> `b < a`, `a >= b` -> `b <= a`
    if cpm.is_call_to(node, _FLIPPED_COMPARISON):
        a, b = node.args
        return im.call(_FLIPPED_COMPARISON[node.fun.id])(b, a)
    return None


def swap_mask_branches(node: itir.FunCall) -> itir.Expr | None:
    # `where(not_(m), a, b)` -> `where(m, b, a)`
    # `where(x <= y, a, b)` -> `where(y < x, b, a)`, `where(x != y, a, b)` -> `where(x == y, b, a)`
    if (mask_index := _mask_index(node)) is None:
        return None
    if (opposite := _opposite_mask(node.args[mask_index])) is None:
        return None
    args = [*node.args]
    args[mask_index] = opposite

    as_fieldop: itir.FunCall = node.fun  # type: ignore[assignment]  # assured by `_mask_index`
    stencil: itir.Lambda = as_fieldop.args[0]  # type: ignore[assignment]  # assured by `_mask_index`
    # The nodes that depend on the type of an argument are created anew, since the arguments change.
    params = [str(param.id) for param in stencil.params]
    cond = im.deref(params[mask_index])
    _, true_branch, false_branch = stencil.expr.args  # type: ignore[attr-defined]  # assured by `_mask_index`
    true_index = _index_of_param_used_once(stencil, true_branch)
    false_index = _index_of_param_used_once(stencil, false_branch)
    if true_index is not None and false_index is not None:
        # Swapping the arguments preserves the stencil, such that it is equal for all spellings.
        args[true_index], args[false_index] = args[false_index], args[true_index]
        new_expr = im.if_(cond, im.deref(params[true_index]), im.deref(params[false_index]))
    else:
        new_expr = im.if_(cond, false_branch, true_branch)
    return im.as_fieldop(im.lambda_(*params)(new_expr), *as_fieldop.args[1:])(*args)


def push_negation_into_let(node: itir.FunCall) -> itir.Expr | None:
    # `let k = not_(m) in {where(k, a, b), where(k, c, d)}`
    #  -> `{where(not_(m), a, b), where(not_(m), c, d)}` if `m` is a symbol
    #  -> `let k = m in {where(not_(k), a, b), where(not_(k), c, d)}` otherwise
    # and equivalently for `less_equal` and `not_eq`
    if not cpm.is_let(node):
        return None
    params, body = node.fun.params, node.fun.expr
    for i, (param, arg) in enumerate(zip(params, node.args, strict=True)):
        if (opposite := _opposite_mask(arg)) is None:
            continue
        bound_in_body = {
            p.id for fun in body.pre_walk_values().if_isinstance(itir.Lambda) for p in fun.params
        }
        if param.id in bound_in_body or not _is_only_used_as_mask(body, param.id):
            continue
        other_params, other_args = params[:i] + params[i + 1 :], node.args[:i] + node.args[i + 1 :]
        if not isinstance(opposite, itir.SymRef):
            new_body = _NegateSymbol(param.id, param.id).visit(body)
            # A new symbol, since the type can change.
            new_params = [*params[:i], im.sym(param.id), *params[i + 1 :]]
            return im.let(*zip(new_params, [*node.args[:i], opposite, *node.args[i + 1 :]]))(
                new_body
            )
        if opposite.id in bound_in_body or any(opposite.id == p.id for p in other_params):
            continue
        new_body = _NegateSymbol(param.id, opposite.id).visit(body)
        return im.let(*zip(other_params, other_args))(new_body) if other_params else new_body
    return None


def _opposite_condition(cond: itir.Expr) -> itir.Expr | None:
    """Return the negation of `cond` if that is the canonical one of the two."""
    if cpm.is_call_to(cond, "not_"):
        return cond.args[0]
    if cpm.is_call_to(cond, "less_equal"):
        a, b = cond.args
        return im.less(b, a)
    if cpm.is_call_to(cond, "not_eq"):
        return im.eq(*cond.args)
    return None


def _opposite_mask(mask: itir.Expr) -> itir.Expr | None:
    """Like `_opposite_condition` for a condition computed by an `as_fieldop` without domain."""
    if not cpm.is_applied_as_fieldop(mask) or len(mask.fun.args) != 1:
        return None
    (stencil,) = mask.fun.args
    if not isinstance(stencil, itir.Lambda):
        return None
    if (opposite := _opposite_condition(stencil.expr)) is None:
        return None
    if len(stencil.params) == 1 and _is_deref_of(opposite, stencil.params[0].id):
        return mask.args[0]
    return im.as_fieldop(im.lambda_(*(str(p.id) for p in stencil.params))(opposite))(*mask.args)


def _mask_index(node: itir.Expr) -> int | None:
    """
    Return the position of the argument that is only read as the condition of the `if_` in
    `as_fieldop(λ(..., c, ...) → if_(deref(c), ..., ...))(...)`.
    """
    if not cpm.is_applied_as_fieldop(node):
        return None
    stencil = node.fun.args[0]
    if not isinstance(stencil, itir.Lambda) or not cpm.is_call_to(stencil.expr, "if_"):
        return None
    return _index_of_param_used_once(stencil, stencil.expr.args[0])


def _index_of_param_used_once(stencil: itir.Lambda, expr: itir.Expr) -> int | None:
    """Return the position of the parameter `p` if `expr` is `deref(p)` and its only use."""
    for i, param in enumerate(stencil.params):
        if _is_deref_of(expr, param.id):
            return i if _count_refs(stencil.expr, param.id) == 1 else None
    return None


def _is_deref_of(expr: itir.Expr, name: str) -> bool:
    return cpm.is_call_to(expr, "deref") and cpm.is_ref_to(expr.args[0], name)


def _count_refs(node: itir.Node, name: str) -> int:
    return sum(ref.id == name for ref in node.pre_walk_values().if_isinstance(itir.SymRef))


def _is_only_used_as_mask(node: itir.Expr, name: str) -> bool:
    mask_uses = sum(
        cpm.is_ref_to(call.args[mask_index], name)
        for call in node.pre_walk_values().if_isinstance(itir.FunCall)
        if (mask_index := _mask_index(call)) is not None
    )
    return mask_uses > 0 and mask_uses == _count_refs(node, name)


@dataclasses.dataclass(frozen=True)
class _NegateSymbol(rewriting.UnchangedNodeTranslator):
    """Replace each reference to `name` by the elementwise negation of `new_name`."""

    PRESERVED_ANNEX_ATTRS = ("domain",)

    name: str
    new_name: str

    def visit_SymRef(self, node: itir.SymRef, **kwargs: Any) -> itir.Expr:
        return im.op_as_fieldop("not_")(self.new_name) if node.id == self.name else node


RULES: Final[tuple[rewriting.Rule, ...]] = (
    push_negation_inward,
    orient_comparison,
    swap_mask_branches,
    push_negation_into_let,
)

#: Applied before the condition itself is rewritten, since `push_negation_inward` would remove the
#: negation without swapping the branches.
BEFORE_CHILDREN: Final[tuple[rewriting.Rule, ...]] = (swap_if_branches,)


def canonicalize_conditions(program: itir.Program) -> itir.Program:
    """
    Give different spellings of a condition the same form, see the module docstring.

    The input is not modified, but the result can share nodes with it.
    """
    return rewriting.Walk(RULES, before_children=BEFORE_CHILDREN).visit(program)
