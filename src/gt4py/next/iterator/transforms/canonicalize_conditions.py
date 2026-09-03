# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
import enum
import functools
import operator
from typing import Optional

from gt4py import eve
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import fixed_point_transformation


#: `not_(cmp(a, b))` -> `_NEGATED_COMPARISON[cmp](a, b)`
_NEGATED_COMPARISON = {
    "less": "greater_equal",
    "less_equal": "greater",
    "greater": "less_equal",
    "greater_equal": "less",
    "eq": "not_eq",
    "not_eq": "eq",
}

#: `cmp(a, b)` -> `_FLIPPED_COMPARISON[cmp](b, a)`
_FLIPPED_COMPARISON = {"greater": "less", "greater_equal": "less_equal"}

_DUAL_CONNECTIVE = {"and_": "or_", "or_": "and_"}


def _uses(node: itir.Node, name: str) -> int:
    return sum(1 for ref in node.pre_walk_values().if_isinstance(itir.SymRef) if ref.id == name)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CanonicalizeConditions(
    fixed_point_transformation.CombinedFixedPointTransform, eve.PreserveLocationVisitor
):
    """
    Bring boolean conditions into canonical form.

    A canonical condition has no `not_` at the head of an `if_` condition, no `not_` other than
    directly on an atom that is neither a comparison nor a logical connective, and no `greater`
    or `greater_equal`.
    """

    PRESERVED_ANNEX_ATTRS = (
        "type",
        "domain",
    )

    class Transformation(enum.Flag):
        # `if_(not_(c), a, b)` -> `if_(c, b, a)`
        IF_NOT_SWAP = enum.auto()

        # `not_(a < b)` -> `a >= b`, `not_(and_(a, b))` -> `or_(not_(a), not_(b))`,
        # `not_(not_(a))` -> `a`
        NEGATION_NORMAL_FORM = enum.auto()

        # `a > b` -> `b < a`, `a >= b` -> `b <= a`
        COMPARISON_ORIENTATION = enum.auto()

        # `(⇑(λ(c, x, y) → if ·c then a else b))(·(⇑(λ(q) → ¬·q))(m), s, t)`
        # -> `(⇑(λ(c, x, y) → if ·c then b else a))(m, s, t)`
        FIELD_IF_NOT_SWAP = enum.auto()

        @classmethod
        def all(cls) -> CanonicalizeConditions.Transformation:
            return functools.reduce(operator.or_, cls.__members__.values())

    enabled_transformations: Transformation = Transformation.all()  # noqa: RUF009 [function-call-in-dataclass-default-argument]

    @classmethod
    def apply(
        cls, node: itir.Node, enabled_transformations: Optional[Transformation] = None
    ) -> itir.Node:
        enabled_transformations = enabled_transformations or cls.Transformation.all()
        return cls(enabled_transformations=enabled_transformations).visit(node)

    def visit_FunCall(self, node: itir.FunCall, **kwargs) -> itir.Node:
        # `IF_NOT_SWAP` is applied before the condition is visited, as `NEGATION_NORMAL_FORM`
        # would otherwise have eliminated the `not_` at its head already.
        if self.enabled_transformations & self.Transformation.IF_NOT_SWAP:
            while (swapped := self.transform_if_not_swap(node, **kwargs)) is not None:
                node = swapped  # type: ignore[assignment]  # always an `itir.FunCall`
        return self.generic_visit(node, **kwargs)

    def transform_if_not_swap(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "if_"):
            return None
        cond, true_branch, false_branch = node.args
        if not cpm.is_call_to(cond, "not_"):
            return None
        return im.if_(cond.args[0], false_branch, true_branch)

    def transform_negation_normal_form(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "not_"):
            return None
        (arg,) = node.args
        if cpm.is_call_to(arg, "not_"):
            return arg.args[0]
        if cpm.is_call_to(arg, tuple(_NEGATED_COMPARISON)):
            return im.call(_NEGATED_COMPARISON[arg.fun.id])(*arg.args)
        if cpm.is_call_to(arg, tuple(_DUAL_CONNECTIVE)):
            # the negations are pushed in here, not left for a later pass, so that the result
            # is in negation normal form in place
            return im.call(_DUAL_CONNECTIVE[arg.fun.id])(
                *(self.fp_transform(im.not_(operand)) for operand in arg.args)
            )
        return None

    def transform_comparison_orientation(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, tuple(_FLIPPED_COMPARISON)):
            return None
        return im.call(_FLIPPED_COMPARISON[node.fun.id])(*reversed(node.args))

    def transform_field_if_not_swap(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        # The frontend lowers `where(~m, a, b)` with the negation in a field operation of its
        # own, so the value-level `IF_NOT_SWAP` never sees a `not_` at the condition: the
        # condition is a plain deref of a parameter and the negation is one level out. The two
        # meet only after `fuse_as_fieldop`, which is past the point this pass runs at.
        if not cpm.is_applied_as_fieldop(node):
            return None
        stencil = node.fun.args[0]
        if not isinstance(stencil, itir.Lambda) or not cpm.is_call_to(stencil.expr, "if_"):
            return None
        cond, true_branch, false_branch = stencil.expr.args
        if not cpm.is_call_to(cond, "deref"):
            return None
        (cond_arg,) = cond.args
        if not isinstance(cond_arg, itir.SymRef):
            return None
        params = [str(param.id) for param in stencil.params]
        if str(cond_arg.id) not in params:
            return None
        index = params.index(str(cond_arg.id))
        # the parameter's value changes, so any other use of it would change meaning
        if _uses(stencil, cond_arg.id) != 1:
            return None
        negation = node.args[index]
        if not cpm.is_applied_as_fieldop(negation) or len(negation.args) != 1:
            return None
        # a domain on the negation would be dropped with it
        if len(negation.fun.args) != 1:
            return None
        neg_stencil = negation.fun.args[0]
        if (
            not isinstance(neg_stencil, itir.Lambda)
            or len(neg_stencil.params) != 1
            or not cpm.is_call_to(neg_stencil.expr, "not_")
        ):
            return None
        (negated,) = neg_stencil.expr.args
        if not cpm.is_call_to(negated, "deref") or not cpm.is_ref_to(
            negated.args[0], neg_stencil.params[0].id
        ):
            return None
        new_args = list(node.args)
        new_args[index] = negation.args[0]
        # `where` always lowers to the same three-parameter stencil, so the branches are plain
        # derefs and the swap belongs in the arguments; putting it in the body instead would
        # leave the two spellings of one mask at two different terms.
        branch_params = [
            str(branch.args[0].id)
            if cpm.is_call_to(branch, "deref") and isinstance(branch.args[0], itir.SymRef)
            else None
            for branch in (true_branch, false_branch)
        ]
        if (
            None not in branch_params
            and branch_params[0] != branch_params[1]
            and all(param in params for param in branch_params)
            and all(_uses(stencil, param) == 1 for param in branch_params if param)
        ):
            i, j = (params.index(param) for param in branch_params if param)
            new_args[i], new_args[j] = new_args[j], new_args[i]
            return im.as_fieldop(stencil, *node.fun.args[1:])(*new_args)
        new_stencil = im.lambda_(*stencil.params)(im.if_(cond, false_branch, true_branch))
        return im.as_fieldop(new_stencil, *node.fun.args[1:])(*new_args)


canonicalize_conditions = CanonicalizeConditions.apply
