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
import math
import operator
from typing import Optional

from gt4py.eve import PreserveLocationVisitor
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.ir_utils.domain_utils import SymbolicDomain
from gt4py.next.iterator.transforms import fixed_point_transformation


_DOMAIN_BUILTINS = ("cartesian_domain", "unstructured_domain")


def _range_complement(
    range_: domain_utils.SymbolicRange,
) -> tuple[domain_utils.SymbolicRange, domain_utils.SymbolicRange]:
    # `[a, b[` -> `[-inf, a[` ∪ `[b, inf[`  # noqa: RUF003
    assert not any(isinstance(b, itir.InfinityLiteral) for b in [range_.start, range_.stop])
    return (
        domain_utils.SymbolicRange(itir.InfinityLiteral.NEGATIVE, range_.start),
        domain_utils.SymbolicRange(range_.stop, itir.InfinityLiteral.POSITIVE),
    )


def _as_simple_domain(
    expr: itir.Expr,
) -> Optional[tuple[common.GridType, common.Dimension, domain_utils.SymbolicRange]]:
    """Return the grid type, dimension and range of a domain expression with a single range."""
    if not cpm.is_call_to(expr, _DOMAIN_BUILTINS):
        return None
    domain = SymbolicDomain.from_expr(expr)
    if len(domain.ranges) != 1:
        return None
    dim, range_ = next(iter(domain.ranges.items()))
    return domain.grid_type, dim, range_


def _bound_value(bound: itir.Expr) -> Optional[float]:
    if bound == itir.InfinityLiteral.NEGATIVE:
        return -math.inf
    if bound == itir.InfinityLiteral.POSITIVE:
        return math.inf
    if isinstance(bound, itir.Literal):
        try:
            return float(int(bound.value))
        except ValueError:
            return None
    return None


def _bound_le(a: itir.Expr, b: itir.Expr) -> Optional[bool]:
    if a == itir.InfinityLiteral.NEGATIVE or b == itir.InfinityLiteral.POSITIVE:
        return True
    if a == itir.InfinityLiteral.POSITIVE or b == itir.InfinityLiteral.NEGATIVE:
        return False
    if a == b:
        return True
    a_value, b_value = _bound_value(a), _bound_value(b)
    if a_value is None or b_value is None:
        return None
    return a_value <= b_value


#: (dimension kind, dimension name, bound after `UNBOUNDED_BELOW`, remaining bound)
_DomainSortKey = tuple[str, str, float, float]


def _domain_sort_key(expr: itir.Expr) -> Optional[_DomainSortKey]:
    simple = _as_simple_domain(expr)
    if simple is None:
        return None
    _, dim, range_ = simple
    start, stop = _bound_value(range_.start), _bound_value(range_.stop)
    if start is None or stop is None:
        return None
    # `[b, inf[` is keyed on `b`, the bound of the `[-inf, b[` that `UNBOUNDED_BELOW` turns it
    # into: the sort has to agree with the orientation flip that follows it, or the chain the
    # split emits is descending and left-nested where the canonical chain is the other way.
    key_bound, other_bound = (stop, start) if start == -math.inf else (start, stop)
    return (dim.kind.value, dim.value, key_bound, other_bound)


def _flatten(node: itir.Expr, op: str) -> list[itir.Expr]:
    if cpm.is_call_to(node, op):
        return [operand for arg in node.args for operand in _flatten(arg, op)]
    return [node]


def _nest_relation(a: itir.Expr, b: itir.Expr) -> Optional[str]:
    """Return `"subset"` if `a ⊆ b`, `"disjoint"` if `a ∩ b = ∅`, `None` if undecidable."""
    simple_a, simple_b = _as_simple_domain(a), _as_simple_domain(b)
    if simple_a is None or simple_b is None:
        return None
    (_, dim_a, range_a), (_, dim_b, range_b) = simple_a, simple_b
    if dim_a != dim_b:
        return None
    if _bound_le(range_b.start, range_a.start) and _bound_le(range_a.stop, range_b.stop):
        return "subset"
    if _bound_le(range_a.stop, range_b.start) or _bound_le(range_b.stop, range_a.start):
        return "disjoint"
    return None


@dataclasses.dataclass(frozen=True, kw_only=True)
class CanonicalizeDomainArgument(
    PreserveLocationVisitor, fixed_point_transformation.CombinedFixedPointTransform
):
    """
    Transform `concat_where` expressions into their canonical form.

    The canonical form of a `concat_where(domain, tb, fb)` expression is an expression where
    `domain` is a simple domain expression, i.e. no union or intersection, which is unbounded
    below, e.g. something like [-inf, 1], but not [1, inf], [1, 2] or d1 | d2.  This choice of a
    canonical form ensures that the domain inference can infer a contiguous domain for `tb` and
    `fb` as the one-sided domain simply splits the contiguous domain on which the entire
    expression is accessed into two contiguous parts. Or more
    formally expressed:

    The domain `tb` is inferred by intersecting the domain of the entire `concat_where` expression
    with the domain argument. Intersection with a single bounded domain arg preserves the domain
    contiguity. The domain of `fb` is inferred by intersection of the entire domain with the
    complement of the domain argument. The complement of a single sided domain is another single
    sided domain, so then following the same argument as before the domain of `fb` is contiguous.
    To make this more concrete consider the `concat_where` expr is accessed on the domain [a, b]
    and its domain argument is [-inf, c] then the domain of `tb` is inferred to be [a, min(b, c)]
    and the domain of `fb` is [min(b, c), b].

    Description of the transformation:

    If the expression is not simple, but a union or intersection, e.g., [1, 2] | [3, 4], then this
    transformation first expands into a nested `concat_where` of simple domain expressions.
    In our example `concat_where([1, 2] | [3, 4], tb, fv)` is rewritten to
    `concat_where([1, 2], tb, concat_where([3, 4], tb, fb))`.
    If the expression is simple and bounded on both sides e.g. something like
    `concat_where([1, 2], tb, fb)` then the expression is rewritten into a union of simple
    domain expressions which are bounded on one side and unbounded in the other, namely
    `concat_where([-inf, 1] | [2, inf], fb, tb)`. A domain that is unbounded above is flipped
    into its complement, swapping the branches. Before a union or intersection is expanded its
    operands are sorted, so that the emitted chain is sorted. All transformations are applied
    until a fixed point is reached.
    """

    class Transformation(enum.Flag):
        # `[3, inf[ & [-inf, 1[` -> `[-inf, 1[ & [3, inf[`
        SORT_DOMAIN_OPERANDS = enum.auto()

        # `concat_where(d1 & d2, a, b)` -> `concat_where(d1, concat_where(d2, a, b), b)`
        SPLIT_AND = enum.auto()

        # `concat_where(d1 | d2, a, b)` -> `concat_where(d1, a, concat_where(d2, a, b))`
        SPLIT_OR = enum.auto()

        # `concat_where([1, 2[, a, b)` -> `concat_where([-inf, 1[ | [2, inf[, b, a)`
        COMPLEMENT_FINITE_RANGE = enum.auto()

        # `concat_where([1, inf[, a, b)` -> `concat_where([-inf, 1[, b, a)`
        UNBOUNDED_BELOW = enum.auto()

        # `concat_where(q, concat_where(p, a, b), c)` -> `concat_where(q, a, c)` for `q ⊆ p`
        PRUNE_CONTAINED_NEST = enum.auto()

        @classmethod
        def all(cls) -> CanonicalizeDomainArgument.Transformation:
            return functools.reduce(operator.or_, cls.__members__.values())

    enabled_transformations: Transformation = Transformation.all()  # noqa: RUF009 [function-call-in-dataclass-default-argument]

    @classmethod
    def apply(cls, node: itir.Node, enabled_transformations: Optional[Transformation] = None):
        enabled_transformations = enabled_transformations or cls.Transformation.all()
        return cls(enabled_transformations=enabled_transformations).visit(node)

    def transform_sort_domain_operands(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, ("and_", "or_")):
            return None
        op = node.fun.id
        keyed: list[tuple[_DomainSortKey, itir.Expr]] = []
        for operand in _flatten(node, op):
            key = _domain_sort_key(operand)
            if key is None:
                return None
            keyed.append((key, operand))
        sorted_operands = [operand for _, operand in sorted(keyed, key=lambda p: p[0])]
        new_node: itir.Expr = sorted_operands[-1]
        for operand in reversed(sorted_operands[:-1]):
            new_node = im.call(op)(operand, new_node)
        return new_node if new_node != node else None

    def transform_split_and(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "concat_where"):
            return None
        cond_expr, field_a, field_b = node.args
        if not cpm.is_call_to(cond_expr, "and_"):
            return None
        conds = cond_expr.args
        return im.let(("__cwcda_field_a", field_a), ("__cwcda_field_b", field_b))(
            self.fp_transform(
                im.concat_where(
                    conds[0],
                    self.fp_transform(
                        im.concat_where(conds[1], "__cwcda_field_a", "__cwcda_field_b")
                    ),
                    "__cwcda_field_b",
                )
            )
        )

    def transform_split_or(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "concat_where"):
            return None
        cond_expr, field_a, field_b = node.args
        if not cpm.is_call_to(cond_expr, "or_"):
            return None
        conds = cond_expr.args
        return im.let(("__cwcda_field_a", field_a), ("__cwcda_field_b", field_b))(
            self.fp_transform(
                im.concat_where(
                    conds[0],
                    "__cwcda_field_a",
                    self.fp_transform(
                        im.concat_where(conds[1], "__cwcda_field_a", "__cwcda_field_b")
                    ),
                )
            )
        )

    def transform_complement_finite_range(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "concat_where"):
            return None
        cond_expr, field_a, field_b = node.args
        if not cpm.is_call_to(cond_expr, _DOMAIN_BUILTINS):
            return None
        domain = SymbolicDomain.from_expr(cond_expr)
        if len(domain.ranges) != 1:
            # TODO(tehrengruber): Implement. Note that this case can not be triggered by
            #  the frontend yet since domains can only be created by expressions like
            #  `IDim < 10`.
            raise NotImplementedError()
        dim, range_ = next(iter(domain.ranges.items()))
        if not domain_utils.is_finite(range_):
            return None
        new_domains = [
            im.domain(domain.grid_type, {dim: (cr.start, cr.stop)})
            for cr in _range_complement(range_)
        ]
        return self.fp_transform(im.concat_where(im.call("or_")(*new_domains), field_b, field_a))

    def transform_unbounded_below(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "concat_where"):
            return None
        cond_expr, field_a, field_b = node.args
        simple = _as_simple_domain(cond_expr)
        if simple is None:
            return None
        grid_type, dim, range_ = simple
        if range_.stop != itir.InfinityLiteral.POSITIVE:
            return None
        if range_.start == itir.InfinityLiteral.NEGATIVE:
            return None
        return im.concat_where(
            im.domain(grid_type, {dim: (itir.InfinityLiteral.NEGATIVE, range_.start)}),
            field_b,
            field_a,
        )

    def transform_prune_contained_nest(self, node: itir.Node, **kwargs) -> Optional[itir.Node]:
        if not cpm.is_call_to(node, "concat_where"):
            return None
        cond_expr, field_a, field_b = node.args
        if cpm.is_call_to(field_a, "concat_where"):
            inner_cond, inner_a, inner_b = field_a.args
            match _nest_relation(cond_expr, inner_cond):
                case "subset":
                    return im.concat_where(cond_expr, inner_a, field_b)
                case "disjoint":
                    return im.concat_where(cond_expr, inner_b, field_b)
        if cpm.is_call_to(field_b, "concat_where"):
            inner_cond, _, inner_b = field_b.args
            if _nest_relation(inner_cond, cond_expr) == "subset":
                return im.concat_where(cond_expr, field_a, inner_b)
        return None


canonicalize_domain_argument = CanonicalizeDomainArgument.apply
