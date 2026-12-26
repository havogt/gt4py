# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Keep halo exchanges whose result is not read on this rank.

All ranks must take part in an exchange, so it must not be removed together with the expression
that reads it. It is bound to a symbol that is not read instead.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from gt4py import eve
from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.ir_utils.domain_utils import SymbolicDomain
from gt4py.next.iterator.transforms import infer_domain, symbol_ref_utils
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_specifications as ts


def halo_exchanges(node: itir.Node) -> list[itir.FunCall]:
    """Return all calls to `halo_exchange` in `node`, in pre-order."""
    return [
        call
        for call in node.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_call_to(call, "halo_exchange")
    ]


def mark_halo_exchanges(program: itir.Program) -> None:
    """Set `annex.has_halo_exchange` on all nodes of `program` that contain a halo exchange."""

    def visit(node: eve.trees.TreeLike) -> bool:
        # A list, not a generator, to visit all children.
        found = any([visit(child) for child in eve.trees.iter_children_values(node)])
        found = found or cpm.is_call_to(node, "halo_exchange")
        if found and isinstance(node, itir.Node):
            node.annex.has_halo_exchange = True
        return found

    if halo_exchanges(program):
        visit(program)


def halo_exchanges_without_levels(node: itir.Node) -> list[itir.FunCall]:
    """Return the halo exchanges in a domain-inferred `node` whose result is read on no level."""

    def has_no_levels(domain: infer_domain.NonTupleDomainAccess) -> bool:
        if domain == infer_domain.DomainAccessDescriptor.NEVER:
            return True
        return isinstance(domain, SymbolicDomain) and any(
            range_.empty()
            for dim, range_ in domain.ranges.items()
            if dim.kind == common.DimensionKind.VERTICAL
        )

    return [
        exchange
        for exchange in halo_exchanges(node)
        if all(map(has_no_levels, utils.flatten_nested_tuple((exchange.annex.domain,))))
    ]


@dataclasses.dataclass
class RemoveHaloExchanges(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """Replace the halo exchanges with the given ids by their arguments."""

    PRESERVED_ANNEX_ATTRS = ("domain",)

    ids: set[itir.Expr]

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        node = self.generic_visit(node)
        if cpm.is_call_to(node, "halo_exchange") and node.args[2] in self.ids:
            return node.args[0]
        return node


def _with_domain(expr: itir.Expr, domain: infer_domain.DomainAccess) -> itir.Expr:
    expr.annex.domain = domain
    return expr


def _zeros(
    type_: ts.TypeSpec,
    domain: infer_domain.DomainAccess,
    domain_if_never_read: infer_domain.DomainAccess = infer_domain.DomainAccessDescriptor.NEVER,
) -> itir.Expr:
    """Return a constant field, or a (nested) tuple of them, whose computation reads no field."""
    if isinstance(type_, ts.TupleType):
        assert isinstance(domain, tuple)
        elements: tuple[infer_domain.NonTupleDomainAccess, ...] = utils.flatten_nested_tuple(domain)
        for element in elements:
            if element != infer_domain.DomainAccessDescriptor.NEVER:
                domain_if_never_read = element
        return im.make_tuple(
            *(_zeros(t, d, domain_if_never_read) for t, d in zip(type_.types, domain, strict=True))
        )
    assert isinstance(type_, ts.FieldType) and isinstance(type_.dtype, ts.ScalarType)
    if domain == infer_domain.DomainAccessDescriptor.NEVER:
        domain = domain_if_never_read
    assert isinstance(domain, SymbolicDomain)
    zero = np.dtype(type_.dtype.kind.name.lower()).type(0)
    return im.as_fieldop(im.lambda_()(im.literal(str(zero), type_.dtype)), domain.as_expr())()


def only_halo_exchanges(expr: itir.Expr) -> itir.Expr | None:
    """
    Reduce a domain-inferred expression to the halo exchanges in it and what they need.

    The result is an exchange or a (nested) tuple of exchanges, `None` if there are none::

        let v = g(a) in f(v, halo_exchange(v, e, 0), h(halo_exchange(b, e, 1)))
            →  let v = g(a) in {halo_exchange(v, e, 0), halo_exchange(b, e, 1)}

    The order of evaluation of the exchanges does not change, as it must be the same on all ranks.

    An exchange in a branch of an `if_` stays conditional. The other branch is a constant that does
    not read anything, as both must have the same type::

        if_(c, f(halo_exchange(a, e, 0)), b)  →  if_(c, halo_exchange(a, e, 0), 0)
    """
    if not isinstance(expr, itir.FunCall):
        return None
    if cpm.is_call_to(expr, "halo_exchange"):
        return expr

    parts: list[itir.Expr | None]
    if cpm.is_let(expr):
        assert isinstance(expr.fun, itir.Lambda)
        body = only_halo_exchanges(expr.fun.expr)
        refs = symbol_ref_utils.collect_symbol_refs(body) if body is not None else []
        args: list[tuple[str, itir.Expr]] = []
        for param, arg in zip(expr.fun.params, expr.args, strict=True):
            kept = arg if str(param.id) in refs else only_halo_exchanges(arg)
            if kept is not None:
                args.append((str(param.id), kept))
        if body is not None:
            return _with_domain(im.let(*args)(body), body.annex.domain) if args else body
        parts = [arg for _, arg in args]
    elif cpm.is_call_to(expr, "if_"):
        cond, *branches = expr.args
        parts = []
        for i, branch in enumerate(map(only_halo_exchanges, branches)):
            if branch is not None:
                type_ = type_inference.reinfer(branch).type
                assert type_ is not None
                domain = branch.annex.domain
                other = _with_domain(_zeros(type_, domain), domain)
                conditional = im.if_(cond, *((branch, other) if i == 0 else (other, branch)))
                parts.append(_with_domain(conditional, domain))
    else:
        parts = [only_halo_exchanges(arg) for arg in expr.args]

    exchanges = [part for part in parts if part is not None]
    if len(exchanges) > 1:
        return _with_domain(
            im.make_tuple(*exchanges), tuple(exchange.annex.domain for exchange in exchanges)
        )
    return exchanges[0] if exchanges else None


class RemoveUnreadValues(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Remove values bound by a `let` that are not read, but keep the halo exchanges in them.

    The program must be domain-inferred::

        let v = f(halo_exchange(a, e, 0)); w = g(b) in b  →  let v = halo_exchange(a, e, 0) in b
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        if cpm.is_applied_as_fieldop(node):
            # stencils do not contain exchanges
            return itir.FunCall(fun=node.fun, args=self.visit(node.args), type=node.type)
        # the body is visited first, as values may only be read by values that are removed
        node = self.generic_visit(node)
        if not cpm.is_let(node):
            return node
        assert isinstance(node.fun, itir.Lambda)
        body = node.fun.expr
        refs = symbol_ref_utils.collect_symbol_refs(body)
        args: list[tuple[str, itir.Expr]] = []
        for param, arg in zip(node.fun.params, node.args, strict=True):
            kept = arg if str(param.id) in refs else only_halo_exchanges(arg)
            if kept is not None:
                args.append((str(param.id), kept))
        return _with_domain(im.let(*args)(body), node.annex.domain) if args else body
