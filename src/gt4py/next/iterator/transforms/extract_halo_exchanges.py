# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses

from gt4py import eve
from gt4py.next import common, utils as next_utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import infer_domain, symbol_ref_utils
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_info, type_specifications as ts


@dataclasses.dataclass(frozen=True)
class _Binding:
    name: str
    value: itir.Expr
    group: int
    dependencies: frozenset[int]


def _direct_dependencies(expr: itir.Expr, bindings: tuple[_Binding, ...]) -> frozenset[int]:
    visible = {binding.name: i for i, binding in enumerate(bindings)}
    return frozenset(
        visible[name] for name in symbol_ref_utils.collect_symbol_refs(expr) if name in visible
    )


def _enclosing_lets(expr: itir.Expr, bindings: tuple[_Binding, ...]) -> itir.Expr:
    required = set(_direct_dependencies(expr, bindings))
    pending = set(required)
    while pending:
        index = pending.pop()
        new = bindings[index].dependencies - required
        required.update(new)
        pending.update(new)

    groups: list[tuple[int, list[tuple[str, itir.Expr]]]] = []
    for i, binding in enumerate(bindings):
        if i not in required:
            continue
        if not groups or groups[-1][0] != binding.group:
            groups.append((binding.group, []))
        groups[-1][1].append((binding.name, binding.value))

    domain = expr.annex.domain
    for _, group_bindings in reversed(groups):
        expr = im.let(*group_bindings)(expr)
        expr.annex.domain = domain
    return expr


def _exchange_domain(exchange: itir.FunCall) -> domain_utils.SymbolicDomain:
    accesses = next_utils.flatten_nested_tuple((exchange.annex.domain,))
    if infer_domain.DomainAccessDescriptor.UNKNOWN in accesses:
        raise NotImplementedError(
            "Cannot extract a halo exchange with an unknown domain caused by a dynamic offset."
        )
    domains = [access for access in accesses if access != infer_domain.DomainAccessDescriptor.NEVER]
    assert domains
    assert all(isinstance(domain, domain_utils.SymbolicDomain) for domain in domains)
    return domain_utils.domain_union(*domains)


@dataclasses.dataclass
class _ExtractExpressions(eve.PreserveLocationVisitor, eve.NodeTranslator):
    PRESERVED_ANNEX_ATTRS = ("type", "domain")

    uids: next_utils.IDGeneratorPool
    declarations: list[itir.Temporary]
    statements: list[itir.SetAt] = dataclasses.field(default_factory=list)
    next_group: int = 0

    def visit_Lambda(
        self, node: itir.Lambda, *, bindings: tuple[_Binding, ...], **kwargs
    ) -> itir.Lambda:
        params = {str(param.id) for param in node.params}
        visible = tuple(binding for binding in bindings if binding.name not in params)
        return self.generic_visit(node, bindings=visible, **kwargs)

    def visit_FunCall(
        self, node: itir.FunCall, *, bindings: tuple[_Binding, ...], **kwargs
    ) -> itir.Expr:
        if cpm.is_let(node):
            assert isinstance(node.fun, itir.Lambda)
            args = [self.visit(arg, bindings=bindings, **kwargs) for arg in node.args]
            group = self.next_group
            self.next_group += 1
            new_bindings = tuple(
                _Binding(
                    str(param.id),
                    arg,
                    group,
                    _direct_dependencies(arg, bindings),
                )
                for param, arg in zip(node.fun.params, args, strict=True)
            )
            body = self.visit(node.fun.expr, bindings=(*bindings, *new_bindings), **kwargs)
            # a value only read by extracted exchanges is not read in the body anymore
            refs = symbol_ref_utils.collect_symbol_refs(body)
            used = [(b.name, b.value) for b in new_bindings if b.name in refs]
            return im.let(*used)(body) if used else body

        type_ = node.type
        node = self.generic_visit(node, bindings=bindings, **kwargs)
        node.type = type_
        if not cpm.is_call_to(node, "halo_exchange"):
            return node

        assert isinstance(node.type, ts.TypeSpec)
        domain = _exchange_domain(node)
        arg = _enclosing_lets(node.args[0], bindings)
        exchange = im.call("halo_exchange")(arg, node.args[1])
        exchange.annex.domain = domain

        as_tuple = lambda _, elements: tuple(elements)  # noqa: E731
        names = type_info.tree_map_type(
            lambda _: next(self.uids["__tmp"]), result_collection_constructor=as_tuple
        )(node.type)
        dtypes = type_info.tree_map_type(
            type_info.extract_dtype, result_collection_constructor=as_tuple
        )(node.type)
        types = type_info.tree_map_type(
            lambda type_: type_, result_collection_constructor=as_tuple
        )(node.type)
        self.declarations.extend(
            itir.Temporary(id=name, domain=domain.as_expr(), dtype=dtype)
            for name, dtype in zip(
                next_utils.flatten_nested_tuple((names,)),
                next_utils.flatten_nested_tuple((dtypes,)),
                strict=True,
            )
        )
        target: itir.Expr = next_utils.tree_map(
            lambda type_, name: im.ref(name, type_, annex={"domain": domain}),
            result_collection_constructor=lambda _, elements: im.make_tuple(*elements),
        )(types, names)  # type: ignore[assignment]
        self.statements.append(itir.SetAt(expr=exchange, domain=domain.as_expr(), target=target))
        return target


def extract_halo_exchanges(
    program: itir.Program,
    *,
    offset_provider_type: common.OffsetProviderType,
    uids: next_utils.IDGeneratorPool,
) -> itir.Program:
    """
    Make every halo exchange a statement of its own.

    With `g` computed on the owned points and `D` the domain the result is read on::

        out ← f(halo_exchange(g(a), extent))  →  __tmp_0 @ D ← halo_exchange(g(a), extent)
                                                 out ← f(__tmp_0)

    The statements are in the order of the exchanges in the expression, which does not depend on
    any domain. An exchange in a branch becomes unconditional.

    Values bound by a `let` may be copied into several statements. All copies keep the inferred
    domain, as the result of a scan depends on where it starts.

    Args:
        program: A domain-inferred program consisting of `SetAt` statements.
        offset_provider_type: The offset provider type.
        uids: The generator for names of the temporaries.

    Raises:
        NotImplementedError: If an exchanged value is read with a dynamic offset.
    """
    program = type_inference.infer(program, offset_provider_type=offset_provider_type)
    declarations = program.declarations.copy()
    body: list[itir.Stmt] = []
    for stmt in program.body:
        assert isinstance(stmt, itir.SetAt)
        extractor = _ExtractExpressions(uids=uids, declarations=declarations)
        expr = extractor.visit(stmt.expr, bindings=())
        body += [*extractor.statements, stmt.copy(update={"expr": expr})]
    program = program.copy(update={"declarations": declarations, "body": body})
    return type_inference.infer(program, offset_provider_type=offset_provider_type)
