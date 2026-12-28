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


@dataclasses.dataclass
class _Binding:
    """A `let`-bound value and the bindings visible in it."""

    value: itir.Expr
    scope: dict[str, _Binding]
    stored: bool = False


def _is_trivial(expr: itir.Expr) -> bool:
    if cpm.is_call_to(expr, "make_tuple"):
        return all(_is_trivial(arg) for arg in expr.args)
    if cpm.is_call_to(expr, "tuple_get"):
        return _is_trivial(expr.args[1])
    return isinstance(expr, (itir.SymRef, itir.Literal))


def _is_storable(type_: ts.TypeSpec) -> bool:
    return all(
        isinstance(el, ts.FieldType) and isinstance(el.dtype, ts.ScalarType)
        for el in type_info.primitive_constituents(type_)
    )


def _read_domains(domain: infer_domain.DomainAccess) -> list[domain_utils.SymbolicDomain]:
    accesses = next_utils.flatten_nested_tuple((domain,))
    if infer_domain.DomainAccessDescriptor.UNKNOWN in accesses:
        raise NotImplementedError(
            "Cannot extract a halo exchange with an unknown domain caused by a dynamic offset."
        )
    # ordered set for reproducibility
    return list(
        dict.fromkeys(
            access for access in accesses if isinstance(access, domain_utils.SymbolicDomain)
        )
    )


def _stored_domain(
    value: itir.Expr,
    domain: infer_domain.DomainAccess,
    domain_if_never_read: domain_utils.SymbolicDomain | None = None,
) -> infer_domain.DomainAccess:
    """
    Return where to store the result of exchanging `value` that is read on `domain`.

    The elements of a `make_tuple` have a domain each, unless all are equal. A tuple computed as a
    whole has a single one.
    """
    read_domains = _read_domains(domain)
    if cpm.is_call_to(value, "make_tuple"):
        assert isinstance(domain, tuple)
        elements = tuple(
            _stored_domain(v, d, domain_if_never_read or read_domains[0])
            for v, d in zip(value.args, domain, strict=True)
        )
        return elements[0] if all(element == elements[0] for element in elements) else elements
    if not read_domains:
        assert domain_if_never_read is not None
        return domain_if_never_read
    return domain_utils.domain_union(*read_domains)


def _domain_expr(domain: infer_domain.DomainAccess) -> itir.Expr:
    if isinstance(domain, tuple):
        return im.make_tuple(*(_domain_expr(element) for element in domain))
    assert isinstance(domain, domain_utils.SymbolicDomain)
    return domain.as_expr()


def _value_domain(value: itir.Expr) -> domain_utils.SymbolicDomain:
    if cpm.is_applied_as_fieldop(value):
        assert isinstance(value.fun, itir.FunCall)
        if len(value.fun.args) == 2:
            return domain_utils.SymbolicDomain.from_expr(value.fun.args[1])
    domains = _read_domains(value.annex.domain)
    if len(domains) != 1:
        raise NotImplementedError(
            "Cannot store a tuple needed by a halo exchange whose elements have different domains."
        )
    return domains[0]


@dataclasses.dataclass
class _ExtractExpressions(eve.PreserveLocationVisitor, eve.NodeTranslator):
    PRESERVED_ANNEX_ATTRS = ("type", "domain")

    uids: next_utils.IDGeneratorPool
    declarations: list[itir.Temporary]
    statements: list[itir.SetAt] = dataclasses.field(default_factory=list)

    def _store(
        self, expr: itir.Expr, type_: ts.TypeSpec, domain: infer_domain.DomainAccess
    ) -> itir.Expr:
        """Add a statement that writes `expr` to new temporaries and return these."""

        def declare(type_: ts.TypeSpec, domain: infer_domain.DomainAccess) -> itir.Expr:
            if isinstance(type_, ts.TupleType):
                domains = domain if isinstance(domain, tuple) else (domain,) * len(type_.types)
                result = im.make_tuple(
                    *(declare(t, d) for t, d in zip(type_.types, domains, strict=True))
                )
                result.type = type_
                return result
            name = next(self.uids["__tmp"])
            self.declarations.append(
                itir.Temporary(
                    id=name, domain=_domain_expr(domain), dtype=type_info.extract_dtype(type_)
                )
            )
            return im.ref(name, type_, annex={"domain": domain})

        target = declare(type_, domain)
        self.statements.append(itir.SetAt(expr=expr, domain=_domain_expr(domain), target=target))
        return target

    def _store_value(self, value: itir.Expr, scope: dict[str, _Binding]) -> itir.Expr:
        if _is_trivial(value):
            return value
        assert isinstance(value.type, ts.TypeSpec)
        if cpm.is_call_to(value, "make_tuple"):
            result = im.make_tuple(*(self._store_value(arg, scope) for arg in value.args))
            result.type = value.type
            result.annex.domain = value.annex.domain
            return result
        if not _is_storable(value.type) or not _read_domains(value.annex.domain):
            return value
        return self._store(self._close(value, scope), value.type, _value_domain(value))

    def _close(self, expr: itir.Expr, scope: dict[str, _Binding]) -> itir.Expr:
        """Bind the symbols of `scope` that `expr` reads, with all computed fields stored."""
        refs = symbol_ref_utils.collect_symbol_refs(expr)
        args = []
        for name, binding in scope.items():
            if name not in refs:
                continue
            if not binding.stored:
                binding.value = self._store_value(binding.value, binding.scope)
                binding.stored = True
            args.append((name, self._close(binding.value, binding.scope)))
        if not args:
            return expr
        result = im.let(*args)(expr)
        if hasattr(expr.annex, "domain"):
            result.annex.domain = expr.annex.domain
        return result

    def visit_Lambda(
        self, node: itir.Lambda, *, scope: dict[str, _Binding], **kwargs
    ) -> itir.Lambda:
        params = {str(param.id) for param in node.params}
        visible = {name: binding for name, binding in scope.items() if name not in params}
        return self.generic_visit(node, scope=visible, **kwargs)

    def visit_FunCall(
        self, node: itir.FunCall, *, scope: dict[str, _Binding], **kwargs
    ) -> itir.Expr:
        type_ = node.type
        if cpm.is_applied_as_fieldop(node):
            # stencils do not contain exchanges
            new_node = im.call(node.fun)(*self.visit(node.args, scope=scope, **kwargs))
            new_node.type = type_
            return new_node
        if cpm.is_let(node):
            assert isinstance(node.fun, itir.Lambda)
            new_bindings = {
                str(param.id): _Binding(self.visit(arg, scope=scope, **kwargs), scope)
                for param, arg in zip(node.fun.params, node.args, strict=True)
            }
            body = self.visit(node.fun.expr, scope={**scope, **new_bindings}, **kwargs)
            # a value only read by extracted exchanges is not read in the body anymore
            refs = symbol_ref_utils.collect_symbol_refs(body)
            used = [(name, b.value) for name, b in new_bindings.items() if name in refs]
            if not used:
                return body
            result = im.let(*used)(body)
            result.type = type_
            return result

        node = self.generic_visit(node, scope=scope, **kwargs)
        node.type = type_
        if not cpm.is_call_to(node, "halo_exchange"):
            return node

        assert isinstance(type_, ts.TypeSpec)
        domain = _stored_domain(node.args[0], node.annex.domain)
        exchange = im.call("halo_exchange")(self._close(node.args[0], scope), *node.args[1:])
        exchange.annex.domain = domain
        return self._store(exchange, type_, domain)


def extract_halo_exchanges(
    program: itir.Program,
    *,
    offset_provider_type: common.OffsetProviderType,
    uids: next_utils.IDGeneratorPool,
) -> itir.Program:
    """
    Make every halo exchange a statement of its own.

    With `g` computed on the owned points and `D` the domain the result is stored on::

        out ← f(halo_exchange(g(a), extent, id))  →  __tmp_0 @ D ← halo_exchange(g(a), extent, id)
                                                 out ← f(__tmp_0)

    The statements are in the order of the exchanges in the expression, which does not depend on
    any domain. An exchange in a branch becomes unconditional. If a `make_tuple` is exchanged, each
    of its elements is stored on its own domain.

    A computed field bound by a `let` that an exchange needs is stored in a temporary on its
    inferred domain, and read from there everywhere::

        let v = g(a) in f(v, halo_exchange(v, extent, id))  →  __tmp_0 @ V ← g(a)
                                                           __tmp_1 @ D ← halo_exchange(__tmp_0, extent, id)
                                                           out ← f(__tmp_0, __tmp_1)

    It must not be computed again in each statement: the inferred domain covers all reads, not
    those of one statement, and the result of a scan depends on where it starts.

    Args:
        program: A domain-inferred program consisting of `SetAt` statements.
        offset_provider_type: The offset provider type.
        uids: The generator for names of the temporaries.

    Raises:
        NotImplementedError: If an exchanged value or a value needed by an exchange is read with a
            dynamic offset, or if such a value is a tuple computed as a whole, but not by a single
            `as_fieldop`, whose elements are read on different domains.
    """
    program = type_inference.infer(program, offset_provider_type=offset_provider_type)
    declarations = program.declarations.copy()
    body: list[itir.Stmt] = []
    for stmt in program.body:
        assert isinstance(stmt, itir.SetAt)
        extractor = _ExtractExpressions(uids=uids, declarations=declarations)
        expr = extractor.visit(stmt.expr, scope={})
        body += [*extractor.statements, stmt.copy(update={"expr": expr})]
    program = program.copy(update={"declarations": declarations, "body": body})
    return type_inference.infer(program, offset_provider_type=offset_provider_type)
