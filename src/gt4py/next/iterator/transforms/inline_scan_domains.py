# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from typing import TypeAlias

from gt4py import eve
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm
from gt4py.next.iterator.transforms import inline_lambdas, symbol_ref_utils


@dataclasses.dataclass
class _Binding:
    param: itir.Sym
    value: itir.Expr
    scope: _Scope  # of `value`
    #: Not a property of `param`: a `let` shared by two scopes can refer to different symbols.
    is_collected: bool = False


#: Maps the name of each visible let-bound symbol to its binding.
_Scope: TypeAlias = dict[str, _Binding]


@dataclasses.dataclass(frozen=True)
class _ScanDomainBindings(eve.NodeVisitor):
    """Collect the let-bound symbols the domain of a scan refers to, possibly through others."""

    #: `id` of the parameters, as different symbols can have the same name.
    params: set[int] = dataclasses.field(default_factory=set)

    @classmethod
    def apply(cls, program: itir.Program) -> set[int]:
        visitor = cls()
        visitor.visit(program, scope={})
        return visitor.params

    def _add_refs(self, expr: itir.Expr, scope: _Scope) -> None:
        for ref in symbol_ref_utils.collect_symbol_refs(expr):
            binding = scope.get(ref)
            if binding is not None and not binding.is_collected:
                binding.is_collected = True
                self.params.add(id(binding.param))
                self._add_refs(binding.value, binding.scope)

    def visit_Lambda(self, node: itir.Lambda, *, scope: _Scope) -> None:
        params = {param.id for param in node.params}
        self.visit(node.expr, scope={k: v for k, v in scope.items() if k not in params})

    def visit_FunCall(self, node: itir.FunCall, *, scope: _Scope) -> None:
        if cpm.is_applied_scan(node) and len(node.fun.args) == 2:
            self._add_refs(node.fun.args[1], scope)
        if cpm.is_let(node):
            self.visit(node.args, scope=scope)
            bindings = {
                str(param.id): _Binding(param, arg, scope)
                for param, arg in zip(node.fun.params, node.args, strict=True)
            }
            self.visit(node.fun.expr, scope={**scope, **bindings})
        else:
            self.generic_visit(node, scope=scope)


@dataclasses.dataclass
class _InlineScanDomains(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Inline the let-bound values that the domain of a scan refers to.

    Domain inference propagates the range of a scan to its inputs, which may be bound outside of
    the `let` that binds a bound of the range. After this pass the domain of a scan only refers
    to symbols that are not let-bound, e.g. program parameters:

        let a = n + 1 in as_fieldop(scan(...), c⟨ K: [a, 10[ ⟩)(x)
        →  as_fieldop(scan(...), c⟨ K: [n + 1, 10[ ⟩)(x)

    The inlined values are scalars or domains, so duplicating them at their other references is
    cheap.
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    #: `id` of the let-bound parameters to inline.
    params: set[int]

    @classmethod
    def apply(cls, program: itir.Program) -> itir.Program:
        params = _ScanDomainBindings.apply(program)
        if not params:
            return program
        return cls(params=params).visit(program)

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        new_node = self.generic_visit(node)
        if not cpm.is_let(node):
            return new_node
        eligible = [id(param) in self.params for param in node.fun.params]
        if not any(eligible):
            return new_node
        return inline_lambdas.inline_lambda(new_node, eligible_params=eligible)


inline_scan_domains = _InlineScanDomains.apply
