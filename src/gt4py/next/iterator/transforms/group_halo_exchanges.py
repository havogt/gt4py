# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Combine halo exchanges that do not depend on each other to one message."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from gt4py import eve
from gt4py.next import utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import remap_symbols, symbol_ref_utils, unread_halo_exchanges


def exchange_name(id_: int) -> str:
    """Return the name of the symbol the result of the exchange `id_` is bound to."""
    return f"__halo_exchange_{id_}"


def _id(exchange: itir.FunCall) -> int:
    assert isinstance(exchange.args[2], itir.Literal)
    return int(exchange.args[2].value)


@dataclasses.dataclass
class _Flatten(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Move the values bound by a `let` and the halo exchanges to `values`, in order of evaluation.

    The branches of an `if_` are not changed, except for the names of symbols defined outside::

        f(let x = g(a) in halo_exchange(x, e, 0))  →  f(__halo_exchange_0)
            with x = g(a); __halo_exchange_0 = halo_exchange(x, e, 0)
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    uids: utils.IDGeneratorPool
    #: The names that must not be used for a value, as they have another meaning.
    names: set[str]
    #: The names of symbols bound in a branch of an `if_` or in a stencil.
    inner_names: set[str]
    values: dict[str, itir.Expr] = dataclasses.field(default_factory=dict)

    def _bind(self, name: str, value: itir.Expr) -> itir.Expr:
        # in the place of `name`, `value` could refer to another symbol of the same name
        if isinstance(value, itir.SymRef) and value.id not in self.inner_names:
            return value
        while name in self.names:
            name = next(self.uids["__halo_let"])
        self.names.add(name)
        self.values[name] = value
        return im.ref(name)

    def visit_SymRef(self, node: itir.SymRef, *, symbols: Mapping[str, itir.Expr]) -> itir.Expr:
        return symbols.get(str(node.id), node)

    def visit_FunCall(self, node: itir.FunCall, *, symbols: Mapping[str, itir.Expr]) -> itir.Expr:
        if cpm.is_let(node):
            assert isinstance(node.fun, itir.Lambda)
            args = {
                str(param.id): self._bind(str(param.id), self.visit(arg, symbols=symbols))
                for param, arg in zip(node.fun.params, node.args, strict=True)
            }
            return self.visit(node.fun.expr, symbols={**symbols, **args})
        if cpm.is_call_to(node, "if_"):
            return remap_symbols.RemapSymbolRefs().visit(node, symbol_map=symbols)
        if cpm.is_applied_as_fieldop(node):
            fun = remap_symbols.RemapSymbolRefs().visit(node.fun, symbol_map=symbols)
            return im.call(fun)(*self.visit(node.args, symbols=symbols))
        node = self.generic_visit(node, symbols=symbols)
        if cpm.is_call_to(node, "halo_exchange"):
            return self._bind(exchange_name(_id(node)), node)
        return node


@dataclasses.dataclass(frozen=True)
class _ReplaceExchanges(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """Give the exchanges, and the symbols they are bound to, new ids and replace the references."""

    PRESERVED_ANNEX_ATTRS = ("domain",)

    ids: Mapping[int, int]
    names: Mapping[str, str]
    refs: Mapping[str, itir.Expr]

    def visit_Sym(self, node: itir.Sym) -> itir.Sym:
        return im.sym(self.names[node.id]) if node.id in self.names else node

    def visit_SymRef(self, node: itir.SymRef) -> itir.Expr:
        return self.refs.get(str(node.id), node)

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        node = self.generic_visit(node)
        if cpm.is_call_to(node, "halo_exchange"):
            arg, extent, id_ = node.args
            assert isinstance(id_, itir.Literal)
            new_id = im.literal(str(self.ids[int(id_.value)]), id_.type)
            return im.call("halo_exchange")(arg, extent, new_id)
        return node


def group_halo_exchanges(expr: itir.Expr, *, uids: utils.IDGeneratorPool) -> itir.Expr:
    """
    Exchange values with the same extent that do not depend on each other as one tuple.

    With `u` and `v` not depending on an exchange::

        f(halo_exchange(u, e, 0), halo_exchange(v, e, 1))
            →  let m = halo_exchange({u, v}, e, 0) in f(m[0], m[1])

    The level of a value is the largest number of exchanges on a path of the data flow to it.
    Exchanges of the same level are independent and are grouped if they have the same extent. This
    implies the same horizontal dimension, the one at the end of the chains. Exchanges in a branch
    of an `if_` stay there and are not grouped.

    All `let`s outside of the branches of an `if_` are moved to the top of the expression, ordered
    by level. If there is nothing to group, `expr` is returned unchanged.

    Args:
        expr: A field expression whose exchanges are numbered in the order of evaluation. If one is
            in a branch of an `if_`, it must be bound to the symbol given by `exchange_name`.
        uids: The generator for names of symbols that have to be renamed.
    """
    inner_names = {
        str(sym.id)
        for call in expr.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_call_to(call, ("if_", "as_fieldop"))
        for sym in call.pre_walk_values().if_isinstance(itir.Sym)
    }
    flatten = _Flatten(
        uids=uids,
        names=set(symbol_ref_utils.collect_symbol_refs(expr)),
        inner_names=inner_names,
    )
    result = flatten.visit(expr, symbols={})
    values = flatten.values

    exchanges = {name for name, v in values.items() if cpm.is_call_to(v, "halo_exchange")}
    levels: dict[str, int] = {}
    messages: dict[tuple[int, itir.Expr], list[str]] = {}
    for name, value in values.items():
        sources = [ref for ref in symbol_ref_utils.collect_symbol_refs(value) if ref in values]
        levels[name] = max((levels[ref] + (ref in exchanges) for ref in sources), default=0)
        if name in exchanges:
            messages.setdefault((levels[name], value.args[1]), []).append(name)  # type: ignore[attr-defined]  # a call
    if all(len(members) == 1 for members in messages.values()):
        return expr

    bindings: dict[str, itir.Expr] = {}
    elements: dict[str, tuple[int, str]] = {}
    for name in sorted(values, key=lambda name: (levels[name], name in exchanges)):
        value = values[name]
        if name in exchanges:
            assert isinstance(value, itir.FunCall)
            members = messages[levels[name], value.args[1]]
            # the last id is the only one larger than those of all exchanges in the arguments
            if name != members[-1]:
                continue
            if len(members) > 1:
                args = [values[member].args[0] for member in members]  # type: ignore[attr-defined]  # a call
                value = im.call("halo_exchange")(im.make_tuple(*args), *value.args[1:])
                elements |= {member: (i, name) for i, member in enumerate(members)}
        bindings[name] = value

    old_ids = [
        id_
        for value in (*bindings.values(), result)
        for id_ in sorted(map(_id, unread_halo_exchanges.halo_exchanges(value)))
    ]
    ids = {old: new for new, old in enumerate(old_ids)}
    names = {exchange_name(old): exchange_name(new) for old, new in ids.items()}
    refs: dict[str, itir.Expr] = {old: im.ref(new) for old, new in names.items()}
    refs |= {member: im.tuple_get(i, names[message]) for member, (i, message) in elements.items()}

    for name, value in reversed(bindings.items()):
        result = im.let(name, value)(result)
    return _ReplaceExchanges(ids=ids, names=names, refs=refs).visit(result)
