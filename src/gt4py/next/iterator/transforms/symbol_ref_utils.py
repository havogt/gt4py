# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from collections import Counter
from collections.abc import Collection, Iterable
from typing import Final, Literal, Optional, cast, overload

import gt4py.eve as eve
from gt4py.next.iterator import ir as itir


class CountSymbolRefs:
    @overload
    @classmethod
    def apply(
        cls,
        node: itir.Node | Iterable[itir.Node],
        symbol_names: Optional[Iterable[str]] = None,
        *,
        ignore_builtins: bool = True,
        as_ref: Literal[False] = False,
    ) -> Counter[str]: ...

    @overload
    @classmethod
    def apply(
        cls,
        node: itir.Node | Iterable[itir.Node],
        symbol_names: Optional[Iterable[str]] = None,
        *,
        ignore_builtins: bool = True,
        as_ref: Literal[True],
    ) -> Counter[itir.SymRef]: ...

    @classmethod
    def apply(
        cls,
        node: itir.Node | Iterable[itir.Node],
        symbol_names: Optional[Iterable[str]] = None,
        *,
        ignore_builtins: bool = True,
        as_ref: bool = False,
    ) -> Counter[str] | Counter[itir.SymRef]:
        """
        Count references to given or all symbols in scope.

        Examples:
            >>> import gt4py.next.iterator.ir_utils.ir_makers as im
            >>> expr = im.plus(im.plus("x", "y"), im.plus(im.plus("x", "y"), "z"))
            >>> CountSymbolRefs.apply(expr)
            Counter({'x': 2, 'y': 2, 'z': 1})

            If only some symbols are of interests the search can be restricted:

            >>> CountSymbolRefs.apply(expr, symbol_names=["x", "z"])
            Counter({'x': 2, 'z': 1})

            References to builtins are only counted if they are asked for:

            >>> CountSymbolRefs.apply(expr, symbol_names=["plus"])
            Counter({'plus': 4})

            In some cases, e.g. when the type of the reference is required, the references instead
            of strings can be retrieved.
            >>> CountSymbolRefs.apply(expr, as_ref=True)
            Counter({SymRef(id=SymbolRef('x')): 2, SymRef(id=SymbolRef('y')): 2, SymRef(id=SymbolRef('z')): 1})
        """
        refs: dict[str, itir.SymRef] = {}  # first reference to each symbol
        counts: dict[str, int] = {}
        symbol_names = set(symbol_names) if symbol_names else None
        # A requested name can be the name of a symbol that shadows a builtin.
        ignored_names = _BUILTIN_NAMES if ignore_builtins and not symbol_names else frozenset()
        # This runs for every inlined lambda call. A visitor is several times slower.
        _count_refs(node, ignored_names, (), refs, counts)

        if symbol_names:
            counts = {k: v for k, v in counts.items() if k in symbol_names}

        if as_ref:
            return Counter({refs[k]: v for k, v in counts.items()})
        return Counter({str(k): v for k, v in counts.items()})


_BUILTIN_NAMES: Final = frozenset(str(n.id) for n in itir.Program._NODE_SYMBOLS_)


def _count_refs(
    node: object,
    builtin_names: frozenset[str],
    bound_names: Collection[str],
    refs: dict[str, itir.SymRef],
    counts: dict[str, int],
) -> None:
    if isinstance(node, itir.SymRef):
        name = node.id
        if name not in builtin_names and name not in bound_names:
            refs.setdefault(name, node)
            counts[name] = counts.get(name, 0) + 1
    elif isinstance(node, itir.FunCall):
        _count_refs(node.fun, builtin_names, bound_names, refs, counts)
        for arg in node.args:
            _count_refs(arg, builtin_names, bound_names, refs, counts)
    elif isinstance(node, itir.Lambda):
        bound_names = {*bound_names, *(param.id for param in node.params)}
        _count_refs(node.expr, builtin_names, bound_names, refs, counts)
    elif isinstance(node, itir.Node):
        if not isinstance(node, (itir.Literal, itir.OffsetLiteral, itir.AxisLiteral, itir.Sym)):
            for child in node.iter_children_values():
                _count_refs(child, builtin_names, bound_names, refs, counts)
    elif isinstance(node, Iterable) and not isinstance(node, str):
        for child in node:
            _count_refs(child, builtin_names, bound_names, refs, counts)


def collect_all_names(node: itir.Expr) -> tuple[set[str], set[str]]:
    """
    Return the names of all references and of all symbols in an expression, bound or not.

    >>> import gt4py.next.iterator.ir_utils.ir_makers as im
    >>> refs, syms = collect_all_names(im.lambda_("x")(im.call("f")("x", "y")))
    >>> print(*sorted(refs), "|", *sorted(syms))
    f x y | x
    """
    refs: set[str] = set()
    syms: set[str] = set()
    stack: list[itir.Expr] = [node]
    while stack:
        node = stack.pop()
        if isinstance(node, itir.SymRef):
            refs.add(node.id)
        elif isinstance(node, itir.FunCall):
            stack.append(node.fun)
            stack.extend(node.args)
        elif isinstance(node, itir.Lambda):
            syms.update(param.id for param in node.params)
            stack.append(node.expr)
        else:
            assert isinstance(node, itir.Expr)
    return refs, syms


@overload
def collect_symbol_refs(
    node: itir.Node | Iterable[itir.Node],
    symbol_names: Optional[Iterable[str]] = None,
    *,
    ignore_builtins: bool = True,
    as_ref: Literal[False] = False,
) -> list[str]: ...


@overload
def collect_symbol_refs(
    node: itir.Node | Iterable[itir.Node],
    symbol_names: Optional[Iterable[str]] = None,
    *,
    ignore_builtins: bool = True,
    as_ref: Literal[True],
) -> list[itir.SymRef]: ...


def collect_symbol_refs(
    node: itir.Node | Iterable[itir.Node],
    symbol_names: Optional[Iterable[str]] = None,
    *,
    ignore_builtins: bool = True,
    as_ref: bool = False,
):
    assert as_ref in [True, False]
    return [
        symbol_name
        for symbol_name, count in CountSymbolRefs.apply(
            node,
            symbol_names,
            ignore_builtins=ignore_builtins,
            as_ref=cast(Literal[True, False], as_ref),  # type: ignore[redundant-cast] # mypy claims the cast is redundant, but then doesn't understand the `overload` of the callee.
        ).items()
        if count > 0
    ]


def get_user_defined_symbols(symtable: dict[eve.SymbolName, itir.Sym]) -> set[str]:
    return {str(sym) for sym in symtable.keys()} - {str(n.id) for n in itir.Program._NODE_SYMBOLS_}
