# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any, Dict, Optional, Set

from gt4py.eve import PreserveLocationVisitor, SymbolTableTrait
from gt4py.next import visitors
from gt4py.next.iterator import ir
from gt4py.next.iterator.ir_utils import misc as ir_misc
from gt4py.next.iterator.transforms import rewriting
from gt4py.next.iterator.type_system import inference as type_inference


class RemapSymbolRefs(PreserveLocationVisitor, rewriting.UnchangedNodeTranslator):
    """
    Replace references to the symbols in `symbol_map`.

    The result shares unchanged nodes with the input and the children of a replacement with the
    values of `symbol_map`, but contains every node of a replacement only once.
    """

    # This pass preserves, but doesn't use the `type`, `recorded_shifts`, `domain` annex.
    PRESERVED_ANNEX_ATTRS = ("type", "recorded_shifts", "domain")

    def __init__(self) -> None:
        self._inserted: set[int] = set()

    def visit_SymRef(self, node: ir.SymRef, *, symbol_map: Dict[str, ir.Node]):
        if (replacement := symbol_map.get(str(node.id))) is None:
            return node
        if id(replacement) in self._inserted:
            return ir_misc.copy_tree(replacement)
        self._inserted.add(id(replacement))
        # the location is set by `PreserveLocationVisitor`
        return ir_misc.copy_root(replacement)

    def visit_Lambda(self, node: ir.Lambda, *, symbol_map: Dict[str, ir.Node]):
        params = {str(p.id) for p in node.params}
        new_symbol_map = {k: v for k, v in symbol_map.items() if k not in params}
        if not new_symbol_map:
            return node
        expr = self.visit(node.expr, symbol_map=new_symbol_map)
        return node if expr is node.expr else ir.Lambda(params=node.params, expr=expr)

    def generic_visit(self, node: ir.Node, **kwargs: Any):  # type: ignore[override]
        assert isinstance(node, SymbolTableTrait) == isinstance(node, ir.Lambda), (
            "found unexpected new symbol scope"
        )
        return super().generic_visit(node, **kwargs)


class RenameSymbols(PreserveLocationVisitor, visitors.ImmutableLeafSharingTranslator):
    # This pass preserves, but doesn't use the `type`, `recorded_shifts`, `domain` annex.
    PRESERVED_ANNEX_ATTRS = ("type", "recorded_shifts", "domain")

    def visit_Sym(
        self, node: ir.Sym, *, name_map: Dict[str, str], active: Optional[Set[str]] = None
    ):
        if active and node.id in active:
            return ir.Sym(id=name_map.get(node.id, node.id), type=node.type)
        return node

    def visit_SymRef(
        self, node: ir.SymRef, *, name_map: Dict[str, str], active: Optional[Set[str]] = None
    ):
        if active and node.id in active:
            new_ref = ir.SymRef(id=name_map.get(node.id, node.id))
            type_inference.copy_type(from_=node, to=new_ref, allow_untyped=True)
            return new_ref
        return node

    def generic_visit(  # type: ignore[override]
        self, node: ir.Node, *, name_map: Dict[str, str], active: Optional[Set[str]] = None
    ):
        if isinstance(node, SymbolTableTrait):
            if active is None:
                active = set()
            active = active | set(node.annex.symtable)
        return super().generic_visit(node, name_map=name_map, active=active)
