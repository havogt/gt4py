# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any

from gt4py import eve
from gt4py.eve import concepts
from gt4py.next.iterator import ir as itir


_LEAF_NODES = (itir.Sym, itir.SymRef, itir.Literal, itir.OffsetLiteral, itir.AxisLiteral)


class ReuseUnchangedTranslator(eve.NodeTranslator):
    """
    `NodeTranslator` that returns a node itself, not a copy, if none of its children changed.

    The result shares all unchanged nodes with the input. Therefore, only use it where neither is
    modified in place afterwards, or where the input is not used anymore.
    """

    def generic_visit(self, node: concepts.RootNode, **kwargs: Any) -> Any:
        if isinstance(node, _LEAF_NODES):
            return node
        if isinstance(node, itir.Node):
            changed = False
            children: dict[str, Any] = {}
            for name in node.__datamodel_fields__.keys():
                new_child = child = getattr(node, name)
                if isinstance(child, (itir.Node, list)):
                    new_child = self.visit(child, **kwargs)
                    changed |= new_child is not child
                children[name] = new_child
            if not changed:
                return node
            new_node = node.__class__(**children)
            if self.PRESERVED_ANNEX_ATTRS and getattr(node, "__node_annex__", None):
                self._preserve_annex(node, new_node)
            return new_node
        if isinstance(node, list):
            new_list = [self.visit(child, **kwargs) for child in node]
            if all(new is old for new, old in zip(new_list, node, strict=True)):
                return node
            return new_list
        return node
