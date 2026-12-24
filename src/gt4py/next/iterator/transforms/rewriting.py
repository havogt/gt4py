# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import Any, Final, TypeAlias

from gt4py import eve
from gt4py.eve import utils as eve_utils
from gt4py.next import visitors
from gt4py.next.iterator import ir as itir


#: Rewrites a call or returns `None` if it does not apply. A rule must not modify the node it is
#: given and must not place a node object twice in its result. The result can be, or contain,
#: parts of the given node. Whether and how a rule applies may only depend on what `==` compares,
#: not on types, domains, or the surroundings of the node.
Rule: TypeAlias = Callable[[itir.FunCall], itir.Expr | None]

_MAX_REWRITES_PER_NODE: Final = 1000

_LEAF_TYPES: Final = (
    itir.SymRef,
    itir.Literal,
    itir.InfinityLiteral,
    itir.OffsetLiteral,
    itir.AxisLiteral,
)


class UnchangedNodeTranslator(visitors.ImmutableLeafSharingTranslator):
    """
    `NodeTranslator` whose `generic_visit` returns the given node or list if no child changed.

    The result shares its unchanged parts with the input, hence neither of them may be modified in
    place as long as the other one is used. A node object that occurs at several places in the input
    can also do so in the result, hence writing to it changes all of them. An unchanged node keeps its entire annex, a rebuilt node
    only the entries in `PRESERVED_ANNEX_ATTRS`.
    """

    def generic_visit(self, node: eve.RootNode, **kwargs: Any) -> Any:
        if isinstance(node, eve.Node):
            visitor_names = self.__class__._node_visitor_cache_ or {}
            changed = False
            new_children: dict[Any, Any] = {}
            for name, child in node.iter_children_items():
                new_child = child
                if visitor_names.get(child.__class__) != "_visit_leaf":
                    new_child = self.visit(child, **kwargs)
                    changed = changed or new_child is not child
                if new_child is not eve.NOTHING:
                    new_children[name] = new_child
            if not changed:
                return node
            new_node = node.__class__(**new_children)
            if getattr(node, "__node_annex__", None):  # accessing `node.annex` would create it
                self._preserve_annex(node, new_node)
            return new_node

        if isinstance(node, list):
            new_list = [
                new_child
                for child in node
                if (new_child := self.visit(child, **kwargs)) is not eve.NOTHING
            ]
            changed = len(new_list) != len(node) or any(
                new_child is not child for new_child, child in zip(new_list, node)
            )
            return new_list if changed else node

        return super().generic_visit(node, **kwargs)


class Walk(UnchangedNodeTranslator):
    """
    Apply rules to every `FunCall` of a tree until none applies anymore.

    At each node the `before_children` rules are applied until none matches, then the children are
    visited. If a child changed, the `before_children` rules are tried again. Then the first matching
    rule of `rules` is applied. The result of a rule is walked again, hence a rule does not need to
    normalize what it builds.

    The input is not modified, and `visit` returns the given object if no rule applied. A rewritten
    node takes over the location and the annex entries in `PRESERVED_ANNEX_ATTRS` of the node it
    replaces, unless it has its own. It does not take over the type.

    Subtrees to which no rule applies are remembered by identity. Therefore, no node seen by a `Walk`
    may be modified in place during the lifetime of the object.

    Example:
        >>> from gt4py.next.iterator.ir_utils import (
        ...     common_pattern_matcher as cpm,
        ...     ir_makers as im,
        ... )
        >>> def remove_double_negation(node: itir.FunCall) -> itir.Expr | None:
        ...     if cpm.is_call_to(node, "neg") and cpm.is_call_to(node.args[0], "neg"):
        ...         return node.args[0].args[0]
        ...     return None
        >>> neg = im.call("neg")
        >>> print(Walk([remove_double_negation]).visit(im.call("f")(neg(neg("a")))))
        f(a)
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    def __init__(self, rules: Iterable[Rule], *, before_children: Iterable[Rule] = ()) -> None:
        self._rules = tuple(rules)
        self._before_children = tuple(before_children)
        # The values keep the nodes alive, such that their `id` is not reused.
        self._settled: dict[int, itir.Expr] = {}

    def visit(self, node: eve.RootNode, **kwargs: Any) -> Any:
        if isinstance(node, _LEAF_TYPES):
            return node
        if not isinstance(node, itir.Expr):
            return super().visit(node, **kwargs)

        applied: list[Rule] = []
        while id(node) not in self._settled:
            rewrite = _first_rewrite(self._before_children, node)
            if rewrite is None:
                visited_node = self.generic_visit(node, **kwargs)
                if visited_node is not node:
                    node = visited_node
                    rewrite = _first_rewrite(self._before_children, node)
            if rewrite is None:
                rewrite = _first_rewrite(self._rules, node)
            if rewrite is None:
                self._settled[id(node)] = node
                break
            rule, new_node = rewrite
            applied.append(rule)
            if len(applied) > _MAX_REWRITES_PER_NODE:
                names = ", ".join(getattr(r, "__name__", repr(r)) for r in applied[-10:])
                raise RuntimeError(
                    f"Rewriting did not converge after {_MAX_REWRITES_PER_NODE} rewrites of a"
                    f" node. Last applied rules: {names}."
                )
            node = self._with_metadata_of(node, new_node)
        return node

    def _with_metadata_of(self, node: itir.Expr, new_node: itir.Expr) -> itir.Expr:
        old_annex = getattr(node, "__node_annex__", None)
        new_annex = getattr(new_node, "__node_annex__", None)
        missing = {
            key: getattr(old_annex, key)
            for key in self.PRESERVED_ANNEX_ATTRS
            if hasattr(old_annex, key) and not hasattr(new_annex, key)
        }
        set_location = new_node.location is None and node.location is not None
        if not missing and not set_location:
            return new_node

        # `new_node` can be part of the input or a global object, e.g. `InfinityLiteral.POSITIVE`.
        # `copy.copy` shares the annex object.
        result = copy.copy(new_node)
        annex: eve_utils.Namespace = eve_utils.Namespace(
            **(vars(new_annex) if new_annex is not None else {}), **missing
        )
        object.__setattr__(result, "__node_annex__", annex)
        if set_location:
            result.location = node.location
        return result


def _first_rewrite(rules: tuple[Rule, ...], node: itir.Expr) -> tuple[Rule, itir.Expr] | None:
    if not isinstance(node, itir.FunCall):
        return None
    for rule in rules:
        if (new_node := rule(node)) is not None:
            return rule, new_node
    return None
