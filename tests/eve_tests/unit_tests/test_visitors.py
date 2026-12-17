# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from gt4py import eve

from .. import definitions


def test_annex_preservation(compound_node: eve.Node):
    compound_node.annex.foo = 1
    compound_node.annex.bar = None  # None is easily forgotten so test seperately
    compound_node.annex.baz = 2

    class SampleTranslator(eve.NodeTranslator):
        PRESERVED_ANNEX_ATTRS = ("foo", "bar")

    translated_node = SampleTranslator().visit(compound_node)

    assert translated_node.annex.foo == 1
    assert translated_node.annex.bar is None
    assert not hasattr(translated_node.annex, "baz")


def test_annex_preservation_translated_node(compound_node: eve.Node):
    compound_node.annex.foo = 1
    compound_node.annex.baz = 2

    class SampleTranslator(eve.NodeTranslator):
        PRESERVED_ANNEX_ATTRS = ("foo",)

        def visit_Node(self, node: eve.Node):
            # just return an empty node, we care about the annex only anyway
            return eve.Node()

    translated_node = SampleTranslator().visit(compound_node)

    assert translated_node.annex.foo == 1
    assert not hasattr(translated_node.annex, "baz")


def test_annex_preservation_translated_node_overwritten(compound_node: eve.Node):
    compound_node.annex.foo = "1+1"

    class SampleTranslator(eve.NodeTranslator):
        PRESERVED_ANNEX_ATTRS = ("foo",)

        def visit_Node(self, node: eve.Node):
            # just return an empty node, we care about the annex only anyway
            new_node = eve.Node()
            # the annex value is different, but considered equivalent by this pass
            new_node.annex.foo = "2"
            return new_node

    translated_node = SampleTranslator().visit(compound_node)

    assert translated_node.annex.foo == "2"


def test_immutable_leaves_are_shared(simple_node_with_collections: eve.Node):
    """`NodeTranslator` copies what a pass may mutate; immutable leaves are passed through."""
    translated_node = eve.NodeTranslator().visit(simple_node_with_collections)

    assert translated_node is not simple_node_with_collections
    assert translated_node == simple_node_with_collections
    assert translated_node.loc is simple_node_with_collections.loc
    assert translated_node.int_list is not simple_node_with_collections.int_list
    assert translated_node.str_set is not simple_node_with_collections.str_set
    assert translated_node.str_to_int_dict is not simple_node_with_collections.str_to_int_dict


class Leaves(eve.Node):
    string: str
    symbol: eve.SymbolName
    enum_value: definitions.StrKind
    location: eve.SourceLocation
    locations: eve.SourceLocationGroup


def test_immutable_leaf_types_are_shared():

    node = Leaves(
        string="value",
        symbol=eve.SymbolName("name"),
        enum_value=definitions.StrKind.FOO,
        location=(location := eve.SourceLocation(line=1, column=1, filename="source.py")),
        locations=eve.SourceLocationGroup(location),
    )

    translated_node = eve.NodeTranslator().visit(node)

    assert translated_node == node
    for name, value in node.iter_children_items():
        assert getattr(translated_node, str(name)) is value


def test_leaf_visitor_methods_are_dispatched():
    node = Leaves(
        string="value",
        symbol=eve.SymbolName("name"),
        enum_value=definitions.StrKind.FOO,
        location=(location := eve.SourceLocation(line=1, column=1, filename="source.py")),
        locations=eve.SourceLocationGroup(location),
    )

    class Collector(eve.NodeVisitor):
        def __init__(self):
            self.collected = []

        def visit_SymbolName(self, value):
            self.collected.append(value)

        def visit_StrKind(self, value):
            self.collected.append(value)

    collector = Collector()
    collector.visit(node)
    assert collector.collected == [node.symbol, node.enum_value]

    class Renamer(eve.NodeTranslator):
        def visit_SymbolName(self, value):
            return eve.SymbolName("new_name")

    assert Renamer().visit(node).symbol == "new_name"


def test_leaves_without_visitor_are_not_dispatched(simple_node_with_collections: eve.Node):
    class Counter(eve.NodeVisitor):
        def __init__(self):
            self.visited = []

        def visit(self, node, **kwargs):
            self.visited.append(node)
            return super().visit(node, **kwargs)

        def visit_str(self, value):
            pass

    counter = Counter()
    counter.visit(simple_node_with_collections)

    assert all(isinstance(value, (eve.Node, list, set, dict, str)) for value in counter.visited)
    assert all(value in counter.visited for value in simple_node_with_collections.str_set)


class MutableLeaf:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, MutableLeaf) and self.value == other.value


class NodeWithMutableLeaf(eve.Node):
    leaf: MutableLeaf


def test_mutable_leaves_are_copied():
    node = NodeWithMutableLeaf(leaf=MutableLeaf([1]))

    translated_node = eve.NodeTranslator().visit(node)

    assert translated_node.leaf == node.leaf
    assert translated_node.leaf is not node.leaf


class Box:
    def __init__(self, content):
        self.content = content


eve.trees.register_tree_like(
    Box,
    iter_values_fn=lambda box: iter([box.content]),
    iter_items_fn=lambda box: iter([("content", box.content)]),
)


def test_registered_tree_like_values_are_traversed():
    class Collector(eve.NodeVisitor):
        def __init__(self):
            self.collected = []

        def visit_int(self, value):
            self.collected.append(value)

    collector = Collector()
    collector.visit([Box(1), Box(Box(2))])

    assert collector.collected == [1, 2]


def test_uncached_visitor_sees_new_leaf_visitors():
    visitor = eve.NodeVisitor()
    visitor.visit(["a"])

    collected = []
    visitor.visit_str = collected.append
    visitor.visit(["a"])

    assert collected == ["a"]


def test_disabled_cache_sees_new_leaf_visitors():
    class Visitor(eve.NodeVisitor):
        pass

    visitor = Visitor()
    visitor.visit(["a"])

    Visitor._node_visitor_cache_ = None
    collected = []
    visitor.visit_str = collected.append
    visitor.visit(["a"])

    assert collected == ["a"]


def test_tree_like_registered_after_visit_is_traversed():
    class LateBox:
        def __init__(self, content):
            self.content = content

    class Collector(eve.NodeVisitor):
        def __init__(self):
            self.collected = []

        def visit_int(self, value):
            self.collected.append(value)

    collector = Collector()
    collector.visit([LateBox(1)])
    assert collector.collected == []

    eve.trees.register_tree_like(
        LateBox,
        iter_values_fn=lambda box: iter([box.content]),
        iter_items_fn=lambda box: iter([("content", box.content)]),
    )
    collector = Collector()
    collector.visit([LateBox(1)])

    assert collector.collected == [1]


def test_tree_like_registered_again_is_traversed():
    class Envelope:
        def __init__(self, content):
            self.content = content

    class Collector(eve.NodeVisitor):
        def __init__(self):
            self.collected = []

        def visit_int(self, value):
            self.collected.append(value)

    eve.trees.register_tree_like(
        Envelope,
        iter_values_fn=eve.trees.iter_children_values.dispatch(str),
        iter_items_fn=eve.trees.iter_children_items.dispatch(str),
    )
    collector = Collector()
    collector.visit([Envelope(1)])
    assert collector.collected == []

    eve.trees.register_tree_like(
        Envelope,
        iter_values_fn=lambda envelope: iter([envelope.content]),
        iter_items_fn=lambda envelope: iter([("content", envelope.content)]),
    )
    collector = Collector()
    collector.visit([Envelope(1)])
    assert collector.collected == [1]


def test_subclass_of_uncached_visitor():
    class Uncached(eve.NodeVisitor):
        _node_visitor_cache_ = None

    class Sub(Uncached):
        pass

    for cls in (Uncached, Sub):
        visitor = cls()
        visitor.visit(["a"])
        collected = []
        visitor.visit_str = collected.append
        visitor.visit(["a"])

        assert collected == (["a"] if cls is Uncached else [])
