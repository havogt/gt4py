# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

from gt4py import eve
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import rewriting
from gt4py.next.type_system import type_specifications as ts


LOC_A = eve.SourceLocation("a", 1, 1)
LOC_B = eve.SourceLocation("b", 2, 2)
FLOAT = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)


def rename_a(node: itir.FunCall) -> itir.Expr | None:
    return im.call("renamed")() if cpm.is_call_to(node, "a") else None


def unwrap(node: itir.FunCall) -> itir.Expr | None:
    return node.args[0] if cpm.is_call_to(node, "wrap") else None


def f_to_g(node: itir.FunCall) -> itir.Expr | None:
    return im.call("g")(*node.args) if cpm.is_call_to(node, "f") else None


def g_to_f(node: itir.FunCall) -> itir.Expr | None:
    return im.call("f")(*node.args) if cpm.is_call_to(node, "g") else None


def program(expr: itir.Expr, domain: itir.Expr | None = None) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[
            itir.FunctionDefinition(id="fundef", params=[im.sym("p")], expr=im.ref("p"))
        ],
        params=[im.sym(name) for name in ("a", "b", "f", "renamed", "out", "cond")],
        declarations=[itir.Temporary(id="tmp", domain=im.call("cartesian_domain")())],
        body=[
            itir.SetAt(
                expr=expr,
                domain=domain or im.call("cartesian_domain")(),
                target=im.ref("out"),
            ),
            itir.IfStmt(
                cond=im.ref("cond"),
                true_branch=[
                    itir.SetAt(
                        expr=im.ref("b"),
                        domain=im.call("cartesian_domain")(),
                        target=im.ref("out"),
                    )
                ],
                false_branch=[],
            ),
        ],
    )


def snapshot(node: itir.Node) -> list:
    """Collect identity, location, type and annex (`None` if not created) of all nodes."""
    result = []
    for n in node.pre_walk_values().if_isinstance(itir.Node):
        annex = getattr(n, "__node_annex__", None)
        result.append((id(n), n.location, n.type, None if annex is None else dict(vars(annex))))
    return result


@pytest.mark.parametrize(
    "testee",
    [
        im.lambda_("x")(im.plus("x", im.make_tuple("b", 1))),
        program(im.plus("b", itir.InfinityLiteral.POSITIVE)),
    ],
    ids=["expr", "program"],
)
def test_no_change_returns_same_object(testee):
    assert rewriting.Walk([rename_a], before_children=[unwrap]).visit(testee) is testee


def test_unchanged_node_translator_containers():
    class RenameA(rewriting.UnchangedNodeTranslator):
        def visit_SymRef(self, node: itir.SymRef) -> itir.SymRef:
            return im.ref("renamed") if node.id == "a" else node

    a, b = im.ref("a"), im.ref("b")
    unchanged = [b, b]
    assert RenameA().visit(unchanged) is unchanged
    assert RenameA().visit([a, b]) == [im.ref("renamed"), b]
    assert RenameA().visit((a, b)) == (im.ref("renamed"), b)
    assert RenameA().visit({"key": a}) == {"key": im.ref("renamed")}


def test_unchanged_node_translator_removes_nothing():
    class RemoveA(rewriting.UnchangedNodeTranslator):
        def visit_SymRef(self, node: itir.SymRef) -> itir.SymRef | eve.NothingType:
            return eve.NOTHING if node.id == "a" else node

    assert RemoveA().visit(im.call("f")("a", "b")) == im.call("f")("b")


def test_only_ancestors_rebuilt():
    changed, unchanged = im.call("f")(im.call("a")(), "b"), im.call("f")("b")
    testee = program(im.make_tuple(changed, unchanged))

    actual = rewriting.Walk([rename_a]).visit(testee)

    assert actual == program(
        im.make_tuple(im.call("f")(im.call("renamed")(), "b"), im.call("f")("b"))
    )
    assert actual.body[0].expr.args[1] is unchanged
    assert actual.body[0].expr.args[0].args[1] is changed.args[1]
    assert actual.body[1] is testee.body[1]
    assert actual.function_definitions is testee.function_definitions


def test_statement_domain_and_condition_visited():
    testee = program(im.ref("b"), domain=im.call("cartesian_domain")(im.call("a")()))
    testee.body[1].cond = im.call("a")()
    actual = rewriting.Walk([rename_a]).visit(testee)
    assert actual.body[0].domain == im.call("cartesian_domain")(im.call("renamed")())
    assert actual.body[1].cond == im.call("renamed")()


def test_metadata_of_built_node():
    testee = im.call("f")("a")
    testee.location = LOC_A
    testee.type = FLOAT
    testee.annex.domain = "domain"
    testee.annex.other = "other"

    actual = rewriting.Walk([f_to_g]).visit(testee)

    assert actual == im.call("g")("a")
    assert actual.location == LOC_A
    assert actual.annex.domain == "domain"
    assert not hasattr(actual.annex, "other")
    assert actual.type is None


def test_metadata_of_rebuilt_ancestor():
    testee = im.call("h")(im.call("a")())
    testee.location = LOC_A
    testee.type = FLOAT
    testee.annex.domain = "domain"

    actual = rewriting.Walk([rename_a]).visit(testee)

    assert actual == im.call("h")(im.call("renamed")())
    assert (actual.location, actual.type, actual.annex.domain) == (LOC_A, FLOAT, "domain")


def test_metadata_of_returned_child_is_kept():
    child = im.ref("b")
    child.location = LOC_B
    child.annex.domain = "child_domain"
    testee = im.call("wrap")(child)
    testee.location = LOC_A
    testee.annex.domain = "domain"

    actual = rewriting.Walk([unwrap]).visit(testee)

    assert actual.location == LOC_B
    assert actual.annex.domain == "child_domain"


def test_input_not_modified():
    child = im.ref("b")
    child.annex.other = "other"
    testee = im.call("wrap")(child)
    testee.location = LOC_A
    testee.annex.domain = "domain"
    testee = im.make_tuple(testee, im.call("h")(im.call("wrap")(im.call("a")())))
    before, structure = snapshot(testee), copy.deepcopy(testee)

    actual = rewriting.Walk([unwrap, rename_a]).visit(testee)

    assert actual == im.make_tuple("b", im.call("h")(im.call("renamed")()))
    assert vars(actual.args[0].annex) == {"other": "other", "domain": "domain"}
    assert actual.args[0].location == LOC_A
    assert testee == structure
    assert snapshot(testee) == before
    assert vars(child.annex) == {"other": "other"}


def test_first_matching_rule_wins():
    def f_to_h(node: itir.FunCall) -> itir.Expr | None:
        return im.call("h")(*node.args) if cpm.is_call_to(node, "f") else None

    assert rewriting.Walk([f_to_g, f_to_h]).visit(im.call("f")("a")) == im.call("g")("a")
    assert rewriting.Walk([f_to_h, f_to_g]).visit(im.call("f")("a")) == im.call("h")("a")


def test_order_of_rules_and_children():
    seen = []

    def before(node: itir.FunCall) -> None:
        seen.append(("before", str(node)))

    def after(node: itir.FunCall) -> None:
        seen.append(("after", str(node)))

    rewriting.Walk([after], before_children=[before]).visit(im.call("f")(im.call("a")()))

    assert seen == [
        ("before", "f(a())"),
        ("before", "a()"),
        ("after", "a()"),
        ("after", "f(a())"),
    ]


def test_before_children_repeated_before_descending():
    visited = []

    def record(node: itir.FunCall) -> None:
        visited.append(str(node))

    testee = im.call("wrap")(im.call("wrap")(im.call("b")()))
    assert rewriting.Walk([record], before_children=[unwrap]).visit(testee) == im.call("b")()
    assert visited == ["b()"]


def test_before_children_retried_after_child_changed():
    def unwrap_g(node: itir.FunCall) -> itir.Expr | None:
        if cpm.is_call_to(node, "wrap") and cpm.is_call_to(node.args[0], "g"):
            return node.args[0]
        return None

    walk = rewriting.Walk([f_to_g], before_children=[unwrap_g])
    actual = walk.visit(im.call("wrap")(im.call("f")("a")))
    assert actual == im.call("g")("a")
    assert walk.visit(actual) is actual


def test_new_children_are_walked():
    def nest(node: itir.FunCall) -> itir.Expr | None:
        return im.call("h")(im.call("h")(im.call("a")())) if cpm.is_call_to(node, "f") else None

    actual = rewriting.Walk([nest, rename_a]).visit(im.call("f")())
    assert actual == im.call("h")(im.call("h")(im.call("renamed")()))


def test_settled_subtrees_not_revisited():
    calls = []

    def record(node: itir.FunCall) -> None:
        calls.append(node)

    walk = rewriting.Walk([record, rename_a])
    result = walk.visit(im.call("f")(im.call("a")(), "b"))
    calls.clear()
    assert walk.visit(result) is result
    assert calls == []


def test_not_converging():
    with pytest.raises(RuntimeError, match=r"f_to_g, g_to_f"):
        rewriting.Walk([f_to_g, g_to_f]).visit(im.call("f")("a"))


def test_rewrite_limit():
    def nested(depth: int) -> itir.Expr:
        node = im.ref("b")
        for _ in range(depth):
            node = im.call("wrap")(node)
        return node

    walk = rewriting.Walk([], before_children=[unwrap])
    assert walk.visit(nested(rewriting._MAX_REWRITES_PER_NODE)) == im.ref("b")
    with pytest.raises(RuntimeError, match="did not converge"):
        walk.visit(nested(rewriting._MAX_REWRITES_PER_NODE + 1))
