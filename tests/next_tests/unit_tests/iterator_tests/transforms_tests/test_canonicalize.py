# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import (
    canonicalize as canonicalize_module,
    prune_empty_concat_where,
)
from gt4py.next.iterator.transforms.canonicalize import canonicalize
from gt4py.next.type_system import type_specifications as ts


IDim = common.Dimension("IDim")
KDim = common.Dimension("KDim", kind=common.DimensionKind.VERTICAL)
NEG_INF, POS_INF = itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE

float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
ik_field = ts.FieldType(dims=[IDim, KDim], dtype=float_type)


def domain(k_start, k_stop) -> itir.FunCall:
    return im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (k_start, k_stop)})


def k_domain(start, stop) -> itir.FunCall:
    return im.domain(common.GridType.CARTESIAN, {KDim: (start, stop)})


def program(expr: itir.Expr, stmt_domain: itir.Expr | None = None) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("a", ik_field),
            im.sym("b", ik_field),
            im.sym("i", ts.FieldType(dims=[IDim], dtype=float_type)),
            im.sym("off", ts.FieldType(dims=[IDim, KDim], dtype=int_type)),
            im.sym("scalar", float_type),
            im.sym("n", int_type),
            im.sym("out", ik_field),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=domain(3, 9) if stmt_domain is None else stmt_domain,
                target=im.ref("out"),
            )
        ],
    )


def run(testee: itir.Program) -> itir.Program:
    return canonicalize(
        testee, offset_provider={}, symbolic_domain_sizes=None, uids=utils.IDGeneratorPool()
    )


def maps(node: itir.Node) -> list[itir.FunCall]:
    return [
        n
        for n in node.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_applied_as_fieldop(n)
    ]


def inferred_domains(node: itir.Node) -> list:
    return [
        getattr(n.annex, "domain", None) for n in node.pre_walk_values().if_isinstance(itir.Expr)
    ]


def snapshot(node: itir.Node) -> list:
    """Everything `==` ignores."""
    return [
        (n, n.type, n.location, dict(vars(n.annex)))
        for n in node.pre_walk_values().if_isinstance(itir.Node)
    ]


plus = im.op_as_fieldop("plus")
times = im.op_as_fieldop("multiplies")
increment = im.as_fieldop(im.lambda_("it")(im.plus(im.deref("it"), 1.0)))
increment_on_domain = im.as_fieldop(im.lambda_("it")(im.plus(im.deref("it"), 1.0)), domain(3, 9))
shift_k = im.as_fieldop(im.lambda_("it")(im.deref(im.shift(im.cartesian_offset(KDim), 1)("it"))))
read_at = im.as_fieldop(
    im.lambda_("it", "o")(im.deref(im.shift(im.cartesian_offset(KDim), im.deref("o"))("it")))
)
scan_stencil = im.scan(im.lambda_("carry", "it")(im.plus("carry", im.deref("it"))), True, 0.0, KDim)


def scan(range_: itir.Expr) -> itir.Expr:
    return im.as_fieldop(scan_stencil, range_)


scan_at = im.as_fieldop(
    im.scan(
        im.lambda_("carry", "it", "o")(
            im.plus("carry", im.deref(im.shift(im.cartesian_offset(KDim), im.deref("o"))("it")))
        ),
        True,
        0.0,
        KDim,
    ),
    k_domain(0, 9),
)


# on levels 3 to 8 neither of the regions selects `x`
exposed_dead_binding = im.let("x", scan(k_domain(0, 9))("a"))(
    plus(im.concat_where(k_domain(NEG_INF, 3), "x", "b"), im.concat_where(k_domain(3, 9), "a", "x"))
)

PROGRAMS = {
    "map": increment(increment("a")),
    "scan": plus(scan(k_domain(0, 9))(increment("a")), "b"),
    "scan_with_full_domain": scan(domain(0, 9))("a"),
    "broadcast": plus(im.broadcast("i", [IDim, KDim]), "a"),
    "field_by_domain": increment_on_domain("scalar"),
    "shifted": shift_k(shift_k(increment("a"))),
    "nested_shift_after_inlining": im.as_fieldop(
        im.lambda_("it")(
            im.let("s", im.shift(im.cartesian_offset(KDim), 1)("it"))(
                im.deref(im.shift(im.cartesian_offset(IDim), 1)("s"))
            )
        )
    )("a"),
    "regions": im.concat_where(k_domain(NEG_INF, 5), increment("a"), shift_k("b")),
    "bounded_region": im.concat_where(k_domain(4, 5), increment("a"), "b"),
    "exposed_dead_binding": exposed_dead_binding,
    "bound_shared_inside": im.let("z", increment("a"))(
        im.let("start", im.plus("n", 1))(
            plus(scan(k_domain("start", 9))("z"), scan(k_domain("start", 9))("z"))
        )
    ),
    "bound_shared_outside": im.let("start", im.plus("n", 1))(
        im.let("z", increment("a"))(
            plus(scan(k_domain("start", 9))("z"), scan(k_domain("start", 9))("z"))
        )
    ),
    "domain_shared": im.let("z", increment("a"))(
        im.let("d", domain(0, 9))(
            plus(scan("d")("z"), im.as_fieldop("deref", "d")("z")),
        )
    ),
    "domain_as_function_argument": im.let(
        "f", im.lambda_("d", "x")(plus(scan("d")("x"), scan("d")("x")))
    )(im.call("f")(domain(0, 9), "a")),
    "domain_in_tuple": scan(im.tuple_get(0, im.make_tuple(k_domain(0, 9), k_domain(1, 9))))("a"),
    "dynamic_read": read_at(increment("a"), "off"),
    "two_dynamic_reads": im.let("c", times("a", "b"))(
        plus(read_at("c", "off"), read_at("c", im.op_as_fieldop("plus")("off", 1)))
    ),
    "dynamic_read_of_scaled_field": read_at(times("a", im.plus("scalar", 1.0)), "off"),
    "dynamic_read_of_field_scaled_by_shared_scalar": im.let("s", im.plus("scalar", 1.0))(
        im.let("c", times("a", "s"))(plus(read_at("c", "off"), times("c", "s")))
    ),
    "dynamic_read_by_scan": scan_at(times("a", "b"), "off"),
    "dynamic_read_by_scan_and_map": im.let("c", times("a", "b"))(plus(scan_at("c", "off"), "c")),
    # `b` is the name of a parameter, but the value read is computed
    "dynamic_read_of_shadowing_name": im.let("b", times("a", "b"))(plus(read_at("b", "off"), "b")),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_second_call_changes_nothing(name):
    testee = program(PROGRAMS[name])
    before = copy.deepcopy(snapshot(testee))

    once = run(testee)
    twice = run(once)

    assert snapshot(testee) == before
    assert twice == once
    assert inferred_domains(twice) == inferred_domains(once)
    assert all(len(node.fun.args) == 2 for node in maps(once))


def test_shift_nested_after_inlining_is_flattened():
    actual = run(program(PROGRAMS["nested_shift_after_inlining"]))

    ((stencil, _),) = (node.fun.args for node in maps(actual))
    i_off, k_off = im.cartesian_offset(IDim), im.cartesian_offset(KDim)
    assert stencil == im.lambda_("it")(
        im.deref(
            im.call(
                im.call("shift")(k_off, im.ensure_offset_index(1), i_off, im.ensure_offset_index(1))
            )("it")
        )
    )


def test_region_bound_is_folded():
    region = im.less_equal(im.axis_literal(KDim), 4)

    actual = run(program(im.concat_where(region, "a", "b")))

    assert actual.body[0].expr == im.concat_where(k_domain(NEG_INF, 5), "a", "b")


def test_binding_unused_after_pruning_is_removed():
    actual = run(program(exposed_dead_binding))

    expected = im.op_as_fieldop("plus", domain(3, 9))("b", "a")
    assert actual.body[0].expr == expected


@pytest.mark.parametrize(
    "name", ["bound_shared_inside", "bound_shared_outside", "domain_shared", "scan"]
)
def test_scan_range_is_kept(name):
    actual = run(program(PROGRAMS[name]))

    start = im.plus("n", 1) if name.startswith("bound") else 0
    scans = [node for node in maps(actual) if cpm.is_applied_scan(node)]
    assert len(scans) > 0
    assert all(node.fun.args[1] == domain(start, 9) for node in scans)


def test_region_of_unread_scan_is_pruned():
    testee = im.concat_where(k_domain(NEG_INF, 3), scan(k_domain(0, 9))("a"), "b")

    assert run(program(testee)).body[0].expr == im.ref("b")


def test_producer_behind_dynamically_read_producer_has_domain():
    testee = im.let("c", times("a", "b"))(
        im.let("d", plus("c", "c"))(plus(read_at("d", "off"), plus("d", "c")))
    )

    actual = run(program(testee))

    assert all(len(node.fun.args) == 2 for node in maps(actual))


@pytest.mark.parametrize("shared", [True, False])
def test_producer_of_two_dynamic_reads_has_domain(shared):
    def readers(producer):
        return plus(read_at(producer, "off"), read_at(producer, im.op_as_fieldop("plus")("off", 1)))

    producer = times("a", "b")
    testee = im.let("c", producer)(readers("c")) if shared else readers(producer)

    actual = run(program(testee))

    assert all(len(node.fun.args) == 2 for node in maps(actual))
    multiplications = (
        actual.pre_walk_values().filter(lambda node: cpm.is_ref_to(node, "multiplies")).to_list()
    )
    assert len(multiplications) == 2


def test_other_reads_of_dynamically_read_value_are_not_altered():
    testee = im.let("c", times("a", "b"))(plus(read_at("c", "off"), plus("c", shift_k("c"))))

    (let,) = [
        node
        for node in run(program(testee)).pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_let(node) and cpm.is_applied_as_fieldop(node.args[0])
    ]
    assert let.args[0].fun.args[0] == times("a", "b").fun.args[0]


def test_chain_of_shared_dynamically_read_values_grows_linearly():
    def size(length: int) -> int:
        testee = plus(read_at(f"c{length}", "off"), f"c{length}")
        for i in reversed(range(length)):
            testee = im.let(f"c{i + 1}", plus(f"c{i}", times("b", f"c{i}")))(testee)
        testee = im.let("c0", plus("a", "b"))(testee)
        return len(run(program(testee)).pre_walk_values().if_isinstance(itir.Node).to_list())

    sizes = [size(length) for length in (2, 4, 6)]

    assert sizes[2] - sizes[1] == sizes[1] - sizes[0]


def test_conditional_scan_domain_raises():
    domain_ = im.if_(im.less("n", 3), k_domain(0, 9), k_domain(1, 9))

    with pytest.raises(ValueError, match="domain of a scan must be a call"):
        run(program(scan(domain_)("a")))


def test_dynamically_read_scan_keeps_its_name():
    testee = im.let("s", scan(k_domain(0, 9))("a"))(plus("s", read_at("s", "off")))

    actual = run(program(testee))

    assert len([node for node in maps(actual) if cpm.is_applied_scan(node)]) == 1


@pytest.mark.parametrize("first_region_stop", [3, 5])  # the first one is pruned
def test_loop_returns_program_without_domains(first_region_stop):
    testee = im.concat_where(k_domain(NEG_INF, first_region_stop), increment("a"), increment("b"))
    testee = program(plus(testee, im.concat_where(k_domain(NEG_INF, 7), increment("a"), "b")))

    result, inferred = canonicalize_module._loop(
        testee,
        canonicalize_module._groups(uids=utils.IDGeneratorPool(), offset_provider_type={}),
        offset_provider={},
        symbolic_domain_sizes=None,
    )

    assert all(domain is None for domain in inferred_domains(result))
    assert all(len(node.fun.args) == 1 for node in maps(result))
    assert all(len(node.fun.args) == 2 for node in maps(inferred))


def test_groups_undoing_each_other(monkeypatch):
    def rename(new_id):
        return lambda program: itir.Program(
            id=new_id,
            function_definitions=[],
            params=program.params,
            declarations=[],
            body=program.body,
        )

    monkeypatch.setattr(
        canonicalize_module,
        "_groups",
        lambda **kwargs: {"do": rename("foo"), "undo": rename("bar"), "idle": lambda p: p},
    )

    with pytest.raises(RuntimeError, match="30 sweeps.*: (do, undo, )+do, undo\\."):
        run(program(im.ref("a")))


def test_pruning_never_ends(monkeypatch):
    def swap_inputs(testee, **kwargs):
        (stmt,) = testee.body
        return program(im.ref("b" if stmt.expr == im.ref("a") else "a"))

    monkeypatch.setattr(prune_empty_concat_where, "prune_empty_concat_where", swap_inputs)

    with pytest.raises(RuntimeError, match="'prune_empty_concat_where'.*10 domain inferences"):
        run(program(im.ref("a")))
