# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next import common, utils
from gt4py.next.type_system import type_specifications as ts
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.transforms import dead_code_elimination, infer_domain
from gt4py.next.iterator.type_system import inference as type_inference

from next_tests.unit_tests.iterator_tests.transforms_tests.utils import metadata

TDim = common.Dimension(value="TDim")
int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
field_type = ts.FieldType(dims=[TDim], dtype=int_type)


def program_factory(expr: itir.Expr) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("inp1", field_type),
            im.sym("inp2", field_type),
            im.sym("out", field_type),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                target=im.ref("out"),
                domain=im.domain(common.GridType.CARTESIAN, {TDim: (0, 1)}),
            )
        ],
    )


@pytest.mark.parametrize(
    "input,expected",
    [
        (im.let("val", "inp1")(im.if_(True, "val", "inp2")), im.ref("inp1")),
        (im.let("val", "inp1")(im.if_(im.and_(True, True), "val", "inp2")), im.ref("inp1")),
    ],
)
def test_let_constant_foldable_if(
    input: itir.Expr, expected: itir.Expr, uids: utils.IDGeneratorPool
):
    input_program = program_factory(input)
    inlined = dead_code_elimination.dead_code_elimination(
        input_program, offset_provider_type={}, uids=uids
    )
    assert inlined == program_factory(expected)


def test_constant_exposed_by_inlining_lambda_args(uids: utils.IDGeneratorPool):
    # `f(1)` only becomes a call to a lambda after inlining `f`, so `m` is replaced by `1` only
    # when inlining the lambda arguments, after constant folding
    testee = im.let(
        "f",
        im.lambda_("m")(
            im.let("tmp", im.op_as_fieldop("plus")("inp1", "inp2"))(
                im.if_(im.eq("m", 1), "inp1", im.op_as_fieldop("plus")("tmp", "tmp"))
            )
        ),
    )(im.call("f")(1))
    actual = dead_code_elimination.dead_code_elimination(
        program_factory(testee), offset_provider_type={}, uids=uids
    )
    assert actual == program_factory(im.ref("inp1"))


def test_constant_exposed_by_collapse_tuple(uids: utils.IDGeneratorPool):
    testee = im.let("tmp", im.op_as_fieldop("plus")("inp1", "inp2"))(
        im.if_(
            im.tuple_get(0, im.make_tuple(True, False)),
            "inp1",
            im.op_as_fieldop("plus")("tmp", "tmp"),
        )
    )
    actual = dead_code_elimination.dead_code_elimination(
        program_factory(testee), offset_provider_type={}, uids=uids
    )
    assert actual == program_factory(im.ref("inp1"))


def test_idempotent(uids: utils.IDGeneratorPool):
    # the unused tuple element is only removed by `CollapseTuple`, the let it leaves by `inline_and_fold`
    testee = im.let("t", im.make_tuple(im.op_as_fieldop("plus")("inp1", "inp2"), "inp2"))(
        im.let("f", im.lambda_("x")(im.op_as_fieldop("minus")("x", im.tuple_get(1, "t"))))(
            im.op_as_fieldop("plus")(im.call("f")("inp1"), im.call("f")(im.tuple_get(1, "t")))
        )
    )
    once = dead_code_elimination.dead_code_elimination(
        program_factory(testee), offset_provider_type={}, uids=uids
    )
    twice = dead_code_elimination.dead_code_elimination(once, offset_provider_type={}, uids=uids)
    assert "make_tuple" not in str(once) and "inp1 + inp2" not in str(once)
    assert twice is once


def test_unchanged_program_is_returned(uids: utils.IDGeneratorPool):
    # `minus` is replaced while folding constants
    program = program_factory(im.op_as_fieldop("minus")("inp1", "inp2"))
    expected = metadata(program)
    result = dead_code_elimination.dead_code_elimination(
        program, offset_provider_type={}, uids=uids
    )
    assert result is program
    assert metadata(program) == expected


def test_folding_in_second_round(uids: utils.IDGeneratorPool):
    testee = im.as_fieldop(
        im.lambda_("a", "b")(
            im.maximum(
                im.plus(im.call("neg")(im.deref("a")), im.deref("b")),
                im.minus(im.deref("b"), im.deref("a")),
            )
        )
    )("inp1", "inp2")
    once = dead_code_elimination.dead_code_elimination(
        program_factory(testee), offset_provider_type={}, uids=uids
    )
    assert "maximum" not in str(once.body[0].expr.fun.args[0].expr.fun)
    twice = dead_code_elimination.dead_code_elimination(once, offset_provider_type={}, uids=uids)
    assert twice is once


def test_shared_argument_gets_two_domains(uids: utils.IDGeneratorPool):
    condition = im.domain(common.GridType.CARTESIAN, {TDim: (itir.InfinityLiteral.NEGATIVE, 5)})
    testee = program_factory(im.let("x", "inp1")(im.concat_where(condition, "x", "x")))
    testee.body[0].domain = im.domain(common.GridType.CARTESIAN, {TDim: (0, 10)})
    program = dead_code_elimination.dead_code_elimination(
        testee, offset_provider_type={}, uids=uids
    )
    program = infer_domain.infer_program(program, offset_provider={})
    _, true_branch, false_branch = program.body[0].expr.args
    assert true_branch == false_branch == im.ref("inp1")
    assert [str(branch.annex.domain.as_expr()) for branch in (true_branch, false_branch)] == [
        str(im.domain(common.GridType.CARTESIAN, {TDim: range_})) for range_ in ((0, 5), (5, 10))
    ]


@pytest.mark.parametrize("length", [13, 30])
def test_chain_of_conditions(length):
    # each condition is only known after the tuple of the previous one was removed
    expr = im.tuple_get(1, f"t{length}")
    for i in reversed(range(length)):
        previous = im.tuple_get(1, f"t{i}")
        expr = im.let(
            f"t{i + 1}",
            im.if_(
                im.tuple_get(0, f"t{i}"),
                im.make_tuple(True, im.op_as_fieldop("plus")(previous, "inp2")),
                im.make_tuple(False, "inp2"),
            ),
        )(expr)
    program = program_factory(im.let("t0", im.make_tuple(True, "inp1"))(expr))
    result = dead_code_elimination.dead_code_elimination(
        program, uids=utils.IDGeneratorPool(), offset_provider_type={}
    )

    expected = im.ref("inp1")
    for _ in range(length):
        expected = im.op_as_fieldop("plus")(expected, "inp2")
    assert result == program_factory(expected)


def test_type_of_iterator_with_dead_use():
    stencil = im.lambda_("it")(im.let("unused", im.deref("it"))(1))
    program = type_inference.infer(
        program_factory(
            im.tuple_get(1, im.make_tuple(im.as_fieldop(stencil)("inp1"), "inp2")),
        ),
        offset_provider_type={},
    )
    result = dead_code_elimination.dead_code_elimination(
        program, uids=utils.IDGeneratorPool(), offset_provider_type={}
    )
    assert result == program_factory(im.ref("inp2"))
