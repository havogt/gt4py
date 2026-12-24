# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.inline_scan_domains import inline_scan_domains
from gt4py.next.type_system import type_specifications as ts


IDim = common.Dimension("IDim")
KDim = common.Dimension("KDim", kind=common.DimensionKind.VERTICAL)
int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
float_ik_field = ts.FieldType(dims=[IDim, KDim], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64))
scan = im.scan(im.lambda_("carry", "it")(im.plus("carry", im.deref("it"))), True, 0.0, KDim)


def _program(expr: itir.Expr) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("inp", float_ik_field),
            im.sym("n", int_type),
            im.sym("out", float_ik_field),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.domain(common.GridType.CARTESIAN, {IDim: (0, 5), KDim: (2, 9)}),
                target=im.ref("out"),
            )
        ],
    )


def _k_domain(start: itir.Expr | str, stop: itir.Expr | str | int) -> itir.FunCall:
    return im.domain(common.GridType.CARTESIAN, {KDim: (start, stop)})


def test_inline_bound_through_lets():
    # `let shifted = inp + 1 in let start = n + 1 in let s = start in scan[s, 9](shifted)`
    shifted = im.as_fieldop(im.lambda_("it")(im.plus(im.deref("it"), 1.0)))("inp")
    testee = im.let("shifted", shifted)(
        im.let("start", im.plus("n", 1))(
            im.let("s", "start")(im.as_fieldop(scan, _k_domain("s", 9))("shifted"))
        )
    )
    expected = im.let("shifted", shifted)(
        im.as_fieldop(scan, _k_domain(im.plus("n", 1), 9))("shifted")
    )

    assert inline_scan_domains(_program(testee)).body[0].expr == expected


def test_inline_let_bound_domain():
    testee = im.let("d", _k_domain("n", 9))(im.as_fieldop(scan, "d")("inp"))
    expected = im.as_fieldop(scan, _k_domain("n", 9))("inp")

    assert inline_scan_domains(_program(testee)).body[0].expr == expected


def test_keep_lets_not_in_scan_domains():
    testee = im.let("start", im.plus("n", 1))(
        im.plus(im.as_fieldop(scan, _k_domain("n", 9))("inp"), "start")
    )

    assert inline_scan_domains(_program(testee)).body[0].expr == testee


def test_inline_bound_without_capture():
    # the bound `n` is inlined below a parameter named `n`
    testee = im.let("start", "n")(
        im.call(im.lambda_("n")(im.as_fieldop(scan, _k_domain("start", 9))("n")))("inp")
    )

    actual = inline_scan_domains(_program(testee)).body[0].expr

    assert actual.fun.expr.fun.args[1] == _k_domain("n", 9)
    assert actual.fun.params[0].id != "n"


def test_keep_other_binding_of_same_name():
    # `start` is a bound of the scan in the first operand, but a field in the second one
    product = im.op_as_fieldop("multiplies")
    field = im.let("start", product("inp", "inp"))(product("start", "start"))
    testee = im.op_as_fieldop("plus")(
        im.let("start", im.plus("n", 1))(im.as_fieldop(scan, _k_domain("start", 9))("inp")), field
    )
    expected = im.op_as_fieldop("plus")(
        im.as_fieldop(scan, _k_domain(im.plus("n", 1), 9))("inp"), field
    )

    assert inline_scan_domains(_program(testee)).body[0].expr == expected


def test_keep_shadowed_binding():
    product = im.op_as_fieldop("multiplies")("inp", "inp")
    testee = im.let("start", product)(
        im.op_as_fieldop("plus")(
            "start",
            im.let("start", im.plus("n", 1))(im.as_fieldop(scan, _k_domain("start", 9))("inp")),
        )
    )
    expected = im.let("start", product)(
        im.op_as_fieldop("plus")("start", im.as_fieldop(scan, _k_domain(im.plus("n", 1), 9))("inp"))
    )

    assert inline_scan_domains(_program(testee)).body[0].expr == expected


def test_keep_binding_with_name_of_parameter():
    # the bound `n` is a parameter of the program
    testee = im.op_as_fieldop("plus")(
        im.as_fieldop(scan, _k_domain("n", 9))("inp"),
        im.let("n", im.op_as_fieldop("multiplies")("inp", "inp"))(
            im.op_as_fieldop("plus")("n", "n")
        ),
    )

    assert inline_scan_domains(_program(testee)).body[0].expr == testee


def test_inline_bound_of_shared_node_in_different_scopes():
    # the same node refers to a different `start` in each operand
    shared = im.let("s", im.plus("start", 1))(im.as_fieldop(scan, _k_domain("s", 9))("inp"))
    testee = im.op_as_fieldop("plus")(
        im.let("start", im.plus("n", 2))(shared), im.let("start", im.plus("n", 3))(shared)
    )
    expected = im.op_as_fieldop("plus")(
        *(
            im.as_fieldop(scan, _k_domain(im.plus(im.plus("n", offset), 1), 9))("inp")
            for offset in (2, 3)
        )
    )

    assert inline_scan_domains(_program(testee)).body[0].expr == expected
