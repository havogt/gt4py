# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import apply_common_transforms, apply_fieldview_transforms
from gt4py.next.type_system import type_specifications as ts

IDim = common.Dimension("IDim")
KDim = common.Dimension("KDim", kind=common.DimensionKind.VERTICAL)
FLOAT64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
IK_FIELD = ts.FieldType(dims=[IDim, KDim], dtype=FLOAT64)
K_FIELD = ts.FieldType(dims=[KDim], dtype=FLOAT64)


def _program(fundef: itir.FunctionDefinition, expr: itir.Expr) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[fundef],
        params=[im.sym("a", IK_FIELD), im.sym("b", K_FIELD), im.sym("out", IK_FIELD)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.domain(common.GridType.CARTESIAN, {IDim: (0, 3), KDim: (0, 4)}),
                target=im.ref("out"),
            )
        ],
    )


@pytest.mark.parametrize("transform", [apply_common_transforms, apply_fieldview_transforms])
def test_function_called_with_different_types(transform):
    fundef = itir.FunctionDefinition(
        id="f", params=[im.sym("x")], expr=im.op_as_fieldop("plus")("x", "x")
    )
    testee = _program(fundef, im.op_as_fieldop("plus")(im.call("f")("a"), im.call("f")("b")))

    transform(testee, offset_provider={})


@pytest.mark.parametrize("transform", [apply_common_transforms, apply_fieldview_transforms])
def test_expression_only_used_in_branch_removed_by_static_argument(transform):
    fundef = itir.FunctionDefinition(
        id="f",
        params=[im.sym("x"), im.sym("flag")],
        expr=im.let("tmp", im.op_as_fieldop("plus")("x", "x"))(
            im.if_("flag", im.op_as_fieldop("multiplies")("tmp", "tmp"), "x")
        ),
    )

    actual = transform(_program(fundef, im.call("f")("a", False)), offset_provider={})

    assert "plus" not in str(actual)
    assert "+" not in str(actual)
