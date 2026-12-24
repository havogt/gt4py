# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import pytest

from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.merge_let import MergeLet


def test_merge():
    testee = im.let("a", "x")(im.let("b", "y")(im.plus("a", "b")))
    expected = im.let(("a", "x"), ("b", "y"))(im.plus("a", "b"))
    assert MergeLet().visit(testee) == expected


# the name of a builtin is an ordinary name if it is bound
@pytest.mark.parametrize("name", ["a", "log"])
def test_inner_arg_uses_outer_param(name):
    testee = im.let(name, "x")(im.let("b", im.plus(name, name))(im.plus(name, "b")))
    assert MergeLet().visit(testee) == testee
