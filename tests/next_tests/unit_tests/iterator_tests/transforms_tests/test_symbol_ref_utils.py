# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.symbol_ref_utils import (
    CountSymbolRefs,
    collect_all_names,
    get_user_defined_symbols,
)
from gt4py.next.type_system import type_specifications as ts


def test_get_user_defined_symbols():
    domain = itir.FunCall(fun=itir.SymRef(id="cartesian_domain"), args=[])
    ir = itir.Program(
        id="foo",
        function_definitions=[],
        params=[itir.Sym(id="target_symbol")],
        declarations=[],
        body=[
            itir.SetAt(
                expr=itir.Lambda(params=[itir.Sym(id="foo")], expr=itir.SymRef(id="foo")),
                domain=domain,
                target=itir.SymRef(id="target_symbol"),
            )
        ],
    )
    testee = ir.annex.symtable
    actual = get_user_defined_symbols(testee)
    assert actual == {"target_symbol"}


def test_collect_symbol_refs():
    ...
    # TODO: Test collect_symbol_refs


def test_count_symbol_refs_scopes():
    # `x` is bound in the lambda, but free in the argument
    testee = im.let("x", im.plus("x", "y"))(im.lambda_("y")(im.call("f")("x", "y", "z")))
    assert CountSymbolRefs.apply(testee) == {"x": 1, "y": 1, "f": 1, "z": 1}
    assert CountSymbolRefs.apply(testee, ["x", "z", "unused"]) == {"x": 1, "z": 1}
    assert CountSymbolRefs.apply([testee, im.ref("z")], ignore_builtins=False) == {
        "x": 1,
        "plus": 1,
        "y": 1,
        "f": 1,
        "z": 2,
    }


def test_count_symbol_refs_as_ref():
    int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
    counts = CountSymbolRefs.apply(im.plus(im.ref("a", int_type), "a"), as_ref=True)
    assert counts == {im.ref("a"): 2}
    ((ref, _),) = counts.items()
    assert ref.type == int_type


def test_collect_all_names():
    testee = im.let("x", im.plus("x", "y"))(im.lambda_("z")(im.call("f")("x", 1)))
    assert collect_all_names(testee) == ({"plus", "x", "y", "f"}, {"x", "z"})
