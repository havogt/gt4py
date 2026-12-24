# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from gt4py.next import common, constructors
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import pass_manager
from gt4py.next.iterator.transforms.place_halo_exchanges import Chain, HaloDescription
from gt4py.next.type_system import type_specifications as ts


Cell = common.Dimension("Cell")
Edge = common.Dimension("Edge")
C2EDim = common.Dimension("C2E", kind=common.DimensionKind.LOCAL)
E2CDim = common.Dimension("E2C", kind=common.DimensionKind.LOCAL)

float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
EDGE_FIELD = ts.FieldType(dims=[Edge], dtype=float64)
CELL_FIELD = ts.FieldType(dims=[Cell], dtype=float64)

OFFSET_PROVIDER = {
    "C2E": constructors.as_connectivity(
        domain={Cell: 6, C2EDim: 2},
        codomain=Edge,
        data=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]], dtype=np.int32),
    ),
    "E2C": constructors.as_connectivity(
        domain={Edge: 7, E2CDim: 2},
        codomain=Cell,
        data=np.array([[0, 0], [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 5]], dtype=np.int32),
    ),
}


def _domain() -> domain_utils.SymbolicDomain:
    return domain_utils.SymbolicDomain.from_expr(
        im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 4), Edge: (0, 4)})
    )


def _halo() -> HaloDescription:
    return HaloDescription(
        is_available=lambda name, chain: len(chain) <= 1,
        owned_domains=_domain().ranges,
    )


def _program(expr: itir.Expr) -> itir.Program:
    domain = im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 2)})
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("a", EDGE_FIELD),
            im.sym("b", CELL_FIELD),
            im.sym("out", CELL_FIELD),
        ],
        declarations=[],
        body=[itir.SetAt(expr=expr, domain=domain, target=im.ref("out"))],
    )


def _stencil(constant: float, *steps: str | None) -> Callable[..., itir.FunCall]:
    args = [f"a{i}" for i in range(len(steps))]
    result: itir.Expr = im.literal_from_value(constant)
    for arg, step in zip(args, steps, strict=True):
        result = im.plus(result, im.deref(arg if step is None else im.shift(step, 0)(arg)))
    return im.as_fieldop(im.lambda_(*args)(result))


def _chain_program() -> itir.Program:
    return _program(_stencil(3.0, "C2E")(_stencil(2.0, "E2C")(_stencil(1.0, "C2E")("a"))))


def _run_driver(
    driver: str,
    program: itir.Program,
    halo: HaloDescription | None,
    extract_temporaries: bool = False,
) -> itir.Program:
    if driver == "common":
        return pass_manager.apply_common_transforms(
            program,
            offset_provider=OFFSET_PROVIDER,
            halo=halo,
            extract_temporaries=extract_temporaries,
        )
    assert driver == "fieldview"
    return pass_manager.apply_fieldview_transforms(
        program, offset_provider=OFFSET_PROVIDER, halo=halo
    )


def _exchanges(program: itir.Program) -> list[itir.FunCall]:
    return [
        node
        for node in program.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_call_to(node, "halo_exchange")
    ]


def _extent(exchange: itir.FunCall) -> list[Chain]:
    return [tuple(offset.value for offset in chain.args) for chain in exchange.args[1].args]


def _assert_arguments_owned(program: itir.Program) -> None:
    owned = _domain().ranges
    declarations = {declaration.id: declaration for declaration in program.declarations}
    for exchange in _exchanges(program):
        arg = exchange.args[0]
        if isinstance(arg, itir.SymRef):
            domain_expr = declarations[arg.id].domain
        else:
            assert cpm.is_applied_as_fieldop(arg)
            assert isinstance(arg.fun, itir.FunCall) and len(arg.fun.args) == 2
            domain_expr = arg.fun.args[1]
        domain = domain_utils.SymbolicDomain.from_expr(domain_expr)
        for dim, range_ in domain.ranges.items():
            if dim.kind == common.DimensionKind.HORIZONTAL:
                assert range_ == owned[dim]


@pytest.mark.parametrize(
    ("driver", "extract_temporaries"),
    [("common", False), ("common", True), ("fieldview", False)],
)
def test_chain_exchanges_survive_driver(driver: str, extract_temporaries: bool) -> None:
    result = _run_driver(driver, _chain_program(), _halo(), extract_temporaries)
    exchanges = _exchanges(result)
    assert sorted(_extent(exchange) for exchange in exchanges) == [
        [("C2E",)],
        [("E2C",)],
    ]
    _assert_arguments_owned(result)


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_exchange_in_empty_concat_where_branch_survives(driver: str) -> None:
    condition = im.domain(common.GridType.UNSTRUCTURED, {Edge: (4, itir.InfinityLiteral.POSITIVE)})
    testee = _program(
        _stencil(3.0, "C2E")(
            im.concat_where(condition, _stencil(1.0, "E2C")("b"), _stencil(2.0, None)("a"))
        )
    )
    result = _run_driver(driver, testee, _halo())
    (exchange,) = _exchanges(result)
    assert _extent(exchange) == [("C2E",)]
    _assert_arguments_owned(result)


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_value_read_twice_is_exchanged_once(driver: str) -> None:
    def shared(param: str) -> itir.Expr:
        return im.as_fieldop(im.lambda_(param)(im.deref(im.shift("E2C", 0)(param))))("b")

    testee = _program(_stencil(2.0, "C2E", "C2E")(shared("x"), shared("y")))
    result = _run_driver(driver, testee, _halo())
    (exchange,) = _exchanges(result)
    assert _extent(exchange) == [("C2E",)]
    _assert_arguments_owned(result)


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_no_halo_description_inserts_no_exchange(driver: str) -> None:
    result = _run_driver(driver, _chain_program(), None)
    assert _exchanges(result) == []
