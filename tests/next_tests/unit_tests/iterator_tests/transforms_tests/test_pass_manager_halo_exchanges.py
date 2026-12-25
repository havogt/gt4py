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
K = common.Dimension("K", kind=common.DimensionKind.VERTICAL)
C2EDim = common.Dimension("C2E", kind=common.DimensionKind.LOCAL)
E2CDim = common.Dimension("E2C", kind=common.DimensionKind.LOCAL)

float64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
int32 = ts.ScalarType(kind=ts.ScalarKind.INT32)
EDGE_FIELD = ts.FieldType(dims=[Edge], dtype=float64)
CELL_FIELD = ts.FieldType(dims=[Cell], dtype=float64)
EDGE_K_FIELD = ts.FieldType(dims=[Edge, K], dtype=float64)
CELL_K_INT_FIELD = ts.FieldType(dims=[Cell, K], dtype=int32)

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


def _rank_program(stops: tuple[int, int, int], kind: str) -> itir.Program:
    if kind == "inputs":
        args = [im.ref(name) for name in "abc"]
    else:
        assert kind == "computed"
        args = [im.as_fieldop(im.lambda_("y")(im.plus(im.deref("y"), 1.0)))("a")] * 3
    expr = im.make_tuple(
        *(
            im.as_fieldop(
                im.lambda_("x")(
                    im.multiplies_(
                        float(i + 1),
                        im.plus(
                            im.deref(im.shift("C2E", 0)("x")),
                            im.deref(im.shift("C2E", 1)("x")),
                        ),
                    )
                )
            )(arg)
            for i, arg in enumerate(args)
        )
    )
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            *(im.sym(name, EDGE_FIELD) for name in "abc"),
            im.sym("out", ts.TupleType(types=[CELL_FIELD] * 3)),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.make_tuple(
                    *(im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, stop)}) for stop in stops)
                ),
                target=im.ref("out"),
            )
        ],
    )


def _exchange_signatures(program: itir.Program) -> list[tuple[str, tuple[Chain, ...]]]:
    return [(str(exchange.args[0]), tuple(_extent(exchange))) for exchange in _exchanges(program)]


@pytest.mark.parametrize("kind", ["inputs", "computed"])
@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_exchange_statements_are_rank_independent(kind: str, extract_temporaries: bool) -> None:
    halo = HaloDescription(
        is_available=lambda name, chain: name is None and len(chain) <= 1,
        owned_domains=_domain().ranges,
    )
    results = [
        _run_driver(
            "common",
            _rank_program(stops, kind),
            halo,
            extract_temporaries=extract_temporaries,
        )
        for stops in ((2, 4, 2), (2, 2, 2))
    ]
    signatures = [_exchange_signatures(result) for result in results]

    assert signatures[0] == signatures[1]
    assert len(signatures[0]) == (3 if kind == "inputs" else 1)
    assert len(set(signatures[0])) == len(signatures[0])
    for result in results:
        exchange_statements = [
            stmt
            for stmt in result.body
            if isinstance(stmt, itir.SetAt) and cpm.is_call_to(stmt.expr, "halo_exchange")
        ]
        assert len(exchange_statements) == len(_exchanges(result))


def _dynamic_vertical_shift_program() -> itir.Program:
    producer = im.as_fieldop(im.lambda_("x")(im.deref("x")))("a")
    consumer = im.as_fieldop(
        im.lambda_("p", "d")(
            im.plus(
                im.deref(im.shift("C2E", 0)("p")),
                im.deref(
                    im.shift("C2E", 0)(im.shift(im.cartesian_offset(K, K), im.deref("d"))("p"))
                ),
            )
        )
    )
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("a", EDGE_K_FIELD),
            im.sym("d", CELL_K_INT_FIELD),
            im.sym("out", ts.FieldType(dims=[Cell, K], dtype=float64)),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=consumer(producer, "d"),
                domain=im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 4), K: (0, 4)}),
                target=im.ref("out"),
            )
        ],
    )


@pytest.mark.parametrize(
    ("driver", "extract_temporaries"),
    [("common", False), ("common", True), ("fieldview", False)],
)
def test_dynamic_vertical_shift_of_computed_value_without_required_exchange(
    driver: str, extract_temporaries: bool
) -> None:
    result = _run_driver(driver, _dynamic_vertical_shift_program(), _halo(), extract_temporaries)
    assert _exchanges(result) == []


def _dynamic_exchange_halo() -> HaloDescription:
    def is_available(name: str | None, chain: Chain) -> bool:
        if len(chain) > 1:
            return False
        if name == "a" and len(chain) == 1:
            return False
        return True

    return HaloDescription(is_available=is_available, owned_domains=_domain().ranges)


@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_dynamic_vertical_shift_with_exchange_has_unknown_domain(
    extract_temporaries: bool,
) -> None:
    with pytest.raises(NotImplementedError, match=r"unknown domain.*dynamic offset"):
        _run_driver(
            "common",
            _dynamic_vertical_shift_program(),
            _dynamic_exchange_halo(),
            extract_temporaries,
        )


def test_dynamic_vertical_shift_with_exchange_survives_fieldview() -> None:
    result = _run_driver("fieldview", _dynamic_vertical_shift_program(), _dynamic_exchange_halo())
    (exchange,) = _exchanges(result)
    assert _extent(exchange) == [("C2E",)]


@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_value_only_read_by_exchanges(extract_temporaries: bool) -> None:
    def neighbors_of_neighbors(constant: float) -> itir.Expr:
        return _stencil(constant, "E2C")(_stencil(constant, "C2E")("x"))

    testee = _program(
        im.let("x", _stencil(1.0, None)("a"))(
            _stencil(2.0, "C2E", "C2E")(neighbors_of_neighbors(3.0), neighbors_of_neighbors(4.0))
        )
    )
    result = _run_driver("common", testee, _halo(), extract_temporaries)
    signatures = _exchange_signatures(result)
    assert len(signatures) == len(set(signatures)) == 4


@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_scan_read_by_exchange_and_output_is_computed_once(extract_temporaries: bool) -> None:
    scan = im.as_fieldop(im.scan(im.lambda_("s", "x")(im.plus("s", im.deref("x"))), True, 0.0, K))(
        "a"
    )
    lower_levels = im.domain(common.GridType.UNSTRUCTURED, {K: (2, itir.InfinityLiteral.POSITIVE)})
    neighbors_of_neighbors = _stencil(2.0, "E2C")(_stencil(1.0, "C2E")("v"))
    field_type = ts.FieldType(dims=[Edge, K], dtype=float64)
    testee = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a", field_type), im.sym("out", field_type)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.let("v", scan)(
                    _stencil(3.0, None, None)(
                        "v", im.concat_where(lower_levels, neighbors_of_neighbors, "v")
                    )
                ),
                domain=im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 4), K: (0, 4)}),
                target=im.ref("out"),
            )
        ],
    )
    result = _run_driver("common", testee, _halo(), extract_temporaries)
    assert _exchanges(result)
    scans = [
        node
        for node in result.pre_walk_values().if_isinstance(itir.FunCall)
        if cpm.is_applied_as_fieldop(node) and cpm.is_call_to(node.fun.args[0], "scan")
    ]
    assert len(scans) == 1


def _assert_stencils_write_exactly_their_targets(
    stmt: itir.Stmt, declarations: dict[str, itir.Expr]
) -> int:
    """Compare the domains of stencil, statement and temporary, return the number of stencils."""
    if isinstance(stmt, itir.IfStmt):
        return sum(
            _assert_stencils_write_exactly_their_targets(s, declarations)
            for s in (*stmt.true_branch, *stmt.false_branch)
        )
    assert isinstance(stmt, itir.SetAt)

    def elements(expr: itir.Expr, n: int) -> list[itir.Expr]:
        return expr.args if cpm.is_call_to(expr, "make_tuple") else [expr] * n

    exprs = elements(stmt.expr, 1)
    stencils = 0
    for expr, domain, target in zip(
        exprs, elements(stmt.domain, len(exprs)), elements(stmt.target, len(exprs)), strict=True
    ):
        if cpm.is_applied_as_fieldop(expr):
            stencils += 1
            assert expr.fun.args[1] == domain
            if isinstance(target, itir.SymRef) and target.id in declarations:
                assert expr.fun.args[1] == declarations[target.id]
    return stencils


@pytest.mark.parametrize("extract_temporaries", [False, True])
@pytest.mark.parametrize("kind", ["computed", "if"])
def test_value_read_on_more_levels_by_an_exchange_is_written_on_its_domain(
    kind: str, extract_temporaries: bool
) -> None:
    field_type = ts.FieldType(dims=[Edge, K], dtype=float64)
    value = _stencil(1.0, None)("a")
    if kind == "if":
        value = im.if_("flag", value, _stencil(2.0, None)("a"))
    next_level = im.as_fieldop(
        im.lambda_("x")(im.deref(im.shift(im.cartesian_offset(K, K), 1)("x")))
    )("v")
    testee = itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("a", field_type),
            im.sym("flag", ts.ScalarType(kind=ts.ScalarKind.BOOL)),
            im.sym("out", ts.TupleType(types=[field_type, field_type])),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.let("v", value)(
                    im.make_tuple("v", _stencil(2.0, "E2C")(_stencil(1.0, "C2E")(next_level)))
                ),
                domain=im.make_tuple(
                    *[im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 4), K: (0, 4)})] * 2
                ),
                target=im.ref("out"),
            )
        ],
    )
    result = _run_driver("common", testee, _halo(), extract_temporaries)
    assert _exchanges(result)
    declarations = {str(tmp.id): tmp.domain for tmp in result.declarations}
    assert sum(
        _assert_stencils_write_exactly_their_targets(stmt, declarations) for stmt in result.body
    )


@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_list_needed_by_an_exchange_is_not_stored(extract_temporaries: bool) -> None:
    neighbors = im.as_fieldop_neighbors("C2E", "a")
    reduced = im.as_fieldop(im.lambda_("x")(im.call(im.call("reduce")("plus", 0.0))(im.deref("x"))))
    testee = _program(
        im.let("n", neighbors)(
            _stencil(1.0, None, None)(
                _stencil(2.0, "C2E")(_stencil(3.0, "E2C")(reduced("n"))), reduced("n")
            )
        )
    )
    result = _run_driver("common", testee, _halo(), extract_temporaries)
    assert _exchanges(result)
    assert all(isinstance(tmp.dtype, ts.ScalarType) for tmp in result.declarations)


@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_exchanged_tuple_is_needed_by_another_exchange(extract_temporaries: bool) -> None:
    pair = im.as_fieldop(im.lambda_("x")(im.make_tuple(im.deref("x"), im.deref("x"))))
    edge_values = pair(_stencil(1.0, "E2C")("b"))
    elements = [im.tuple_get(i, "t") for i in range(2)]
    cells = _stencil(2.0, "C2E", "C2E")(*elements)
    testee = _program(
        im.let("t", edge_values)(_stencil(3.0, "C2E", None)(_stencil(4.0, "E2C")(cells), cells))
    )
    result = _run_driver("common", testee, _halo(), extract_temporaries)
    assert len(_exchanges(result)) >= 2
