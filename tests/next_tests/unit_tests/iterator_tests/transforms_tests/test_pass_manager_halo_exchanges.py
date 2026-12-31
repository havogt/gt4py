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

from gt4py._core import definitions as core_defs
from gt4py.next import common, constructors, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import (
    pass_manager,
    place_halo_exchanges,
    unread_halo_exchanges,
)
from gt4py.next.iterator.transforms.place_halo_exchanges import Chain, HaloDescription
from gt4py.next.iterator.type_system.inference import infer
from gt4py.next.type_system import type_info, type_specifications as ts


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


def _local_domains() -> dict[common.Dimension, domain_utils.SymbolicRange]:
    return domain_utils.SymbolicDomain.from_expr(
        im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 6), Edge: (0, 7)})
    ).ranges


def _halo() -> HaloDescription:
    return HaloDescription(
        is_available=lambda name, chain: len(chain) <= 1,
        owned_domains=_domain().ranges,
        local_domains=_local_domains(),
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


def _num_fields_and_extents(program: itir.Program) -> list[tuple[int, list[Chain]]]:
    """Return the number of fields and the extent of each exchange, in the order of the ids."""
    program = infer(
        program, offset_provider_type=common.offset_provider_to_type(OFFSET_PROVIDER), inplace=True
    )
    return [
        (len(list(type_info.primitive_constituents(exchange.type))), _extent(exchange))
        for exchange in sorted(_exchanges(program), key=lambda e: int(e.args[2].value))
    ]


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
        local_domains=_local_domains(),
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
    num_fields = 3 if kind == "inputs" else 1
    assert _num_fields_and_extents(results[0]) == [(num_fields, [("C2E",)])]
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

    return HaloDescription(
        is_available=is_available, owned_domains=_domain().ranges, local_domains=_local_domains()
    )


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


def test_fieldview_widens_output_domain_to_existing_computation() -> None:
    output_types = ts.TupleType(types=[EDGE_FIELD, CELL_FIELD])
    consumer = im.as_fieldop(
        im.lambda_("x")(
            im.plus(im.deref(im.shift("C2E", 0)("x")), im.deref(im.shift("C2E", 1)("x")))
        )
    )
    testee = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a", EDGE_FIELD), im.sym("out", output_types)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.let("v", _stencil(1.0, None)("a"))(im.make_tuple("v", consumer("v"))),
                domain=im.make_tuple(
                    im.domain(common.GridType.UNSTRUCTURED, {Edge: (0, 4)}),
                    im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 4)}),
                ),
                target=im.ref("out"),
            )
        ],
    )
    output_domains = (
        (
            common.Domain(dims=(Edge,), ranges=(common.UnitRange(0, 7),)),
            common.Domain(dims=(Cell,), ranges=(common.UnitRange(0, 6),)),
        ),
    )

    baseline = pass_manager.apply_fieldview_transforms(
        testee.copy(update={}), offset_provider=OFFSET_PROVIDER, halo=_halo()
    )
    result = pass_manager.apply_fieldview_transforms(
        testee.copy(update={}),
        offset_provider=OFFSET_PROVIDER,
        halo=_halo(),
        output_domains=output_domains,
    )

    def output_ranges(program: itir.Program) -> list[dict[common.Dimension, tuple[int, int]]]:
        (stmt,) = program.body
        assert isinstance(stmt, itir.SetAt)
        return [
            {
                dim: (int(range_.start.value), int(range_.stop.value))
                for dim, range_ in domain_utils.SymbolicDomain.from_expr(domain).ranges.items()
            }
            for domain in stmt.domain.args
        ]

    assert output_ranges(baseline) == [{Edge: (0, 4)}, {Cell: (0, 4)}]
    assert output_ranges(result) == [{Edge: (0, 5)}, {Cell: (0, 4)}]
    assert _exchange_signatures(result) == _exchange_signatures(baseline)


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
    assert len(signatures) == len(set(signatures)) == 2
    assert _num_fields_and_extents(result) == [(2, [("E2C",)]), (2, [("C2E",)])]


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


# Tests with values that differ between ranks. Inputs are valid on owned points only, everything
# can be computed on the direct neighbors of owned points, too.


def _rank_halo(**values: int) -> HaloDescription:
    return HaloDescription(
        is_available=lambda name, chain: name is None and len(chain) <= 1,
        owned_domains=_domain().ranges,
        local_domains=_local_domains(),
        rank_dependent_params=values,
    )


def _sized_program(expr: itir.Expr) -> itir.Program:
    """Program on fields with levels and the sizes `n`, `m` and `size` of horizontal regions."""
    edge_field, cell_field = (ts.FieldType(dims=[dim, K], dtype=float64) for dim in (Edge, Cell))
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("a", edge_field),
            im.sym("b", edge_field),
            im.sym("c", cell_field),
            im.sym("d", CELL_K_INT_FIELD),
            *(im.sym(name, int32) for name in ("n", "m", "size")),
            im.sym("flag", ts.ScalarType(kind=ts.ScalarKind.BOOL)),
            im.sym("out", cell_field),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, "size"), K: (1, 8)}),
                target=im.ref("out"),
            )
        ],
    )


def _up_to_edge(size: itir.Expr | str, inside: itir.Expr | str, outside: itir.Expr | str):
    return im.concat_where(im.less(im.axis_literal(Edge), size), inside, outside)


def _region(size: itir.Expr | str) -> itir.Expr:
    return _stencil(1.0, None)(_up_to_edge(size, "a", "b"))


def _directly() -> itir.Expr:
    return _stencil(2.0, "C2E", "C2E")(_region("n"), _region("m"))


def _through_let() -> itir.Expr:
    return im.let(("v", _region("n")), ("w", _region("m")))(
        _stencil(2.0, "C2E", "C2E", None)("v", "w", _stencil(3.0, "C2E", "C2E")("v", "w"))
    )


def _through_function() -> itir.Expr:
    return im.let("f", im.lambda_("s")(_region("s")))(
        _stencil(2.0, "C2E", "C2E")(im.call("f")("n"), im.call("f")("m"))
    )


def _through_tuple() -> itir.Expr:
    pair = im.as_fieldop(im.lambda_("x", "y")(im.make_tuple(im.deref("x"), im.deref("y"))))

    def element(i: int, size: str) -> itir.Expr:
        return im.tuple_get(i, pair(_up_to_edge(size, "a", "b"), "a"))

    return im.let("t", im.make_tuple(element(0, "n"), element(1, "m")))(
        _stencil(2.0, "C2E", "C2E")(im.tuple_get(0, "t"), im.tuple_get(1, "t"))
    )


def _with_dynamic_vertical_shift() -> itir.Expr:
    stencil = im.lambda_("x", "k", "v", "w")(
        im.plus(
            im.deref(im.shift(im.cartesian_offset(K, K), im.deref("k"))("x")),
            im.plus(
                im.deref(im.shift("C2E", 0)("v")),
                im.multiplies_(2.0, im.deref(im.shift("C2E", 1)("w"))),
            ),
        )
    )
    return im.as_fieldop(stencil)(_stencil(1.0, None)("c"), "d", _region("n"), _region("m"))


def _stored_domains(exchange: itir.FunCall) -> list[domain_utils.SymbolicDomain]:
    return list(utils.flatten_nested_tuple((exchange.annex.domain,)))


def _vertical_ranges(exchange: itir.FunCall) -> list[domain_utils.SymbolicRange]:
    return [domain.ranges[K] for domain in _stored_domains(exchange)]


def _assert_nothing_empty(program: itir.Program) -> None:
    domains = []
    for node in program.pre_walk_values().if_isinstance(itir.FunCall):
        if cpm.is_applied_as_fieldop(node):
            domains.append(domain_utils.SymbolicDomain.from_expr(node.fun.args[1]))
        if cpm.is_call_to(node, "concat_where"):
            domains += [branch.annex.domain for branch in node.args[1:]]
    assert domains
    assert not any(domain.empty() for domain in domains)


def _exchanges_by_id(program: itir.Program) -> dict[int, list[Chain]]:
    exchanges = {int(e.args[2].value): _extent(e) for e in _exchanges(program)}
    assert len(exchanges) == len(_exchanges(program))
    return exchanges


RANKS = [
    {"n": 3, "m": 5, "size": 4},
    {"n": 5, "m": 5, "size": 4},
    {"n": 0, "m": 7, "size": 4},
    {"n": 0, "m": 0, "size": 3},
]


def _run_on_ranks(driver: str, expr: itir.Expr) -> list[itir.Program]:
    """Check that all ranks have the same exchanges and return their programs."""
    program = _sized_program(expr)
    results = [_run_driver(driver, program, _rank_halo(**values)) for values in RANKS]
    assert all(result.params == program.params for result in results)
    exchanges = [_exchanges_by_id(result) for result in results]
    assert exchanges[1:] == exchanges[:-1]
    if driver == "fieldview":
        for result in results:
            _assert_nothing_empty(result)
        vertical_ranges = [
            {e.args[2]: _vertical_ranges(e) for e in _exchanges(result)} for result in results
        ]
        assert vertical_ranges[1:] == vertical_ranges[:-1]
        for exchange in (e for result in results for e in _exchanges(result)):
            for domain in _stored_domains(exchange):
                for dim, range_ in domain.ranges.items():
                    assert dim == K or range_ == _local_domains()[dim]
    return results


@pytest.mark.parametrize("driver", ["common", "fieldview"])
@pytest.mark.parametrize(
    "make_expr",
    [
        _directly,
        _through_let,
        _through_function,
        _through_tuple,
        _with_dynamic_vertical_shift,
    ],
)
def test_coinciding_sizes_do_not_merge_exchanges(
    driver: str, make_expr: Callable[[], itir.Expr]
) -> None:
    for result in _run_on_ranks(driver, make_expr()):
        assert _num_fields_and_extents(result).count((2, [("C2E",)])) == 1


def test_coinciding_literals_merge_exchanges() -> None:
    halo = _rank_halo(**RANKS[1])
    program = place_halo_exchanges.substitute_rank_dependent_params(
        _sized_program(_directly()), halo
    )
    result = _run_driver("fieldview", program, _rank_halo())
    assert len(_exchanges(result)) == 1


def _exchange_in_region(levels: itir.Expr | None = None) -> itir.Expr:
    cells = _stencil(1.0, "C2E")("a")
    region = _stencil(2.0, "E2C")(cells)
    if levels is not None:
        region = im.concat_where(levels, region, "b")
    return _stencil(3.0, "C2E")(_stencil(4.0, None)(_up_to_edge("n", region, "b")))


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_exchange_in_region_that_is_empty_on_some_ranks(driver: str) -> None:
    levels = im.less(im.axis_literal(K), 3)
    for expr in (_exchange_in_region(), _exchange_in_region(levels)):
        for result in _run_on_ranks(driver, expr):
            assert len(_exchanges(result)) == 3


def test_exchanged_value_selected_by_a_region() -> None:
    region = _up_to_edge("n", _stencil(2.0, "E2C")("c"), "b")
    results = _run_on_ranks("fieldview", _stencil(3.0, "C2E")(region))
    for result, values in zip(results, RANKS, strict=True):
        assert len(_exchanges(result)) == 3
        concat_wheres = [
            node
            for node in result.pre_walk_values().if_isinstance(itir.FunCall)
            if cpm.is_call_to(node, "concat_where")
        ]
        assert len(concat_wheres) == (0 < values["n"] < values["size"])
        for concat_where in concat_wheres:
            # the region, not the points the exchanged value is stored on
            region_domain = concat_where.args[1].annex.domain
            assert region_domain.ranges[Edge] == domain_utils.SymbolicRange(
                im.ensure_expr(0), im.ensure_expr(values["n"])
            )


def test_value_only_read_in_a_region_is_not_computed_where_the_region_is_empty() -> None:
    region = _stencil(1.0, None, None, "E2C")("v", _stencil(6.0, None)("v"), "c")
    expr = im.let("v", _stencil(5.0, None)("a"))(
        _stencil(2.0, "C2E")(_stencil(4.0, None)(_up_to_edge("n", region, "b")))
    )
    for result, values in zip(_run_on_ranks("fieldview", expr), RANKS, strict=True):
        assert ("5.0" in str(result)) == (values["n"] > 0)


def test_vertical_range_of_exchange_in_empty_region() -> None:
    results = _run_on_ranks("fieldview", _exchange_in_region(im.less(im.axis_literal(K), 3)))
    for result in results:
        ranges = [r for exchange in _exchanges(result) for r in _vertical_ranges(exchange)]
        assert domain_utils.SymbolicRange(im.ensure_expr(1), im.ensure_expr(3)) in ranges


def test_exchange_on_no_level_is_removed_on_all_ranks() -> None:
    expr = _up_to_edge("m", _stencil(2.0, "E2C")(_stencil(1.0, "C2E")("a")), "b")
    expr = im.concat_where(im.less(im.axis_literal(K), 0), expr, "b")
    for result in _run_on_ranks("fieldview", _stencil(3.0, "C2E")(_stencil(4.0, None)(expr))):
        assert list(_exchanges_by_id(result).values()) == [[("C2E",)]]


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_exchange_in_branch_of_runtime_condition_in_empty_region(driver: str) -> None:
    region = im.if_("flag", _stencil(2.0, "E2C")(_stencil(1.0, "C2E")("a")), "b")
    expr = _stencil(3.0, "C2E")(_stencil(4.0, None)(_up_to_edge("n", region, "b")))
    for result in _run_on_ranks(driver, expr):
        assert len(_exchanges(result)) == 3


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_conditional_exchange_in_empty_region_computes_nothing_in_the_other_branch(
    driver: str,
) -> None:
    cells = _stencil(6.0, "C2E")(_stencil(7.0, None)("a"))
    region = im.if_(
        "flag", _stencil(2.0, "E2C")(_stencil(1.0, "C2E")(_stencil(5.0, "E2C")(cells))), "b"
    )
    expr = _stencil(3.0, "C2E")(_stencil(4.0, None)(_up_to_edge("n", region, "b")))
    for result, values in zip(_run_on_ranks(driver, expr), RANKS, strict=True):
        conditionals = [
            node
            for node in result.pre_walk_values().if_isinstance(itir.FunCall)
            if cpm.is_call_to(node, "if_")
        ]
        if driver == "fieldview" and values["n"] == 0:
            (conditional,) = conditionals
            assert len(_exchanges(conditional.args[1])) == 4
            constant = conditional.args[2]
            assert cpm.is_applied_as_fieldop(constant)
            assert not constant.args
            assert constant.fun.args[0] == im.lambda_()(im.literal_from_value(0.0))


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_rank_dependent_params_give_the_same_domains_as_literals(driver: str) -> None:
    halo = _rank_halo(**RANKS[0])
    program = _sized_program(_directly())
    literals = place_halo_exchanges.substitute_rank_dependent_params(program, halo)
    assert _run_driver(driver, program, halo) == _run_driver(driver, literals, _rank_halo())


@pytest.mark.parametrize("driver", ["common", "fieldview"])
@pytest.mark.parametrize("is_enabled", [True, False])
def test_configuration_flag_switches_exchange_off(driver: str, is_enabled: bool) -> None:
    plain = _stencil(1.0, None)("c")
    expr = im.if_(is_enabled, _stencil(2.0, "C2E")(_region("n")), plain)
    for result in _run_on_ranks(driver, expr):
        assert len(_exchanges(result)) == is_enabled


_SIZE_CONDITION = im.less("n", 4)


@pytest.mark.parametrize("driver", ["common", "fieldview"])
@pytest.mark.parametrize("through_let", [True, False])
def test_field_level_if_on_size_raises(driver: str, through_let: bool) -> None:
    condition = im.and_(im.less("s", 4), im.less(1, "s")) if through_let else _SIZE_CONDITION
    expr = im.if_(condition, _directly(), "c")
    if through_let:
        expr = im.let("s", im.plus("n", 1))(expr)
    with pytest.raises(ValueError, match="condition of an 'if_' on fields"):
        _run_driver(driver, _sized_program(expr), _rank_halo(**RANKS[0]))


@pytest.mark.parametrize("driver", ["common", "fieldview"])
@pytest.mark.parametrize("where", ["domain", "stencil", "scalar_argument"])
def test_scalar_if_on_size_is_accepted(driver: str, where: str) -> None:
    if where == "domain":
        expr = _stencil(2.0, "C2E")(_region(im.if_(_SIZE_CONDITION, "n", "m")))
    elif where == "stencil":
        stencil = im.lambda_("x", "s")(
            im.if_(
                im.less(im.deref("s"), 4),
                im.deref(im.shift("C2E", 0)(im.shift(im.cartesian_offset(K, K), 1)("x"))),
                im.deref(im.shift("C2E", 0)("x")),
            )
        )
        expr = im.as_fieldop(stencil)(_region("n"), "n")
    else:
        scale = im.as_fieldop(im.lambda_("x", "s")(im.multiplies_(im.deref("x"), im.deref("s"))))
        expr = _stencil(2.0, "C2E")(scale("a", im.if_(_SIZE_CONDITION, 1.0, 2.0)))
    for result in _run_on_ranks(driver, expr):
        assert len(_exchanges(result)) == 1


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_vertical_bound_with_size_raises(driver: str) -> None:
    with pytest.raises(ValueError, match="vertical bound"):
        _run_driver(
            driver,
            _sized_program(_exchange_in_region(im.less(im.axis_literal(K), "n"))),
            _rank_halo(**RANKS[0]),
        )


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_unknown_rank_dependent_param_raises(driver: str) -> None:
    with pytest.raises(ValueError, match="'unknown'"):
        _run_driver(driver, _sized_program(_directly()), _rank_halo(**RANKS[0], unknown=1))


def test_second_run_raises() -> None:
    halo = _rank_halo(**RANKS[0])
    result = _run_driver("fieldview", _sized_program(_directly()), halo)
    with pytest.raises(ValueError, match="already contains halo exchanges"):
        _run_driver("fieldview", result, halo)


@pytest.mark.parametrize(
    ("type_", "value", "literal"),
    [
        ("int32", np.int64(3), "3"),
        ("int64", 3, "3"),
        ("int64", np.int32(3), "3"),
        ("bool", np.bool_(True), "True"),
        ("float64", 3, "3.0"),
        ("float32", 0.5, "0.5"),
    ],
)
def test_value_of_rank_dependent_param_gets_the_type_of_the_param(
    type_: str, value: core_defs.Scalar, literal: str
) -> None:
    program = _sized_program(im.ref("n"))
    program.params = [im.sym("n", type_) if p.id == "n" else p for p in program.params]
    actual = place_halo_exchanges.substitute_rank_dependent_params(program, _rank_halo(n=value))
    assert actual.body[0].expr == im.literal(literal, type_)


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_numpy_sizes(driver: str) -> None:
    program = _sized_program(im.let("s", im.plus("n", 1))(_stencil(2.0, "C2E")(_region("s"))))
    results = [
        _run_driver(driver, program, _rank_halo(**{k: type_(v) for k, v in RANKS[0].items()}))
        for type_ in (int, np.int64)
    ]
    assert results[0] == results[1]


@pytest.mark.parametrize(
    ("type_", "value"),
    [
        ("int32", 2**31),
        ("int32", np.int64(-(2**31) - 1)),
        ("int32", 3.0),
        ("int32", True),
        ("bool", 1),
        ("float32", 1e300),
        ("float64", False),
    ],
)
def test_value_of_rank_dependent_param_that_does_not_fit_raises(
    type_: str, value: core_defs.Scalar
) -> None:
    program = _sized_program(im.ref("n"))
    program.params = [im.sym("n", type_) if p.id == "n" else p for p in program.params]
    with pytest.raises(ValueError, match="rank-dependent parameter 'n' does not fit"):
        place_halo_exchanges.substitute_rank_dependent_params(program, _rank_halo(n=value))


def test_rank_dependent_param_that_is_a_field_raises() -> None:
    with pytest.raises(ValueError, match="'a' is not a scalar"):
        _run_driver("fieldview", _sized_program(_directly()), _rank_halo(a=1))


@pytest.mark.parametrize("change", ["lost", "duplicated", "renumbered", "other_extent"])
def test_changed_exchanges_raise(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    original = unread_halo_exchanges.only_halo_exchanges

    def only_halo_exchanges(expr: itir.Expr) -> itir.Expr | None:
        result = original(expr)
        if result is None or change == "lost":
            return None
        if change == "duplicated":
            return im.make_tuple(result, result)
        exchange = _exchanges(result)[0]
        if change == "renumbered":
            return im.halo_exchange(exchange.args[0], _extent(exchange), 7)
        other_extent = im.halo_exchange(exchange.args[0], [("C2E", "E2C")], 0)
        return other_extent.copy(update={"args": [*other_extent.args[:2], exchange.args[2]]})

    monkeypatch.setattr(unread_halo_exchanges, "only_halo_exchanges", only_halo_exchanges)
    with pytest.raises(RuntimeError, match="lost, duplicated or changed"):
        _run_driver("fieldview", _sized_program(_exchange_in_region()), _rank_halo(**RANKS[2]))


@pytest.mark.parametrize("fault", ["removes_another_one", "removes_none"])
def test_fault_when_removing_exchanges_without_levels_raises(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    class Faulty(unread_halo_exchanges.RemoveHaloExchanges):
        def __init__(self, ids: set[itir.Expr]):
            super().__init__(ids | {im.literal_from_value(0)} if fault != "removes_none" else set())

    region = _exchange_in_region(im.less(im.axis_literal(K), 0))
    monkeypatch.setattr(unread_halo_exchanges, "RemoveHaloExchanges", Faulty)
    with pytest.raises(RuntimeError, match="lost, duplicated or changed"):
        _run_driver(
            "fieldview",
            _sized_program(_exchange_in_region() if fault != "removes_none" else region),
            _rank_halo(**RANKS[0]),
        )


def _message_layouts(program: itir.Program) -> list[tuple]:
    """Return id, extent and the dimensions, type and levels of the fields of each message."""
    program = infer(
        program, offset_provider_type=common.offset_provider_to_type(OFFSET_PROVIDER), inplace=True
    )
    return [
        (
            exchange.args[2],
            _extent(exchange),
            list(type_info.primitive_constituents(exchange.type)),
            _vertical_ranges(exchange),
        )
        for exchange in _exchanges(program)
    ]


def _levels(start: int, stop: int, inside: itir.Expr | str, outside: itir.Expr | str) -> itir.Expr:
    condition = im.domain(common.GridType.UNSTRUCTURED, {K: (start, stop)})
    return im.concat_where(condition, inside, outside)


def _group_with_types_and_levels() -> itir.Expr:
    """Exchange `c`, then four values computed from it, two of them read only in a region."""

    def on_edges(constant: float) -> itir.Expr:
        return _stencil(constant, "E2C")("c")

    integers = im.as_fieldop(im.lambda_("x")(im.cast_(im.deref("x"), int32)))(
        _up_to_edge("n", on_edges(1.0), on_edges(2.0))
    )
    sum_of_edges = im.as_fieldop(
        im.lambda_("x")(im.cast_(im.deref(im.shift("C2E", 0)("x")), float64))
    )
    in_region = im.concat_where(
        im.less(im.axis_literal(Cell), "n"),
        _stencil(5.0, "C2E")(on_edges(6.0)),
        _levels(2, 5, _stencil(7.0, "C2E")(on_edges(8.0)), "c"),
    )
    return _stencil(9.0, None, None, None)(
        sum_of_edges(integers), _levels(3, 4, _stencil(2.0, "C2E")(on_edges(3.0)), "c"), in_region
    )


def test_fields_of_a_message_do_not_depend_on_the_rank() -> None:
    results = _run_on_ranks("fieldview", _group_with_types_and_levels())
    layouts = [_message_layouts(result) for result in results]
    assert layouts[1:] == layouts[:-1]
    _, extent, types, ranges = min(layouts[0], key=lambda layout: layout[1])
    assert extent == [("C2E",)]
    assert [type_.dtype for type_ in types] == [int32, float64, float64, float64]
    assert [(int(r.start.value), int(r.stop.value)) for r in ranges] == [
        (1, 8),
        (3, 4),
        (1, 8),
        (2, 5),
    ]


def test_placement_is_the_same_for_all_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    placed = []
    substitute = place_halo_exchanges.substitute_rank_dependent_params

    def spy(program: itir.Program, halo: HaloDescription) -> itir.Program:
        placed.append(program)
        return substitute(program, halo)

    monkeypatch.setattr(place_halo_exchanges, "substitute_rank_dependent_params", spy)
    _run_on_ranks("fieldview", _group_with_types_and_levels())
    grouped = [program for program in placed if _exchanges(program)]
    assert len(grouped) == len(RANKS)
    assert grouped[1:] == grouped[:-1]


@pytest.mark.parametrize("extract_temporaries", [False, True])
def test_fields_of_a_message_are_stored_on_their_own_levels(extract_temporaries: bool) -> None:
    program = _sized_program(_group_with_types_and_levels())
    result = _run_driver("common", program, _rank_halo(**RANKS[0]), extract_temporaries)
    (_, stmt) = [s for s in result.body if cpm.is_call_to(s.expr, "halo_exchange")]
    domains = [domain_utils.SymbolicDomain.from_expr(domain) for domain in stmt.domain.args]
    assert [(int(d.ranges[K].start.value), int(d.ranges[K].stop.value)) for d in domains] == [
        (1, 8),
        (3, 4),
        (1, 8),
        (2, 5),
    ]
    declared = {str(tmp.id): tmp for tmp in result.declarations}
    for domain, target in zip(stmt.domain.args, stmt.target.args, strict=True):
        assert declared[target.id].domain == domain


@pytest.mark.parametrize("driver", ["common", "fieldview"])
def test_two_levels_of_two_exchanges_give_two_messages(driver: str) -> None:
    def fields_on_edges(constant: float, *args: itir.Expr | str) -> itir.Expr:
        return im.let(
            ("v", _stencil(constant, *["E2C"] * len(args))(*args)),
            ("w", _stencil(constant + 1.0, *["E2C"] * len(args))(*args)),
        )(_stencil(constant + 2.0, "C2E", "C2E")("v", "w"))

    expr = fields_on_edges(4.0, _stencil(3.0, None)(fields_on_edges(1.0, "c")))
    for result in _run_on_ranks(driver, expr):
        assert _num_fields_and_extents(result) == [(1, [("E2C",)]), (2, [("C2E",)])] * 2
