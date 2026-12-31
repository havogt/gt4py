# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import infer_domain, widen_output_domains
from gt4py.next.type_system import type_specifications as ts


I = common.Dimension("I")
K = common.Dimension("K", kind=common.DimensionKind.VERTICAL)
Ioff = im.cartesian_offset(I, I)
Koff = im.cartesian_offset(K, K)
FIELD = ts.FieldType(dims=[I, K], dtype=ts.ScalarType(kind=ts.ScalarKind.FLOAT64))


def _requested_domain() -> itir.FunCall:
    return im.domain(common.GridType.CARTESIAN, {I: (0, 2), K: (1, 3)})


def _array_domain(horizontal_stop: int = 6) -> common.Domain:
    return common.Domain(
        dims=(I, K), ranges=(common.UnitRange(0, horizontal_stop), common.UnitRange(0, 6))
    )


def _consumer(vertical_shift: bool = False, extra_arg: itir.Expr | None = None) -> itir.Expr:
    shifted = im.shift(Ioff, 1)("x")
    if vertical_shift:
        shifted = im.shift(Koff, 1)(shifted)
    args = ["x"] if extra_arg is None else ["x", "old"]
    read = (
        im.plus(im.deref(shifted), im.deref("old")) if extra_arg is not None else im.deref(shifted)
    )
    return im.as_fieldop(im.lambda_(*args)(read))(
        "v", *((extra_arg,) if extra_arg is not None else ())
    )


def _shared_program(*, vertical_shift: bool = False) -> itir.Program:
    expr = im.let("v", im.as_fieldop("deref")("a"))(im.make_tuple("v", _consumer(vertical_shift)))
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a", FIELD), im.sym("out", ts.TupleType(types=[FIELD, FIELD]))],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.make_tuple(_requested_domain(), _requested_domain()),
                target=im.ref("out"),
            )
        ],
    )


def _nested_program() -> itir.Program:
    expr = im.let("v", im.as_fieldop("deref")("a"))(
        im.make_tuple(im.make_tuple("v", _consumer()), "v")
    )
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a", FIELD), im.sym("early", FIELD), im.sym("later", FIELD)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=expr,
                domain=im.make_tuple(
                    im.make_tuple(_requested_domain(), _requested_domain()), _requested_domain()
                ),
                target=im.make_tuple(im.make_tuple("early"), "later"),
            )
        ],
    )


def _infer(program: itir.Program, *, halo: bool = False) -> itir.Program:
    owned = local = None
    if halo:
        owned = domain_utils.SymbolicDomain.from_expr(
            im.domain(common.GridType.CARTESIAN, {I: (0, 4)})
        ).ranges
        local = domain_utils.SymbolicDomain.from_expr(
            im.domain(common.GridType.CARTESIAN, {I: (0, 6)})
        ).ranges
    return infer_domain.infer_program(
        program, offset_provider={}, owned_domains=owned, local_domains=local
    )


def _apply(
    program: itir.Program,
    output_domains: widen_output_domains.OutputDomain,
    *,
    halo: bool = False,
) -> tuple[itir.Program, itir.Program]:
    inferred = _infer(program, halo=halo)
    actual = widen_output_domains.widen_output_domains(inferred, output_domains=(output_domains,))
    return inferred, actual


def _ranges(domain: itir.Expr) -> dict[common.Dimension, tuple[int, int]]:
    return {
        dim: (int(range_.start.value), int(range_.stop.value))
        for dim, range_ in domain_utils.SymbolicDomain.from_expr(domain).ranges.items()
    }


def _output_ranges(program: itir.Program) -> list[dict[common.Dimension, tuple[int, int]]]:
    stmt = program.body[0]
    if not isinstance(stmt, itir.SetAt):
        raise ValueError("Expected a 'SetAt'.")
    domains = stmt.domain.args if cpm.is_call_to(stmt.domain, "make_tuple") else [stmt.domain]
    return [_ranges(domain) for domain in domains]


def _later_nested_output_ranges(program: itir.Program) -> dict[common.Dimension, tuple[int, int]]:
    stmt = program.body[0]
    if not isinstance(stmt, itir.SetAt):
        raise ValueError("Expected a 'SetAt'.")
    return _ranges(stmt.domain.args[1])


def test_widens_only_the_output_whose_value_is_used_elsewhere() -> None:
    _, actual = _apply(_shared_program(), (_array_domain(), _array_domain()))

    assert _output_ranges(actual) == [
        {I: (0, 3), K: (1, 3)},
        {I: (0, 2), K: (1, 3)},
    ]


def test_tuple_get_output_is_widened() -> None:
    original = _shared_program()
    stmt = original.body[0]
    if not isinstance(stmt, itir.SetAt) or not cpm.is_let(stmt.expr):
        raise ValueError("Expected a 'let' statement.")
    stmt.expr.fun = im.lambda_("v")(
        im.make_tuple(im.tuple_get(0, im.make_tuple("v", "v")), _consumer())
    )

    _, actual = _apply(original, (_array_domain(), _array_domain()))

    assert _output_ranges(actual)[0][I] == (0, 3)


def test_nested_output_after_unknown_element_with_small_array_is_not_widened() -> None:
    _, actual = _apply(_nested_program(), (_array_domain(), _array_domain(2)))

    assert _later_nested_output_ranges(actual)[I] == (0, 2)


def test_nested_output_after_unknown_element_is_widened() -> None:
    _, actual = _apply(_nested_program(), (None, _array_domain()))

    assert _later_nested_output_ranges(actual)[I] == (0, 3)


def test_array_too_small_is_not_widened() -> None:
    inferred, actual = _apply(_shared_program(), (_array_domain(2), _array_domain()))

    assert actual is inferred
    assert _output_ranges(actual)[0][I] == (0, 2)


def test_unknown_array_is_not_widened() -> None:
    inferred, actual = _apply(_shared_program(), (None, _array_domain()))

    assert actual is inferred
    assert _output_ranges(actual)[0][I] == (0, 2)


def test_output_value_used_nowhere_else_is_not_widened() -> None:
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a", FIELD), im.sym("out", FIELD)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.let("v", im.as_fieldop("deref")("a"))("v"),
                domain=_requested_domain(),
                target=im.ref("out"),
            )
        ],
    )
    inferred = _infer(program)

    actual = widen_output_domains.widen_output_domains(inferred, output_domains=(_array_domain(),))

    assert actual is inferred
    assert _output_ranges(actual) == [{I: (0, 2), K: (1, 3)}]


def test_vertical_range_is_not_widened() -> None:
    _, actual = _apply(_shared_program(vertical_shift=True), (_array_domain(), _array_domain()))

    assert _output_ranges(actual)[0] == {I: (0, 3), K: (1, 3)}


def test_exchanged_value_read_in_halo_widens_output() -> None:
    original = _shared_program()
    stmt = original.body[0]
    if not isinstance(stmt, itir.SetAt) or not cpm.is_let(stmt.expr):
        raise ValueError("Expected a 'let' statement.")
    stmt.expr.fun = im.lambda_("v")(
        im.make_tuple(
            "v",
            im.as_fieldop("deref")(im.halo_exchange("v", [("C2E",)], 0)),
        )
    )

    inferred, actual = _apply(original, (_array_domain(), _array_domain()), halo=True)

    assert _output_ranges(actual)[0] == {I: (0, 4), K: (1, 3)}
    before = inferred.pre_walk_values().if_isinstance(itir.FunCall).to_list()
    after = actual.pre_walk_values().if_isinstance(itir.FunCall).to_list()
    assert [call for call in after if cpm.is_call_to(call, "halo_exchange")] == [
        call for call in before if cpm.is_call_to(call, "halo_exchange")
    ]


def test_array_read_as_input_and_output_is_not_widened() -> None:
    original = _shared_program()
    stmt = original.body[0]
    if not isinstance(stmt, itir.SetAt) or not cpm.is_let(stmt.expr):
        raise ValueError("Expected a 'let' statement.")
    original.params = [
        im.sym("a", FIELD),
        im.sym("out", FIELD),
        im.sym("other", FIELD),
    ]
    stmt.expr.fun = im.lambda_("v")(im.make_tuple("v", _consumer(extra_arg="out")))
    stmt.target = im.make_tuple("out", "other")

    inferred, actual = _apply(original, (_array_domain(), _array_domain()))

    assert actual is inferred
    assert _output_ranges(actual)[0][I] == (0, 2)


def test_unchanged_program_returns_same_object() -> None:
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("a", FIELD), im.sym("out", FIELD)],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop("deref")("a"),
                domain=_requested_domain(),
                target=im.ref("out"),
            )
        ],
    )
    inferred = _infer(program)

    actual = widen_output_domains.widen_output_domains(inferred, output_domains=(_array_domain(),))

    assert actual is inferred
