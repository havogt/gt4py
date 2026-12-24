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
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import pass_manager
from gt4py.next.type_system import type_specifications as ts

IDim = common.Dimension("IDim")
KDim = common.Dimension("KDim", kind=common.DimensionKind.VERTICAL)
float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
i_field_type = ts.FieldType(dims=[IDim], dtype=float_type)
k_field_type = ts.FieldType(dims=[KDim], dtype=float_type)


def _program(expr: itir.Expr, domain: itir.Expr, field_type: ts.FieldType) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym(name, field_type) for name in ("a", "b", "out")],
        declarations=[],
        body=[itir.SetAt(expr=expr, domain=domain, target=im.ref("out", field_type))],
    )


@pytest.fixture
def concat_where_tuple_scan_program() -> itir.Program:
    scan = im.as_fieldop(
        im.scan(im.lambda_("carry", "x")(im.plus("carry", im.deref("x"))), True, 0.0, KDim)
    )("a")
    boundary = im.domain(
        common.GridType.CARTESIAN, {KDim: (itir.InfinityLiteral.NEGATIVE, im.literal_from_value(1))}
    )
    expr = im.tuple_get(
        0, im.concat_where(boundary, im.make_tuple("b", "a"), im.make_tuple(scan, "b"))
    )
    return _program(expr, im.domain(common.GridType.CARTESIAN, {KDim: (0, 5)}), k_field_type)


def _record_shared_prefix(monkeypatch) -> list[tuple[dict, itir.Program]]:
    calls = []
    original = pass_manager._shared_prefix

    def record(ir, **kwargs):
        result = original(ir, **kwargs)
        calls.append((kwargs, result))
        return result

    monkeypatch.setattr(pass_manager, "_shared_prefix", record)
    return calls


def test_drivers_run_same_prefix(monkeypatch, concat_where_tuple_scan_program):
    calls = _record_shared_prefix(monkeypatch)

    pass_manager.apply_common_transforms(concat_where_tuple_scan_program, offset_provider={})
    pass_manager.apply_fieldview_transforms(concat_where_tuple_scan_program, offset_provider={})

    (common_kwargs, common_prefix), (fieldview_kwargs, fieldview_prefix) = calls
    assert not common_kwargs["fold_constants"]
    assert fieldview_kwargs["fold_constants"]

    assert common_prefix == fieldview_prefix
    # `==` on the IR ignores the inferred domains
    common_domains, fieldview_domains = (
        [
            getattr(node.annex, "domain", None)
            for node in prefix.pre_walk_values().if_isinstance(itir.Expr)
        ]
        for prefix in (common_prefix, fieldview_prefix)
    )
    assert common_domains == fieldview_domains
    assert any(domain is not None for domain in common_domains)

    calls_to = lambda name: (
        common_prefix.pre_walk_values().filter(lambda node: cpm.is_call_to(node, name)).to_list()
    )
    assert len(calls_to("concat_where")) > 0
    scans = [node for node in calls_to("as_fieldop") if cpm.is_call_to(node.args[0], "scan")]
    assert len(scans) > 0
    assert all(len(scan.args) == 2 for scan in scans)


@pytest.mark.parametrize(
    "driver", [pass_manager.apply_common_transforms, pass_manager.apply_fieldview_transforms]
)
def test_prefix_inlines_lifts_and_flattens_shifts(monkeypatch, driver):
    calls = _record_shared_prefix(monkeypatch)
    shift = im.shift(im.cartesian_offset(IDim), 1)
    lifted_plus = im.lift(im.lambda_("p", "q")(im.plus(im.deref("p"), im.deref("q"))))
    stencil = im.lambda_("x", "y")(im.deref(shift(shift(lifted_plus("x", "y")))))
    program = _program(
        im.as_fieldop(stencil)("a", "b"),
        im.domain(common.GridType.CARTESIAN, {IDim: (0, 5)}),
        i_field_type,
    )

    driver(program, offset_provider={})

    ((_, prefix),) = calls
    lifts = (
        prefix.pre_walk_values()
        .if_isinstance(itir.SymRef)
        .filter(lambda node: node.id == "lift")
        .to_list()
    )
    assert lifts == []
    applied_shifts = prefix.pre_walk_values().filter(cpm.is_applied_shift).to_list()
    assert len(applied_shifts) > 0
    assert not any(cpm.is_applied_shift(node.args[0]) for node in applied_shifts)
