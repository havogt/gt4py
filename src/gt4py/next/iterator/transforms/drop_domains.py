# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses

from gt4py import eve
from gt4py.next import common, visitors
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    ir_makers as im,
    misc as ir_misc,
)
from gt4py.next.iterator.transforms import symbol_ref_utils, trace_shifts
from gt4py.next.iterator.type_system import inference as type_inference, type_synthesizer
from gt4py.next.type_system import type_info, type_specifications as ts


@type_synthesizer.type_synthesizer
def _any_value(*args: ts.TypeSpec) -> ts.ScalarType:
    return ts.ScalarType(kind=ts.ScalarKind.BOOL)


def _named_ranges(domain: itir.Expr) -> dict[common.Dimension, tuple[itir.Expr, itir.Expr]]:
    assert cpm.is_call_to(domain, ("cartesian_domain", "unstructured_domain"))
    result: dict[common.Dimension, tuple[itir.Expr, itir.Expr]] = {}
    for named_range in domain.args:
        assert cpm.is_call_to(named_range, "named_range")
        axis, start, stop = named_range.args
        assert isinstance(axis, itir.AxisLiteral)
        result[ir_misc.dim_from_axis_literal(axis)] = (start, stop)
    return result


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DropDomains(eve.PreserveLocationVisitor, visitors.ImmutableLeafSharingTranslator):
    """
    Remove the domains that domain inference can compute again, and all inferred types.

    The following information is not recoverable and therefore kept:

    - The range of a scan::

        as_fieldop(scan(...), c⟨ I: [0, 5[, K: [2, 9[ ⟩)(x)  →  as_fieldop(scan(...), c⟨ K: [2, 9[ ⟩)(x)

    - A lowered broadcast becomes a `broadcast` again::

        as_fieldop(deref, c⟨ I: [0, 5[, K: [0, 9[ ⟩)(x)  →  broadcast(x, {I, K})    for x: Field[[I], ...]

    - If the domain has dimensions that do not follow from the arguments, all dimensions are kept,
      but unbounded::

        as_fieldop(λ(it) → ·it + 1, c⟨ I: [0, 5[ ⟩)(1)  →  as_fieldop(λ(it) → ·it + 1, c⟨ I: [-∞, ∞[ ⟩)(1)

    The domain of a scan is only altered if its ranges are visible, i.e. not if it is a reference
    (see `inline_scan_domains`) or an element of a tuple.

    The input is not modified and shares no nodes with the result.
    """

    offset_provider_type: common.OffsetProviderType

    @classmethod
    def apply(
        cls, program: itir.Program, *, offset_provider_type: common.OffsetProviderType
    ) -> itir.Program:
        # `infer` returns a copy
        program = type_inference.infer(program, offset_provider_type=offset_provider_type)
        return cls(offset_provider_type=offset_provider_type).visit(program)

    def visit_Program(self, node: itir.Program) -> itir.Program:
        return itir.Program(
            id=node.id,
            function_definitions=self.visit(node.function_definitions),
            params=node.params,  # their types are declarations
            declarations=self.visit(node.declarations),
            body=self.visit(node.body),
        )

    def visit_Node(self, node: itir.Node) -> itir.Node:
        node = self.generic_visit(node)
        if not isinstance(node, itir.Literal):
            node.type = None
        return node

    def visit_FunCall(self, node: itir.FunCall) -> itir.Node:
        if not (cpm.is_applied_as_fieldop(node) and len(node.fun.args) == 2):
            return self.visit_Node(node)

        stencil, domain = node.fun.args
        if cpm.is_applied_scan(node) and not cpm.is_call_to(
            domain, ("cartesian_domain", "unstructured_domain")
        ):
            return self.visit_Node(node)

        assert isinstance(domain.type, ts.DomainType) and isinstance(domain.type.dims, list)
        dims: list[common.Dimension] = domain.type.dims
        ranges: dict[common.Dimension, tuple[itir.Expr, itir.Expr]] = {}

        if cpm.is_applied_scan(node):
            scan = node.fun.args[0]
            assert isinstance(scan, itir.FunCall) and isinstance(scan.args[3], itir.AxisLiteral)
            axis = ir_misc.dim_from_axis_literal(scan.args[3])
            ranges = {dim: r for dim, r in _named_ranges(domain).items() if dim == axis}
        elif cpm.is_ref_to(stencil, "deref") and isinstance(node.type, ts.FieldType):
            arg_type = node.args[0].type
            assert isinstance(arg_type, ts.TypeSpec)
            if isinstance(arg_type, (ts.FieldType, ts.ScalarType)) and (
                set(type_info.extract_dims(arg_type)) < set(dims)
            ):
                return im.broadcast(self.visit(node.args[0]), dims)

        recovered_dims = self._dims_from_args(node)
        if recovered_dims is None or not set(dims) <= {*recovered_dims, *ranges}:
            infinite_range = (itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE)
            ranges = {dim: ranges.get(dim, infinite_range) for dim in dims}

        # The grid type is a placeholder, domain inference takes it from the statement.
        new_domain = im.domain(common.GridType.CARTESIAN, ranges) if ranges else None
        # not using `im.as_fieldop` since it adds the domain to the annex
        fun = im.call("as_fieldop")(stencil, *([new_domain] if new_domain else []))
        return im.call(self.visit(fun))(*self.visit(node.args))

    def _dims_from_args(self, node: itir.FunCall) -> set[common.Dimension] | None:
        """Dimensions of an applied `as_fieldop` without its domain, `None` if not deducible."""
        assert cpm.is_applied_as_fieldop(node)
        stencil = node.fun.args[0]
        if symbol_ref_utils.collect_symbol_refs(stencil):
            return None  # the shifts can not be traced
        result = type_synthesizer.as_fieldop(
            _any_value, offset_provider_type=self.offset_provider_type
        )(
            *(arg.type for arg in node.args),
            shift_sequences_per_param=trace_shifts.trace_stencil(stencil, num_args=len(node.args)),
            offset_provider_type=self.offset_provider_type,
        )
        return set(result.dims) if isinstance(result, ts.FieldType) else None


drop_domains = _DropDomains.apply
