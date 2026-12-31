# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TypeAlias

from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, domain_utils
from gt4py.next.iterator.transforms import symbol_ref_utils
from gt4py.next.type_system import type_info


OutputDomain: TypeAlias = common.Domain | tuple["OutputDomain", ...] | None
_Value: TypeAlias = itir.Expr | tuple["_Value", ...]


@dataclasses.dataclass(frozen=True)
class _Binding:
    value: itir.Expr
    env: Mapping[str, _Binding]


def _resolve(expr: itir.Expr, env: Mapping[str, _Binding]) -> _Value:
    if isinstance(expr, itir.SymRef) and (binding := env.get(str(expr.id))) is not None:
        return _resolve(binding.value, binding.env)
    if cpm.is_let(expr):
        if not isinstance(expr.fun, itir.Lambda):
            return expr
        inner = {
            str(param.id): _Binding(arg, env)
            for param, arg in zip(expr.fun.params, expr.args, strict=True)
        }
        return _resolve(expr.fun.expr, {**env, **inner})
    if cpm.is_call_to(expr, "make_tuple"):
        return tuple(_resolve(arg, env) for arg in expr.args)
    if cpm.is_call_to(expr, "tuple_get"):
        index, tuple_expr = expr.args
        if not isinstance(index, itir.Literal):
            return expr
        resolved = _resolve(tuple_expr, env)
        if not isinstance(resolved, tuple) or not 0 <= int(index.value) < len(resolved):
            return expr
        return resolved[int(index.value)]
    return expr


def _literal_range(range_: domain_utils.SymbolicRange) -> tuple[int, int] | None:
    start, stop = range_.start, range_.stop
    if not isinstance(start, itir.Literal) or not isinstance(stop, itir.Literal):
        return None
    if not type_info.is_integral_scalar(start.type) or not type_info.is_integral_scalar(stop.type):
        return None
    return int(start.value), int(stop.value)


def _literal_ranges(
    domain: domain_utils.SymbolicDomain,
) -> dict[common.Dimension, tuple[int, int]] | None:
    ranges = {}
    for dim, range_ in domain.ranges.items():
        if (literal_range := _literal_range(range_)) is None:
            return None
        ranges[dim] = literal_range
    return ranges


def _contains(
    array_domain: common.Domain, ranges: Mapping[common.Dimension, tuple[int, int]]
) -> bool:
    for dim, (start, stop) in ranges.items():
        if dim not in array_domain.dims:
            return False
        array_range = array_domain[dim].value
        if array_range.start > start or array_range.stop < stop:
            return False
    return True


def _with_literal_ranges(
    domain: itir.FunCall,
    requested: Mapping[common.Dimension, tuple[int, int]],
    widened: Mapping[common.Dimension, tuple[int, int]],
) -> itir.Expr:
    args = []
    for named_range in domain.args:
        if not cpm.is_call_to(named_range, "named_range"):
            raise ValueError("Expected a named range in an output domain.")
        axis, start, stop = named_range.args
        if not (
            isinstance(axis, itir.AxisLiteral)
            and isinstance(start, itir.Literal)
            and isinstance(stop, itir.Literal)
        ):
            raise ValueError("Expected literal bounds in an output domain.")
        dim = common.Dimension(value=axis.value, kind=axis.kind)
        if widened[dim] == requested[dim]:
            args.append(named_range)
            continue
        new_start, new_stop = (str(bound) for bound in widened[dim])
        args.append(
            named_range.copy(
                update={
                    "args": [
                        axis,
                        start.copy(update={"value": new_start}),
                        stop.copy(update={"value": new_stop}),
                    ]
                }
            )
        )
    return domain.copy(update={"args": args})


def _widened_domain(
    value: itir.Expr,
    domain: itir.Expr,
    target: itir.Expr,
    array_domain: common.Domain | None,
    input_params: set[str],
) -> itir.Expr:
    if (
        array_domain is None
        or not input_params.isdisjoint(symbol_ref_utils.collect_symbol_refs(target))
        or not cpm.is_call_to(domain, ("unstructured_domain", "cartesian_domain"))
    ):
        return domain
    computed_domain = getattr(value.annex, "domain", None)
    if not isinstance(computed_domain, domain_utils.SymbolicDomain):
        return domain
    requested_domain = domain_utils.SymbolicDomain.from_expr(domain)
    if (
        requested_domain.grid_type != computed_domain.grid_type
        or requested_domain.ranges.keys() != computed_domain.ranges.keys()
    ):
        return domain
    requested = _literal_ranges(requested_domain)
    computed = _literal_ranges(computed_domain)
    if requested is None or computed is None:
        return domain
    widened = {
        dim: (
            min(requested[dim][0], computed[dim][0]),
            max(requested[dim][1], computed[dim][1]),
        )
        if dim.kind == common.DimensionKind.HORIZONTAL
        else requested[dim]
        for dim in requested
    }
    if widened == requested or not _contains(array_domain, widened):
        return domain
    return _with_literal_ranges(domain, requested, widened)


def _widen_domain(
    value: _Value,
    domain: itir.Expr,
    target: itir.Expr,
    array_domain: OutputDomain,
    input_params: set[str],
) -> itir.Expr:
    if isinstance(value, tuple) and cpm.is_call_to(domain, "make_tuple"):
        if (
            not isinstance(array_domain, tuple)
            or len(value) != len(domain.args)
            or len(value) != len(array_domain)
        ):
            return domain
        targets = target.args if cpm.is_call_to(target, "make_tuple") else [target] * len(value)
        if len(targets) != len(value):
            return domain
        new_args = [
            _widen_domain(v, d, t, a, input_params)
            for v, d, t, a in zip(value, domain.args, targets, array_domain, strict=True)
        ]
        if all(new == old for new, old in zip(new_args, domain.args, strict=True)):
            return domain
        return domain.copy(update={"args": new_args})
    if (
        isinstance(value, tuple)
        or isinstance(array_domain, tuple)
        or cpm.is_call_to(target, "make_tuple")
    ):
        return domain
    return _widened_domain(value, domain, target, array_domain, input_params)


def widen_output_domains(
    program: itir.Program,
    *,
    output_domains: Sequence[OutputDomain] | None,
) -> itir.Program:
    """Widen horizontal output ranges to their values' existing computation domains.

    Domains must have been inferred before calling. Only literal integral ranges are supported.
    The full result must fit in the corresponding statically known array domain, and the output
    must not also be read as an input. Vertical ranges and mismatched or unknown structures are
    left unchanged, and so are programs with statements other than `SetAt`.

    The additional points have the values that the other readers of the value get there. These
    are only meaningful where the inputs of the computation are valid.

    Args:
        program: The domain-inferred program to transform.
        output_domains: One entry per `SetAt`, mirroring its target structure. `None` disables
            widening for the corresponding subtree.
    """
    if output_domains is None or not all(isinstance(stmt, itir.SetAt) for stmt in program.body):
        return program
    stmts = [stmt for stmt in program.body if isinstance(stmt, itir.SetAt)]
    input_params = set(symbol_ref_utils.collect_symbol_refs([stmt.expr for stmt in stmts]))
    domains = [
        _widen_domain(_resolve(stmt.expr, {}), stmt.domain, stmt.target, array_domain, input_params)
        for stmt, array_domain in zip(stmts, output_domains, strict=True)
    ]
    if all(domain == stmt.domain for stmt, domain in zip(stmts, domains, strict=True)):
        return program
    body = [
        stmt.copy(update={"domain": domain}) for stmt, domain in zip(stmts, domains, strict=True)
    ]
    return program.copy(update={"body": body})
