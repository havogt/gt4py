# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Split a program with halo exchanges into exchange-free segments and the exchanges between them."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence

from gt4py import eve
from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms.constant_folding import ConstantFolding
from gt4py.next.iterator.transforms.place_halo_exchanges import Chain
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_specifications as ts


#: A let in scope at an exchange: the names it binds and their (rewritten) values.
_Let = tuple[tuple[str, itir.Expr], ...]


@dataclasses.dataclass(frozen=True)
class Segment:
    """
    An exchange-free program computing values on the owned points of a horizontal dimension.

    Attributes:
        program: The program, with a single `SetAt` writing `outputs`.
        outputs: Names of the parameters the program writes.
    """

    program: itir.Program
    outputs: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Exchange:
    """
    The exchange of the values computed by the preceding segments.

    Attributes:
        names: Names of the exchanged values, as parameters of the preceding segments.
        extent: The chains of the exchange.
    """

    names: tuple[str, ...]
    extent: tuple[Chain, ...]


@dataclasses.dataclass
class _PendingExchange:
    """One `halo_exchange` node of the program, in the order the rewrite found them."""

    name: str
    arg: itir.Expr
    extent: tuple[Chain, ...]
    type: ts.TypeSpec
    scope: list[_Let]


def _child_nodes(node: eve.concepts.Node) -> Iterable[eve.concepts.Node]:
    for value in node.iter_children_values():
        values = value if isinstance(value, list) else [value]
        yield from (child for child in values if isinstance(child, eve.concepts.Node))


def _free_symbols(expr: itir.Expr) -> set[str]:
    """The symbols an expression reads, not counting lambda parameters."""
    free: set[str] = set()

    def visit(node: eve.concepts.Node, bound: frozenset[str]) -> None:
        if isinstance(node, itir.SymRef):
            if str(node.id) not in bound:
                free.add(str(node.id))
        elif isinstance(node, itir.Lambda):
            visit(node.expr, bound | {str(param.id) for param in node.params})
        else:
            for child in _child_nodes(node):
                visit(child, bound)

    visit(expr, frozenset())
    return free


def _is_projection(expr: itir.Expr) -> bool:
    """Whether the expression only selects elements of parameters, without computing anything."""
    return not any(
        isinstance(node, itir.FunCall) and not cpm.is_call_to(node, ("make_tuple", "tuple_get"))
        for node in expr.pre_walk_values().if_isinstance(itir.FunCall)
    )


def _copy_expr(expr: itir.Expr, type_: ts.TypeSpec) -> itir.Expr:
    """Read a parameter (or a selection of its elements) as a field expression."""
    if isinstance(type_, ts.TupleType):
        return im.make_tuple(
            *(_copy_expr(im.tuple_get(i, expr), t) for i, t in enumerate(type_.types))
        )
    return im.as_fieldop(im.lambda_("__it")(im.deref("__it")))(expr)


def _owned_domain(
    value: itir.Expr, type_: ts.TypeSpec, owned_domains: Mapping[common.Dimension, itir.Expr]
) -> itir.Expr:
    """The owned points of the horizontal dimension, full vertical range, as a SetAt domain."""
    if isinstance(type_, ts.TupleType):
        return im.make_tuple(
            *(
                _owned_domain(im.tuple_get(i, value), t, owned_domains)
                for i, t in enumerate(type_.types)
            )
        )
    assert isinstance(type_, ts.FieldType)
    assert all(dim.kind != common.DimensionKind.LOCAL for dim in type_.dims), type_
    ranges: dict[common.Dimension, tuple[itir.Expr, itir.Expr]] = {}
    for dim in type_.dims:
        if dim.kind == common.DimensionKind.HORIZONTAL:
            ranges[dim] = (im.literal_from_value(0), owned_domains[dim])
        else:
            dim_range = im.call("get_domain_range")(
                value, itir.AxisLiteral(value=dim.value, kind=dim.kind)
            )
            ranges[dim] = (im.tuple_get(0, dim_range), im.tuple_get(1, dim_range))
    return im.domain(common.GridType.UNSTRUCTURED, ranges)


@dataclasses.dataclass
class _RestrictToOwned(eve.NodeTranslator):
    """Intersect the horizontal ranges of a SetAt domain with the owned ranges."""

    owned_domains: Mapping[common.Dimension, itir.Expr]

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        if cpm.is_call_to(node, "named_range"):
            axis, start, stop = node.args
            assert isinstance(axis, itir.AxisLiteral)
            if axis.kind == common.DimensionKind.HORIZONTAL:
                dim = common.Dimension(axis.value, kind=axis.kind)
                start = im.maximum(start, im.literal_from_value(0))
                stop = im.maximum(start, im.minimum(stop, self.owned_domains[dim]))
                return ConstantFolding.apply(im.named_range(axis, start, stop))  # type: ignore[return-value]  # folding an `Expr` gives an `Expr`
        return self.generic_visit(node)


class _Rewriter:
    """Replace every `halo_exchange` by a reference to a new parameter, collecting them."""

    def __init__(self, uids: utils.IDGeneratorPool) -> None:
        self.uids = uids
        self.pending: list[_PendingExchange] = []

    def rewrite(self, expr: itir.Expr, scope: list[_Let]) -> itir.Expr:
        if not isinstance(expr, itir.FunCall):
            return expr
        if cpm.is_call_to(expr, "halo_exchange"):
            return self._exchange(expr, scope)
        if isinstance(expr.fun, itir.Lambda):
            # a let: the arguments are evaluated in the enclosing scope, the body with them bound
            values = [self.rewrite(value, scope) for value in expr.args]
            inner = [
                *scope,
                tuple(
                    (str(param.id), value)
                    for param, value in zip(expr.fun.params, values, strict=True)
                ),
            ]
            body = self.rewrite(expr.fun.expr, inner)
            if body is expr.fun.expr and all(
                new is old for new, old in zip(values, expr.args, strict=True)
            ):
                return expr
            return itir.FunCall(fun=itir.Lambda(params=expr.fun.params, expr=body), args=values)
        fun = self.rewrite(expr.fun, scope)
        args = [self.rewrite(arg, scope) for arg in expr.args]
        if fun is expr.fun and all(new is old for new, old in zip(args, expr.args, strict=True)):
            return expr
        return itir.FunCall(fun=fun, args=args)

    def _exchange(self, node: itir.FunCall, scope: list[_Let]) -> itir.Expr:
        arg, extent = node.args
        assert isinstance(extent, itir.FunCall)
        chains = [
            tuple(
                offset.value
                for offset in chain.args  # type: ignore[attr-defined]  # chains of offset literals
            )
            for chain in extent.args
        ]
        assert isinstance(node.type, ts.TypeSpec)
        name = next(self.uids["__exchanged"])
        self.pending.append(
            _PendingExchange(
                name=name,
                arg=self.rewrite(arg, scope),
                extent=tuple(chains),
                type=node.type,
                scope=list(scope),
            )
        )
        return im.ref(name)


def _close(expr: itir.Expr, scope: Sequence[_Let]) -> itir.Expr:
    """Wrap the expression in the lets of the scope it reads, directly or transitively."""
    free = _free_symbols(expr)
    for let in reversed(scope):
        used = [(name, value) for name, value in let if name in free]
        if used:
            expr = im.let(*used)(expr)
            free -= {name for name, _ in used}
            free = free.union(*(_free_symbols(value) for _, value in used))
    return expr


def _make_program(
    program: itir.Program,
    expr: itir.Expr,
    target: itir.Expr,
    domain: itir.Expr,
    new_params: Mapping[str, ts.TypeSpec],
    uids: utils.IDGeneratorPool,
    offset_provider_type: common.OffsetProviderType,
) -> itir.Program:
    free = _free_symbols(expr) | _free_symbols(target) | _free_symbols(domain)
    segment = itir.Program(
        id=next(uids["__segment"]),
        function_definitions=program.function_definitions,
        params=[param for param in program.params if str(param.id) in free]
        + [im.sym(name, type_) for name, type_ in new_params.items() if name in free],
        declarations=program.declarations,
        body=[itir.SetAt(expr=expr, target=target, domain=domain)],
    )
    return type_inference.infer(segment, offset_provider_type=offset_provider_type)


def _exchange_segment(
    pending: _PendingExchange,
    program: itir.Program,
    owned_domains: Mapping[common.Dimension, itir.Expr],
    exchanged: Mapping[str, ts.TypeSpec],
    uids: utils.IDGeneratorPool,
    offset_provider_type: common.OffsetProviderType,
) -> Segment:
    """The segment computing the exchanged value on the owned points of its dimension."""
    # a `SetAt` needs a computed value
    arg = _copy_expr(pending.arg, pending.type) if _is_projection(pending.arg) else pending.arg
    expr = _close(arg, pending.scope)
    segment = _make_program(
        program,
        expr,
        im.ref(pending.name),
        _owned_domain(im.ref(pending.name), pending.type, owned_domains),
        {**exchanged, pending.name: pending.type},
        uids,
        offset_provider_type,
    )
    return Segment(program=segment, outputs=(pending.name,))


def _final_segment(
    program: itir.Program,
    stmt: itir.SetAt,
    expr: itir.Expr,
    pendings: Sequence[_PendingExchange],
    owned_domains: Mapping[common.Dimension, itir.Expr],
    uids: utils.IDGeneratorPool,
    offset_provider_type: common.OffsetProviderType,
) -> Segment:
    """The segment computing the original outputs, reading the exchanged values as parameters."""
    domain = _RestrictToOwned(owned_domains).visit(stmt.domain)
    outputs = tuple(
        str(node.id) for node in stmt.target.pre_walk_values().if_isinstance(itir.SymRef)
    )
    exchanged = {p.name: p.type for p in pendings}
    segment = _make_program(
        program, expr, stmt.target, domain, exchanged, uids, offset_provider_type
    )
    return Segment(program=segment, outputs=outputs)


def _referenced_symbols(segment: Segment) -> set[str]:
    return {str(node.id) for node in segment.program.pre_walk_values().if_isinstance(itir.SymRef)}


def _merge_exchanges(items: list[Segment | Exchange]) -> list[Segment | Exchange]:
    """Merge an exchange into the previous one if they have the same extent and are independent."""
    merged: list[Segment | Exchange] = []
    for item in items:
        if (
            isinstance(item, Exchange)
            and len(merged) >= 2
            and isinstance(merged[-1], Segment)
            and isinstance(merged[-2], Exchange)
            and merged[-2].extent == item.extent
            and not _referenced_symbols(merged[-1]) & set(merged[-2].names)
        ):
            merged[-2] = Exchange(names=merged[-2].names + item.names, extent=item.extent)
            merged.append(merged.pop(-2))
            continue
        merged.append(item)
    return merged


def split_at_halo_exchanges(
    program: itir.Program,
    *,
    offset_provider_type: common.OffsetProviderType,
    uids: utils.IDGeneratorPool,
    owned_domains: Mapping[common.Dimension, itir.Expr],
) -> list[Segment | Exchange]:
    """
    Split a program with halo exchanges into segments and exchanges, in dependency order.

    Every `halo_exchange` becomes a segment computing its argument on the owned points of the
    argument's horizontal dimension, followed by the exchange of the values it wrote. A last
    segment computes the original outputs, with the exchanged values as parameters. Values that
    are not exchanged are recomputed in every segment that reads them.

    Exchanges that directly follow each other, have the same extent and are independent of each
    other are merged into one. The order of the items depends on the program only.

    Args:
        program: A program with a single `SetAt` and `halo_exchange` calls, as
            `place_halo_exchanges` produces it.
        offset_provider_type: The offset provider type.
        uids: The generator for the names of the segments and exchanged values.
        owned_domains: For every horizontal dimension, an expression for the number of owned
            points of the dimension; the owned points are its range from zero.

    Returns:
        The segments and exchanges, starting with the first exchanged value and ending with the
        original outputs.
    """
    program = type_inference.infer(program, offset_provider_type=offset_provider_type)
    (stmt,) = program.body
    assert isinstance(stmt, itir.SetAt)

    rewriter = _Rewriter(uids)
    expr = rewriter.rewrite(stmt.expr, [])

    items: list[Segment | Exchange] = []
    exchanged: dict[str, ts.TypeSpec] = {}
    for pending in rewriter.pending:
        items.append(
            _exchange_segment(
                pending, program, owned_domains, exchanged, uids, offset_provider_type
            )
        )
        exchanged[pending.name] = pending.type
        items.append(Exchange(names=(pending.name,), extent=pending.extent))
    items.append(
        _final_segment(
            program, stmt, expr, rewriter.pending, owned_domains, uids, offset_provider_type
        )
    )
    return _merge_exchanges(items)
