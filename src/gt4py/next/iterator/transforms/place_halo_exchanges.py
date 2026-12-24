# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Place the halo exchanges a field operator needs to compute its outputs on owned points."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Callable, Iterable, Mapping
from typing import TypeAlias

from gt4py import eve
from gt4py.next import common, utils
from gt4py.next.iterator import builtins, ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
from gt4py.next.iterator.transforms import connectivity_chains, trace_shifts
from gt4py.next.iterator.transforms.cse import CommonSubexpressionElimination
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_info, type_specifications as ts


#: Names of the neighbor connectivities applied, starting from the owned points of the first one.
Chain: TypeAlias = tuple[str, ...]
IsAvailable: TypeAlias = Callable[[str | None, Chain], bool]


class InfeasibleHaloExchangeError(ValueError):
    """No placement of halo exchanges makes all reads valid."""

    def __init__(self, input_name: str, chain: Chain) -> None:
        super().__init__(
            f"No placement of halo exchanges is valid: input '{input_name}' is read at the end of "
            f"the chain {chain}, where it is not available."
        )
        self.input_name = input_name
        self.chain = chain


@dataclasses.dataclass(frozen=True)
class HaloViolation:
    """
    A read of a value on points where it is not valid.

    Attributes:
        value: The name of the input or a description of the exchange.
        chain: The chain leading to the points.
        reason: Why the value is not valid there.
    """

    value: str
    chain: Chain
    reason: str


def _on_whole_chain(is_available: IsAvailable) -> IsAvailable:
    """Require all points on the way to the end of a chain to be in the local halo, too."""

    @functools.cache
    def is_available_on_whole_chain(name: str | None, chain: Chain) -> bool:
        return all(is_available(None, chain[:i]) for i in range(1, len(chain))) and is_available(
            name, chain
        )

    return is_available_on_whole_chain


def _unused_prefix(program: itir.Program, prefix: str) -> str:
    """Prepend underscores to `prefix` until no symbol of the program starts with it."""
    names = {
        str(node.id) for node in program.pre_walk_values().if_isinstance(itir.Sym, itir.SymRef)
    }
    while any(name.startswith(prefix) for name in names):
        prefix = f"_{prefix}"
    return prefix


def _is_horizontal(type_: ts.TypeSpec) -> bool:
    return any(
        dim.kind == common.DimensionKind.HORIZONTAL
        for el in type_info.primitive_constituents(type_)
        for dim in type_info.extract_dims(el)
    )


def _is_exchangeable(type_: ts.TypeSpec) -> bool:
    """Fields with a value per neighbor are not exchanged."""
    return all(
        isinstance(el, ts.FieldType)
        and not isinstance(el.dtype, ts.ListType)
        and all(dim.kind != common.DimensionKind.LOCAL for dim in el.dims)
        for el in type_info.primitive_constituents(type_)
    )


@dataclasses.dataclass(frozen=True)
class _Value:
    """
    A field or a tuple of fields: an input, or the result of an `as_fieldop` or `column_reduce`.

    Attributes:
        expr: The expression computing the value, or the access to the input.
        input_name: The program parameter, `None` for a computed value.
        reads: The values read to compute this one, with the chain leading to each read.
    """

    expr: itir.Expr
    input_name: str | None
    num_fields: int
    is_exchangeable: bool
    reads: tuple[tuple[int, Chain], ...] = ()


#: The values an expression may evaluate to, nested like the expression if it is a tuple.
_Values: TypeAlias = "frozenset[int] | tuple[_Values, ...]"


def _indices(values: _Values) -> list[int]:
    return sorted(frozenset().union(*utils.flatten_nested_tuple((values,))))


@dataclasses.dataclass
class _Graph:
    """Horizontal data flow of a program; every value is listed after the values it reads."""

    offset_provider_type: common.OffsetProviderType
    values: list[_Value] = dataclasses.field(default_factory=list)
    outputs: list[int] = dataclasses.field(default_factory=list)

    @classmethod
    def from_program(
        cls, program: itir.Program, offset_provider_type: common.OffsetProviderType
    ) -> _Graph:
        graph = cls(offset_provider_type)
        params = {}
        for param in program.params:
            assert isinstance(param.type, ts.TypeSpec)
            params[str(param.id)] = graph._add_input(str(param.id), im.ref(param.id), param.type)
        assert isinstance(program.body[0], itir.SetAt)
        graph.outputs = _indices(graph._add_expr(program.body[0].expr, params))
        return graph

    def _add(self, value: _Value) -> _Values:
        self.values.append(value)
        return frozenset({len(self.values) - 1})

    def _add_input(self, name: str, expr: itir.Expr, type_: ts.TypeSpec) -> _Values:
        if isinstance(type_, ts.TupleType):
            return tuple(
                self._add_input(name, im.tuple_get(i, expr), t) for i, t in enumerate(type_.types)
            )
        if not _is_horizontal(type_):
            return frozenset()
        return self._add(_Value(expr, name, 1, _is_exchangeable(type_)))

    def _add_computed(self, expr: itir.FunCall, reads: Iterable[tuple[int, Chain]]) -> _Values:
        assert isinstance(expr.type, ts.TypeSpec)
        if not _is_horizontal(expr.type):
            return frozenset()
        num_fields = len(list(type_info.primitive_constituents(expr.type)))
        return self._add(
            _Value(expr, None, num_fields, _is_exchangeable(expr.type), tuple(sorted(set(reads))))
        )

    def _add_expr(self, expr: itir.Expr, env: Mapping[str, _Values]) -> _Values:
        if isinstance(expr, itir.SymRef):
            return env[str(expr.id)]
        if isinstance(expr, itir.Literal):
            return frozenset()
        if cpm.is_applied_as_fieldop(expr):
            shifts_per_arg = trace_shifts.trace_stencil(expr.fun.args[0], num_args=len(expr.args))
            reads = [
                (source, connectivity_chains.Access().shifted(shift, self.offset_provider_type))
                for arg, shifts in zip(expr.args, shifts_per_arg, strict=True)
                for source in _indices(self._add_expr(arg, env))
                for shift in shifts
            ]
            return self._add_computed(expr, [(source, access.chain) for source, access in reads])
        if cpm.is_call_to(expr, "column_reduce"):
            sources = _indices(self._add_expr(expr.args[2], env))
            return self._add_computed(expr, [(source, ()) for source in sources])
        if cpm.is_let(expr):
            assert isinstance(expr.fun, itir.Lambda)
            args = {
                str(param.id): self._add_expr(arg, env)
                for param, arg in zip(expr.fun.params, expr.args, strict=True)
            }
            return self._add_expr(expr.fun.expr, {**env, **args})
        if cpm.is_call_to(expr, "make_tuple"):
            return tuple(self._add_expr(arg, env) for arg in expr.args)
        if cpm.is_call_to(expr, "tuple_get"):
            assert isinstance(expr.args[0], itir.Literal)
            values = self._add_expr(expr.args[1], env)
            return values[int(expr.args[0].value)] if isinstance(values, tuple) else values
        if cpm.is_call_to(expr, ("if_", "concat_where")):
            _, true_branch, false_branch = expr.args
            return connectivity_chains.union(  # type: ignore[return-value]  # generic in the set elements
                self._add_expr(true_branch, env),  # type: ignore[arg-type]
                self._add_expr(false_branch, env),  # type: ignore[arg-type]
            )
        if cpm.is_call_to(expr, "broadcast"):
            return self._add_expr(expr.args[0], env)
        if cpm.is_call_to(
            expr, ("index", "cast_", *builtins.ARITHMETIC_BUILTINS, *builtins.TYPE_BUILTINS)
        ):
            return frozenset()
        raise ValueError(f"Unsupported expression: '{expr}'.")


@dataclasses.dataclass(frozen=True)
class _Demand:
    """
    A request for a value at the end of a chain, together with the reads causing it.

    Attributes:
        num_candidates: Number of values on the way that can be exchanged instead.
        reader: The value and the chain it is requested at itself, `None` for an output.
    """

    num_candidates: int
    reader: tuple[int, Chain] | None


@dataclasses.dataclass
class _PlacementSearch:
    """
    Find the cheapest set of values to exchange.

    A request that cannot be served starts at an output or an exchanged value and ends at an input
    or an exchanged value. It persists as long as no value in between, or the input itself, is
    exchanged. So every valid set that extends the current one contains one of them, and the
    branches 'the k-th one is the first on the way that is exchanged' cover all these sets, each
    once. That value is then exchanged at least on the points the request passes through, which
    must be available. A set without unserved request is not extended: that only adds fields.
    The number of fields is increased until a valid set is found.
    """

    graph: _Graph
    is_available: IsAvailable
    best: tuple[tuple, dict[int, list[Chain]]] | None = None
    budget: int = 0
    budget_exceeded: bool = False

    def run(self) -> dict[int, list[Chain]]:
        """Return the extent of each value to exchange."""
        for self.budget in itertools.count():
            self.budget_exceeded = False
            self._extend(frozenset(), frozenset())
            if self.best is not None:
                return self.best[1]
            if not self.budget_exceeded:
                break
        unserved = self._unserved(self._demands(frozenset(), frozenset()), frozenset(), frozenset())
        assert unserved is not None
        input_name = self.graph.values[unserved[0]].input_name
        assert input_name is not None
        raise InfeasibleHaloExchangeError(input_name, unserved[1])

    def _extend(self, exchanged: frozenset[int], excluded: frozenset[int]) -> None:
        demands = self._demands(exchanged, excluded)
        unserved = self._unserved(demands, exchanged, excluded)
        num_fields = sum(self.graph.values[i].num_fields for i in exchanged)
        if unserved is None:
            extents = {i: sorted(chain for chain in demands[i] if chain) for i in sorted(exchanged)}
            chains = [chain for extent in extents.values() for chain in extent]
            cost = (
                num_fields,
                sum(len(chain) for chain in chains),
                len(chains),
                sorted(-i for i in exchanged),
            )
            if self.best is None or cost < self.best[0]:
                self.best = (cost, extents)
            return
        for candidate in self._candidates(demands, unserved, exchanged, excluded):
            if num_fields + self.graph.values[candidate].num_fields <= self.budget:
                self._extend(exchanged | {candidate}, excluded)
            else:
                self.budget_exceeded = True
            excluded = excluded | {candidate}

    def _is_candidate(
        self, index: int, chain: Chain, exchanged: frozenset[int], excluded: frozenset[int]
    ) -> bool:
        return (
            self.graph.values[index].is_exchangeable
            and index not in exchanged
            and index not in excluded
            and self._is_reachable(None, chain)
        )

    def _is_reachable(self, name: str | None, chain: Chain) -> bool:
        return not chain or self.is_available(name, chain)

    def _demands(
        self, exchanged: frozenset[int], excluded: frozenset[int]
    ) -> list[dict[Chain, _Demand]]:
        """Collect where each value is requested, keeping the way with the fewest candidates."""
        demands: list[dict[Chain, _Demand]] = [{} for _ in self.graph.values]
        for output in self.graph.outputs:
            demands[output][()] = _Demand(0, None)
        for index in reversed(range(len(self.graph.values))):
            if not demands[index]:
                continue
            requests = (
                {(): 0}
                if index in exchanged
                else {
                    chain: demand.num_candidates
                    + self._is_candidate(index, chain, exchanged, excluded)
                    for chain, demand in demands[index].items()
                }
            )
            for source, step in self.graph.values[index].reads:
                for chain, num_candidates in requests.items():
                    known = demands[source].get(chain + step)
                    if known is None or num_candidates < known.num_candidates:
                        demands[source][chain + step] = _Demand(num_candidates, (index, chain))
        return demands

    def _unserved(
        self,
        demands: list[dict[Chain, _Demand]],
        exchanged: frozenset[int],
        excluded: frozenset[int],
    ) -> tuple[int, Chain] | None:
        """Return the request with the fewest candidates among those that cannot be served."""
        unserved = {
            (index, chain): demand.num_candidates
            + self._is_candidate(index, chain, exchanged, excluded)
            for index, value in enumerate(self.graph.values)
            if index in exchanged or value.input_name is not None
            for chain, demand in demands[index].items()
            if not self._is_reachable(None if index in exchanged else value.input_name, chain)
        }
        return min(unserved, key=lambda request: unserved[request], default=None)

    def _candidates(
        self,
        demands: list[dict[Chain, _Demand]],
        unserved: tuple[int, Chain],
        exchanged: frozenset[int],
        excluded: frozenset[int],
    ) -> list[int]:
        """List the candidates of a request, beginning where the request starts."""
        candidates = []
        request: tuple[int, Chain] | None = unserved
        while request is not None:
            index, chain = request
            if index in exchanged and request != unserved:
                break
            if self._is_candidate(index, chain, exchanged, excluded):
                candidates.append(index)
            request = demands[index][chain].reader
        return candidates[::-1]


@dataclasses.dataclass(frozen=True)
class _CanonicalizeStencilParams(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """
    Name the parameters of stencils by position.

    This makes equal stencils comparable::

        (⇑(λ(it) → ·it))(a) + (⇑(λ(it_) → ·it_))(a)
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    prefix: str

    def visit_FunCall(self, node: itir.FunCall, **kwargs) -> itir.FunCall:
        if cpm.is_call_to(node, "as_fieldop"):
            stencil, *domain = node.args
            return im.call("as_fieldop")(self.visit(stencil, names={}, depth=0), *domain)
        return self.generic_visit(node, **kwargs)

    def visit_Lambda(
        self, node: itir.Lambda, *, names: dict[str, str] | None = None, depth: int = 0
    ) -> itir.Lambda:
        if names is None:
            return self.generic_visit(node)
        params = [f"{self.prefix}{depth + i}" for i in range(len(node.params))]
        names = {**names, **{str(p.id): n for p, n in zip(node.params, params, strict=True)}}
        return im.lambda_(*params)(
            self.visit(node.expr, names=names, depth=depth + len(node.params))
        )

    def visit_SymRef(
        self, node: itir.SymRef, *, names: dict[str, str] | None = None, **kwargs
    ) -> itir.SymRef:
        return im.ref(names[node.id]) if names and node.id in names else node


@dataclasses.dataclass(frozen=True)
class _InsertExchanges(eve.PreserveLocationVisitor, eve.NodeTranslator):
    PRESERVED_ANNEX_ATTRS = ("domain",)

    #: Extents of the computed values to exchange, by `id` of the expression.
    extents: dict[int, list[Chain]]

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        extent = self.extents.get(id(node))
        node = self.generic_visit(node)
        return node if extent is None else im.halo_exchange(node, extent)


def _exchange_input(
    expr: itir.Expr, type_: ts.TypeSpec, extents: Mapping[itir.Expr, list[Chain]]
) -> itir.Expr:
    if expr in extents:
        return im.halo_exchange(expr, extents[expr])
    if isinstance(type_, ts.TupleType):
        return im.make_tuple(
            *(_exchange_input(im.tuple_get(i, expr), t, extents) for i, t in enumerate(type_.types))
        )
    return expr


def _check_no_horizontal_displacement(
    program: itir.Program, offset_provider_type: common.OffsetProviderType
) -> None:
    for node in program.pre_walk_values().if_isinstance(itir.OffsetLiteral, itir.CartesianOffset):
        if isinstance(node, itir.CartesianOffset):
            kind = node.codomain.kind
        elif isinstance(node.value, str) and isinstance(
            dim := common.get_offset_type(offset_provider_type, node.value), common.Dimension
        ):
            kind = dim.kind
        else:
            continue
        if kind == common.DimensionKind.HORIZONTAL:
            raise NotImplementedError("Cartesian offsets in horizontal dimensions.")


def place_halo_exchanges(
    program: itir.Program,
    *,
    offset_provider_type: common.OffsetProviderType,
    uids: utils.IDGeneratorPool,
    is_available: IsAvailable,
) -> itir.Program:
    """
    Insert the cheapest set of halo exchanges that makes the outputs valid on owned points.

    With `f` and `g` reading their argument on the neighbors, and only one level of neighbors
    available::

        out ← f(g(a))  →  out ← f(halo_exchange(g(a), extent))

    The cost of a set is, in lexicographic order, the number of exchanged fields, the summed
    length of the chains in the extents and the number of these chains. Among equal ones, the
    values closest to the outputs are exchanged. Only results of `as_fieldop` and `column_reduce`
    and inputs are exchanged, and tuples returned by an `as_fieldop` only as a whole. Vertical
    offsets are ignored, as whole columns are exchanged.

    The placement depends on the program and the answers of `is_available` only. It is the same
    on all ranks if these are.

    Args:
        program: A single `SetAt` as generated for a field operator, without halo exchanges.
        offset_provider_type: The offset provider type.
        uids: The generator for names of extracted common subexpressions.
        is_available: Tells whether the points at the end of a chain are in the local halo of
            every rank and, if the name of an input is given, whether it is valid there. As values
            are computed on all points along a chain, it is also asked for the points on the way.

    Returns:
        The normalized program with the exchanges.

    Raises:
        InfeasibleHaloExchangeError: If no set of exchanges is sufficient.
    """
    program = connectivity_chains.normalize_program(program, offset_provider_type, uids=uids)
    _check_no_horizontal_displacement(program, offset_provider_type)
    program = _CanonicalizeStencilParams(_unused_prefix(program, "__stencil_arg")).visit(program)
    program = CommonSubexpressionElimination.apply(
        program, offset_provider_type=offset_provider_type, uids=uids
    )
    # besides the types this ensures that no two expressions are the same object
    program = type_inference.infer(program, offset_provider_type=offset_provider_type)

    graph = _Graph.from_program(program, offset_provider_type)
    extents = _PlacementSearch(graph, _on_whole_chain(is_available)).run()

    exchanged = [(graph.values[i], extent) for i, extent in extents.items()]
    computed = {id(v.expr): extent for v, extent in exchanged if v.input_name is None}
    inputs = {v.expr: extent for v, extent in exchanged if v.input_name is not None}
    input_names = {v.input_name for v, _ in exchanged}

    (stmt,) = program.body
    assert isinstance(stmt, itir.SetAt)
    expr = _InsertExchanges(computed).visit(stmt.expr)
    exchanged_inputs = [
        (str(p.id), _exchange_input(im.ref(p.id), p.type, inputs))  # type: ignore[arg-type]  # params are typed
        for p in program.params
        if str(p.id) in input_names
    ]
    if exchanged_inputs:
        expr = im.let(*exchanged_inputs)(expr)
    program = itir.Program(
        id=program.id,
        function_definitions=program.function_definitions,
        params=program.params,
        declarations=program.declarations,
        body=[itir.SetAt(expr=expr, domain=stmt.domain, target=stmt.target)],
        location=program.location,
    )
    return type_inference.infer(program, offset_provider_type=offset_provider_type)


@dataclasses.dataclass
class _LabelExchanges(eve.PreserveLocationVisitor, eve.NodeTranslator):
    """Make every exchange read a symbol of its own at the points where its result is read."""

    PRESERVED_ANNEX_ATTRS = ("domain",)

    prefix: str
    extents: dict[str, list[Chain]] = dataclasses.field(default_factory=dict)

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        node = self.generic_visit(node)
        if not cpm.is_call_to(node, "halo_exchange"):
            return node
        label = f"halo_exchange #{len(self.extents)}"
        self.extents[label] = [
            tuple(offset.value for offset in chain.args)
            for chain in node.args[1].args  # type: ignore[attr-defined]
        ]
        return im.if_(True, itir.SymRef(id=f"{self.prefix}{len(self.extents) - 1}"), node)


def _horizontal_reads(accesses: connectivity_chains.Accesses, type_: ts.TypeSpec) -> list[Chain]:
    if isinstance(type_, ts.TupleType):
        elements = accesses if isinstance(accesses, tuple) else (accesses,) * len(type_.types)
        return [c for a, t in zip(elements, type_.types) for c in _horizontal_reads(a, t)]
    if not _is_horizontal(type_):
        return []
    return [access.chain for access in connectivity_chains.flatten(accesses)]


def check_halo_validity(
    program: itir.Program,
    *,
    offset_provider_type: common.OffsetProviderType,
    is_available: IsAvailable,
) -> list[HaloViolation]:
    """
    Check that a program with halo exchanges reads no invalid values.

    Args:
        program: A single `SetAt` as generated for a field operator.
        offset_provider_type: The offset provider type.
        is_available: See `place_halo_exchanges`.

    Returns:
        The reads of inputs that are not available and the reads of exchanged values outside of
        the extent of the exchange, and the extents that are not in the local halo.
    """
    program = connectivity_chains.normalize_program(
        program, offset_provider_type, uids=utils.IDGeneratorPool()
    )
    _check_no_horizontal_displacement(program, offset_provider_type)
    is_available = _on_whole_chain(is_available)
    assert isinstance(program.body[0], itir.SetAt)
    labeler = _LabelExchanges(_unused_prefix(program, "__halo_exchange_"))
    accesses = connectivity_chains.trace_expr(
        labeler.visit(program.body[0].expr),
        frozenset({connectivity_chains.Access()}),
        offset_provider_type,
    )

    violations = [
        HaloViolation(str(param.id), chain, "input not available")
        for param in program.params
        for chain in sorted(
            set(_horizontal_reads(accesses.get(str(param.id), frozenset()), param.type))  # type: ignore[arg-type]  # params are typed
        )
        if chain and not is_available(str(param.id), chain)
    ]
    for i, (label, extent) in enumerate(labeler.extents.items()):
        reads = connectivity_chains.flatten(accesses.get(f"{labeler.prefix}{i}", frozenset()))
        violations += [
            HaloViolation(label, chain, "extent not in the local halo")
            for chain in extent
            if not is_available(None, chain)
        ]
        violations += [
            HaloViolation(label, chain, "read outside of the extent")
            for chain in sorted({access.chain for access in reads})
            if chain and chain not in extent
        ]
    return violations
