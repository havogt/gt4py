# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Place the halo exchanges a field operator needs to compute its outputs."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TypeAlias

import numpy as np

from gt4py import eve
from gt4py._core import definitions as core_defs
from gt4py.next import common, utils
from gt4py.next.iterator import builtins, ir as itir
from gt4py.next.iterator.ir_utils import (
    common_pattern_matcher as cpm,
    domain_utils,
    ir_makers as im,
)
from gt4py.next.iterator.transforms import (
    group_halo_exchanges,
    remap_symbols,
    symbol_ref_utils,
    trace_shifts,
    unread_halo_exchanges,
)
from gt4py.next.iterator.transforms.cse import CommonSubexpressionElimination
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_info, type_specifications as ts


#: Names of the neighbor connectivities applied, starting from the owned points of the first one.
Chain: TypeAlias = tuple[str, ...]
IsAvailable: TypeAlias = Callable[[str | None, Chain], bool]


@dataclasses.dataclass(frozen=True)
class HaloDescription:
    """
    The part of a distributed grid that is stored on this rank.

    Attributes:
        is_available: Tells whether the points at the end of a chain are in the local halo of
            every rank and, if the name of an input is given, whether it is valid there. As values
            are computed on all points along a chain, it is also asked for the points on the way.
            The answers must be the same on all ranks.
        owned_domains: The points owned by this rank, for every horizontal dimension.
        local_domains: The points stored on this rank, owned or not, for every horizontal dimension.
        rank_dependent_params: The values on this rank of the scalar program parameters that may
            have other values on other ranks, such as the bounds of horizontal domains.
        output_extents: For every output, with tuples flattened, the chains at whose ends it has to
            be valid besides the owned points. Empty if this is the case for none. The domain of an
            output must contain these points, and the conditions of a `concat_where` must select the
            same branch there as on the rank that owns the point. The extents must be the same on
            all ranks.
    """

    is_available: IsAvailable
    owned_domains: Mapping[common.Dimension, domain_utils.SymbolicRange]
    local_domains: Mapping[common.Dimension, domain_utils.SymbolicRange]
    rank_dependent_params: Mapping[str, core_defs.Scalar] = dataclasses.field(default_factory=dict)
    output_extents: tuple[tuple[Chain, ...], ...] = ()


class InfeasibleHaloExchangeError(ValueError):
    """No placement of halo exchanges makes all reads valid."""

    def __init__(self, input_name: str | None, chain: Chain) -> None:
        value = "a computed value without inputs" if input_name is None else f"input '{input_name}'"
        super().__init__(
            f"No placement of halo exchanges is valid: {value} is read at the end of "
            f"the chain {chain}, where it is not available."
        )
        self.input_name = input_name
        self.chain = chain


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
    A field or a tuple of fields: an input, or the result of an `as_fieldop`.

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


def _union(*values: _Values) -> _Values:
    if not any(isinstance(value, tuple) for value in values):
        return frozenset().union(*values)  # type: ignore[arg-type]
    length = max(len(value) for value in values if isinstance(value, tuple))
    promoted = [
        (*value, *([frozenset()] * (length - len(value))))
        if isinstance(value, tuple)
        else (value,) * length
        for value in values
    ]
    return tuple(_union(*elements) for elements in zip(*promoted))


def _indices(values: _Values) -> list[int]:
    return sorted(frozenset().union(*utils.flatten_nested_tuple((values,))))


def _values_per_field(values: _Values, type_: ts.TypeSpec) -> list[list[int]]:
    """Return the values each field of a (nested) tuple may evaluate to."""
    if not isinstance(type_, ts.TupleType):
        return [_indices(values)]
    elements = values if isinstance(values, tuple) else (values,) * len(type_.types)
    return [
        field
        for element, t in zip(elements, type_.types, strict=True)
        for field in _values_per_field(element, t)
    ]


def _chain(
    shift: tuple[
        itir.OffsetLiteral | itir.Literal | itir.CartesianOffset | trace_shifts.Sentinel, ...
    ],
    offset_provider_type: common.OffsetProviderType,
) -> Chain:
    return tuple(
        offset.value
        for offset in shift[::2]
        if isinstance(offset, itir.OffsetLiteral)
        and isinstance(
            common.get_offset_type(offset_provider_type, offset.value),
            common.NeighborConnectivityType,
        )
    )


def _check_output_extents(
    output_extents: Sequence[Sequence[Chain]],
    type_: ts.TypeSpec,
    offset_provider_type: common.OffsetProviderType,
) -> None:
    """Check that there is an extent for each output, with chains that end at its points."""
    output_types = list(type_info.primitive_constituents(type_))
    if len(output_extents) != len(output_types):
        raise ValueError(
            f"Expected the extents of {len(output_types)} outputs, got {len(output_extents)}."
        )
    for i, (extent, output_type) in enumerate(zip(output_extents, output_types, strict=True)):
        for chain in extent:
            connectivities = [offset_provider_type.get(name) for name in chain]
            is_connected = all(
                isinstance(c, common.NeighborConnectivityType) for c in connectivities
            ) and all(
                a.codomain == b.source_dim  # type: ignore[union-attr]  # checked above
                for a, b in itertools.pairwise(connectivities)
            )
            if not (
                is_connected
                and chain
                and connectivities[-1].codomain in type_info.extract_dims(output_type)  # type: ignore[union-attr]  # checked above
            ):
                raise ValueError(f"The chain {chain} does not end at points of output {i}.")


@dataclasses.dataclass
class _Graph:
    """Horizontal data flow of a program; every value is listed after the values it reads."""

    offset_provider_type: common.OffsetProviderType
    values: list[_Value] = dataclasses.field(default_factory=list)
    #: The values to compute, with the chains at whose ends they have to be valid.
    outputs: list[tuple[int, Chain]] = dataclasses.field(default_factory=list)

    @classmethod
    def from_program(
        cls,
        program: itir.Program,
        offset_provider_type: common.OffsetProviderType,
        output_extents: Sequence[Sequence[Chain]] = (),
    ) -> _Graph:
        graph = cls(offset_provider_type)
        params = {}
        for param in program.params:
            assert isinstance(param.type, ts.TypeSpec)
            params[str(param.id)] = graph._add_input(str(param.id), im.ref(param.id), param.type)
        assert isinstance(program.body[0], itir.SetAt)
        expr = program.body[0].expr
        assert isinstance(expr.type, ts.TypeSpec)
        if output_extents:
            _check_output_extents(output_extents, expr.type, offset_provider_type)
        outputs = _values_per_field(graph._add_expr(expr, params), expr.type)
        graph.outputs = sorted(
            {
                (index, chain)
                for indices, extent in zip(
                    outputs, output_extents or [()] * len(outputs), strict=True
                )
                for index in indices
                for chain in ((), *extent)
            }
        )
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
                (source, _chain(shift, self.offset_provider_type))
                for arg, shifts in zip(expr.args, shifts_per_arg, strict=True)
                for source in _indices(self._add_expr(arg, env))
                for shift in shifts
            ]
            return self._add_computed(expr, reads)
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
            return _union(self._add_expr(true_branch, env), self._add_expr(false_branch, env))
        if cpm.is_call_to(expr, "broadcast"):
            return self._add_expr(expr.args[0], env)
        if cpm.is_call_to(
            expr, ("index", "cast_", *builtins.ARITHMETIC_BUILTINS, *builtins.TYPE_BUILTINS)
        ):
            return frozenset()
        raise ValueError(f"Unsupported expression: '{expr}'.")


@dataclasses.dataclass
class _IntegerProgram:
    """Minimize linear costs of variables between 0 and 1 subject to linear constraints."""

    is_integer: list[bool] = dataclasses.field(default_factory=list)
    constraints: list[tuple[dict[int, int], int]] = dataclasses.field(default_factory=list)

    def add_variable(self, *, is_integer: bool = False) -> int:
        self.is_integer.append(is_integer)
        return len(self.is_integer) - 1

    def add_constraint(self, coefficients: dict[int, int], lower_bound: int) -> None:
        self.constraints.append((coefficients, lower_bound))

    def minimize(self, cost: Mapping[int, int]) -> int | None:
        """Return the minimal cost, `None` if the constraints cannot be fulfilled."""
        try:
            import scipy.optimize
            import scipy.sparse
        except ImportError as error:
            raise ImportError(
                "Placing halo exchanges requires 'scipy', e.g. from 'gt4py[standard]'."
            ) from error

        entries = [(i, j, c) for i, (row, _) in enumerate(self.constraints) for j, c in row.items()]
        rows, columns, coefficients = zip(*entries)
        num_variables = len(self.is_integer)
        cost_vector = np.zeros(num_variables)
        cost_vector[list(cost.keys())] = list(cost.values())
        result = scipy.optimize.milp(
            cost_vector,
            constraints=scipy.optimize.LinearConstraint(
                scipy.sparse.csr_array(
                    (np.asarray(coefficients, dtype=float), (rows, columns)),
                    shape=(len(self.constraints), num_variables),
                ),
                lb=[bound for _, bound in self.constraints],
            ),
            bounds=scipy.optimize.Bounds(0, 1),
            integrality=np.asarray(self.is_integer, dtype=int),
            options={"mip_rel_gap": 0},
        )
        if result.status == 2:  # infeasible
            return None
        if result.status != 0:
            raise RuntimeError(f"Search for halo exchanges failed: {result.message}")
        return round(result.fun)


@dataclasses.dataclass
class _PlacementSearch:
    """
    Find the cheapest set of values to exchange.

    The integer program has a variable for each exchangeable value, which is 1 if the value is
    exchanged, and one for each value and chain, which is 1 if the value is requested at the end
    of the chain. A request for a value that is not exchanged causes requests for the values it
    reads, with longer chains. An exchanged value is computed on owned points, and is available
    where the points at the end of the chain are in the local halo.
    """

    graph: _Graph
    is_available: IsAvailable

    def run(self) -> dict[int, list[Chain]]:
        """Return the extent of each value to exchange."""
        unserved = self._unserved()
        if unserved is None:
            return {}
        exchanged = self._cheapest_set()
        if exchanged is None:
            index, chain = unserved
            raise InfeasibleHaloExchangeError(self.graph.values[index].input_name, chain)
        demands = self._demands(exchanged)
        return {i: sorted(chain for chain in demands[i] if chain) for i in sorted(exchanged)}

    def _is_reachable(self, name: str | None, chain: Chain) -> bool:
        return not chain or self.is_available(name, chain)

    def _cheapest_set(self) -> frozenset[int] | None:
        values = self.graph.values
        problem = _IntegerProgram()
        is_exchanged = {
            i: problem.add_variable(is_integer=True)
            for i, value in enumerate(values)
            if value.is_exchangeable
        }
        is_requested: dict[tuple[int, Chain], int] = {}
        requests: list[tuple[int, Chain]] = []

        def request(index: int, chain: Chain) -> int:
            if (index, chain) not in is_requested:
                is_requested[index, chain] = problem.add_variable()
                requests.append((index, chain))
            return is_requested[index, chain]

        for output, chain in self.graph.outputs:
            problem.add_constraint({request(output, chain): 1}, 1)
        for index, exchanged in is_exchanged.items():
            for source, step in values[index].reads:
                problem.add_constraint({request(source, step): 1, exchanged: -1}, 0)

        num_fields = {variable: values[i].num_fields for i, variable in is_exchanged.items()}
        chain_lengths: dict[int, int] = {}
        for index, chain in requests:  # grows during the iteration
            requested = is_requested[index, chain]
            exchanged_instead = {is_exchanged[index]: 1} if index in is_exchanged else {}
            reachable = self._is_reachable(None, chain)
            if exchanged_instead and not reachable:
                problem.add_constraint({requested: -1, is_exchanged[index]: -1}, -1)
            elif exchanged_instead and chain:
                in_extent = problem.add_variable()
                chain_lengths[in_extent] = len(chain)
                problem.add_constraint({in_extent: 1, requested: -1, is_exchanged[index]: -1}, -1)
            if not values[index].reads:
                if not self._is_reachable(values[index].input_name, chain):
                    problem.add_constraint({**exchanged_instead, requested: -1}, 0)
            for source, step in values[index].reads:
                if step and not reachable:  # no longer chain is available either
                    problem.add_constraint({**exchanged_instead, requested: -1}, 0)
                else:
                    problem.add_constraint(
                        {request(source, chain + step): 1, **exchanged_instead, requested: -1}, 0
                    )

        if (minimum := problem.minimize(num_fields)) is None:
            return None
        budget = minimum
        problem.add_constraint({variable: -c for variable, c in num_fields.items()}, -minimum)
        for cost in (chain_lengths, dict.fromkeys(chain_lengths, 1)):
            minimum = problem.minimize(cost)
            assert minimum is not None
            problem.add_constraint({variable: -c for variable, c in cost.items()}, -minimum)

        # Make the set unique by selecting the value closest to the outputs, one after the other.
        selected: list[int] = []
        while sum(values[i].num_fields for i in selected) < budget:
            is_next = {i: problem.add_variable(is_integer=True) for i in is_exchanged}
            for i, variable in is_next.items():
                problem.add_constraint({is_exchanged[i]: 1, variable: -1}, 0)
                if i in selected:
                    problem.add_constraint({variable: -1}, 0)
            problem.add_constraint(dict.fromkeys(is_next.values(), -1), -1)
            minimum = problem.minimize({variable: -i - 1 for i, variable in is_next.items()})
            assert minimum is not None
            selected.append(-minimum - 1)
            problem.add_constraint({is_exchanged[selected[-1]]: 1}, 1)
        return frozenset(selected)

    def _demands(self, exchanged: frozenset[int]) -> list[dict[Chain, int]]:
        """
        Collect where each value is requested.

        The number for each chain is the smallest number of values on a way to the request, without
        the requested one, that could be exchanged there.
        """
        demands: list[dict[Chain, int]] = [{} for _ in self.graph.values]
        for output, chain in self.graph.outputs:
            demands[output][chain] = 0
        for index in reversed(range(len(self.graph.values))):
            if not demands[index]:
                continue
            requests = (
                {(): 0}
                if index in exchanged
                else {
                    chain: number + self._is_candidate(index, chain)
                    for chain, number in demands[index].items()
                }
            )
            for source, step in self.graph.values[index].reads:
                for chain, number in requests.items():
                    known = demands[source].get(chain + step, number)
                    demands[source][chain + step] = min(known, number)
        return demands

    def _is_candidate(self, index: int, chain: Chain) -> bool:
        return self.graph.values[index].is_exchangeable and self._is_reachable(None, chain)

    def _unserved(self) -> tuple[int, Chain] | None:
        """
        Return the request that the fewest exchanges could serve.

        Only requests that are not served without exchanges are considered.
        """
        unserved = {
            (index, chain): number + self._is_candidate(index, chain)
            for index, (value, demands) in enumerate(
                zip(self.graph.values, self._demands(frozenset()), strict=True)
            )
            if not value.reads
            for chain, number in demands.items()
            if not self._is_reachable(value.input_name, chain)
        }
        return min(unserved, key=lambda request: unserved[request], default=None)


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

    #: Extent and id of the exchange of each computed value, by `id` of the expression.
    exchanges: dict[int, tuple[list[Chain], int]]

    def visit_FunCall(self, node: itir.FunCall) -> itir.FunCall:
        exchange = self.exchanges.get(id(node))
        node = self.generic_visit(node)
        if exchange is None:
            return node
        # The domain in the annex of an exchange is the one the result is stored on, and that of a
        # reference the one it is read on, e.g. in a branch of a `concat_where`.
        _, id_ = exchange
        name = group_halo_exchanges.exchange_name(id_)
        return im.let(name, im.halo_exchange(node, *exchange))(name)


def _exchange_input(
    expr: itir.Expr, type_: ts.TypeSpec, exchanges: Mapping[itir.Expr, tuple[list[Chain], int]]
) -> itir.Expr:
    if expr in exchanges:
        return im.halo_exchange(expr, *exchanges[expr])
    if isinstance(type_, ts.TupleType):
        return im.make_tuple(
            *(
                _exchange_input(im.tuple_get(i, expr), t, exchanges)
                for i, t in enumerate(type_.types)
            )
        )
    return expr


def _check_no_horizontal_displacement(
    program: itir.Program, offset_provider_type: common.OffsetProviderType
) -> None:
    for node in program.pre_walk_values().if_isinstance(itir.OffsetLiteral, itir.CartesianOffset):
        if isinstance(node, itir.CartesianOffset):
            kind = node.codomain.kind
        elif isinstance(
            dim := common.get_offset_type(offset_provider_type, node.value), common.Dimension
        ):
            kind = dim.kind
        else:
            continue
        if kind == common.DimensionKind.HORIZONTAL:
            raise NotImplementedError("Cartesian offsets in horizontal dimensions.")


def _param_literal(param: itir.Sym, value: core_defs.Scalar) -> itir.Literal:
    """Return `value` as a literal of the type of `param`."""
    type_ = param.type
    if not isinstance(type_, ts.ScalarType):
        raise ValueError(f"The rank-dependent parameter '{param.id}' is not a scalar.")
    is_bool = isinstance(value, (bool, np.bool_))
    if type_.kind == ts.ScalarKind.BOOL:
        fits = is_bool
    else:
        kinds = (int, np.integer) if type_info.is_integral(type_) else (int, float, np.number)
        lower, upper = type_info.arithmetic_bounds(type_)
        fits = not is_bool and isinstance(value, kinds) and bool(lower <= value <= upper)
    if not fits:
        raise ValueError(
            f"The value '{value!r}' of the rank-dependent parameter '{param.id}' does not fit its "
            f"type '{type_}'."
        )
    return im.literal(str(np.dtype(type_.kind.name.lower()).type(value)), type_)


def substitute_rank_dependent_params(program: itir.Program, halo: HaloDescription) -> itir.Program:
    """Replace the reads of the rank-dependent parameters by their values, keeping the parameters."""
    unknown = halo.rank_dependent_params.keys() - {str(param.id) for param in program.params}
    if unknown:
        raise ValueError(f"Rank-dependent parameters {sorted(unknown)} are not in the program.")
    values = {
        str(param.id): _param_literal(param, halo.rank_dependent_params[str(param.id)])
        for param in program.params
        if str(param.id) in halo.rank_dependent_params
    }
    return program.copy(
        update={
            "body": remap_symbols.RemapSymbolRefs().visit(program.body, symbol_map=values),
        }
    )


class _CheckRankIndependence(eve.NodeVisitor):
    """Check that `names` do not decide which exchanges are executed and on which levels."""

    def visit_FunCall(self, node: itir.FunCall, *, names: frozenset[str]) -> None:
        def depends_on_rank(expr: itir.Expr) -> bool:
            return not names.isdisjoint(symbol_ref_utils.collect_symbol_refs(expr))

        if cpm.is_let(node):
            assert isinstance(node.fun, itir.Lambda)
            self.visit(node.args, names=names)
            params = {
                str(param.id): depends_on_rank(arg)
                for param, arg in zip(node.fun.params, node.args, strict=True)
            }
            dependent = {name for name, is_dependent in params.items() if is_dependent}
            self.visit(node.fun.expr, names=(names - params.keys()) | dependent)
            return

        if (
            cpm.is_call_to(node, "if_")
            and isinstance(node.type, (ts.FieldType, ts.TupleType))
            and any(
                isinstance(el, ts.FieldType) for el in type_info.primitive_constituents(node.type)
            )
            and depends_on_rank(node.args[0])
        ):
            raise ValueError(
                "The condition of an 'if_' on fields depends on a rank-dependent parameter, so the "
                "halo exchanges or the levels they exchange may differ between ranks: "
                f"'{node.args[0]}'."
            )
        if any(
            isinstance(arg, itir.AxisLiteral) and arg.kind == common.DimensionKind.VERTICAL
            for arg in node.args
        ) and depends_on_rank(node):
            raise ValueError(
                "A vertical bound depends on a rank-dependent parameter, so ranks may exchange "
                f"different levels: '{node}'."
            )
        self.generic_visit(node, names=names)


def place_halo_exchanges(
    program: itir.Program,
    *,
    offset_provider_type: common.OffsetProviderType,
    uids: utils.IDGeneratorPool,
    halo: HaloDescription,
) -> itir.Program:
    """
    Insert the cheapest set of halo exchanges that makes the outputs valid.

    They are valid on owned points and at the ends of the chains in `halo.output_extents`.

    With `f` and `g` reading their argument on the neighbors, and only one level of neighbors
    available::

        out ← f(g(a))  →  out ← f(let x = halo_exchange(g(a), extent, id) in x)

    The cost of a set is, in lexicographic order, the number of exchanged fields, the summed
    length of the chains in the extents and the number of these chains. Among equal ones, the
    values closest to the outputs are exchanged. Only results of `as_fieldop` and inputs are
    exchanged, and tuples returned by an `as_fieldop` only as a whole. Vertical offsets are
    ignored, as whole columns are exchanged.

    The placement depends on the program and the answers of `is_available` only. It is the same
    on all ranks if these are. Common subexpressions are merged by equality, so programs that
    differ between ranks in literals, such as static domains and `concat_where` conditions, may
    get different placements. This is avoided for the parameters in `halo.rank_dependent_params`,
    which are replaced by their values after the placement. Rank-dependent literals that are
    already in `program` are the responsibility of the caller. Values are computed on halo points,
    too, so the conditions of a `concat_where` must select the same branch there as on the rank
    that owns the point.

    Values with the same extent that do not depend on each other are exchanged together, as a tuple,
    see `group_halo_exchanges`. A message consists of the same fields in the same order on all
    ranks if the placement is the same.

    Each message is bound by a `let` and gets an id of its own, numbered in the order of the data
    flow. The ids are the same on all ranks if the placement is.

    Args:
        program: A single `SetAt` without halo exchanges. Function definitions must be inlined,
            shifts normalized, `expand_tuple_args` and `ExpandTupleMaps` applied, and dead code
            eliminated.
        offset_provider_type: The offset provider type.
        uids: The generator for names of extracted common subexpressions and renamed symbols.
        halo: Where values are available without an exchange, and what depends on the rank.

    Returns:
        The program with the exchanges.

    Raises:
        InfeasibleHaloExchangeError: If no set of exchanges is sufficient.
        ImportError: If exchanges are needed and `scipy` is not installed.
        ValueError: If `halo.output_extents` do not fit the outputs, if `program` is not a single `SetAt` or already contains halo exchanges, if
            the condition of an `if_` on fields or a vertical bound depends on a rank-dependent
            parameter, or if the value of such a parameter does not fit its type.
    """
    if unread_halo_exchanges.halo_exchanges(program):
        raise ValueError("The program already contains halo exchanges.")
    if len(program.body) != 1 or not isinstance(program.body[0], itir.SetAt):
        raise ValueError("Expected a program consisting of a single 'SetAt' statement.")
    _check_no_horizontal_displacement(program, offset_provider_type)
    program = _CanonicalizeStencilParams(_unused_prefix(program, "__stencil_arg")).visit(program)
    program = CommonSubexpressionElimination.apply(
        program, offset_provider_type=offset_provider_type, uids=uids
    )
    # besides the types this ensures that no two expressions are the same object
    program = type_inference.infer(program, offset_provider_type=offset_provider_type)

    graph = _Graph.from_program(program, offset_provider_type, halo.output_extents)
    extents = _PlacementSearch(graph, _on_whole_chain(halo.is_available)).run()

    exchanged = [
        (graph.values[i], (extent, id_)) for id_, (i, extent) in enumerate(extents.items())
    ]
    computed = {id(v.expr): exchange for v, exchange in exchanged if v.input_name is None}
    inputs = {v.expr: exchange for v, exchange in exchanged if v.input_name is not None}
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
    expr = group_halo_exchanges.group_halo_exchanges(expr, uids=uids)
    program = itir.Program(
        id=program.id,
        function_definitions=program.function_definitions,
        params=program.params,
        declarations=program.declarations,
        body=[itir.SetAt(expr=expr, domain=stmt.domain, target=stmt.target)],
        location=program.location,
    )
    program = type_inference.infer(program, offset_provider_type=offset_provider_type)

    _CheckRankIndependence().visit(program.body, names=frozenset(halo.rank_dependent_params))
    return type_inference.infer(
        substitute_rank_dependent_params(program, halo), offset_provider_type=offset_provider_type
    )
