# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import Optional, TypeVar

from gt4py.next.iterator import builtins, ir as itir
from gt4py.next.iterator.ir_utils import misc as ir_misc
from gt4py.next.iterator.transforms import constant_folding, reuse_unchanged
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_specifications as ts


_TRIVIAL_NODES = (itir.SymRef, itir.Literal, itir.OffsetLiteral, itir.CartesianOffset)
_DUPLICABLE_NODES = (*_TRIVIAL_NODES, itir.Lambda)
_FOLDABLE_BUILTINS = frozenset({*builtins.ARITHMETIC_BUILTINS, "if_"})


def _taken_branch(node: itir.FunCall, cond: itir.Expr) -> Optional[itir.Expr]:
    if isinstance(cond, itir.Literal):
        return node.args[1] if cond.value == "True" else node.args[2]
    return None


def _is_if(node: itir.FunCall) -> bool:
    return isinstance(node.fun, itir.SymRef) and node.fun.id == "if_"


class _Occurrences:
    """
    Number of live references to each lambda parameter and the free names of expressions.

    References in a branch not taken and in the argument of an unused parameter are not live.
    """

    def __init__(self) -> None:
        # The nodes are stored to keep them alive, otherwise their `id` could be reused.
        self._param_counts: dict[int, tuple[itir.Lambda, tuple[int, ...]]] = {}
        self._free_names: dict[int, tuple[itir.Node, frozenset[str]]] = {}
        #: whether the visited nodes contain a lambda call or branch that `Simplify` removes
        self.is_reducible = False

    def param_counts(self, node: itir.Lambda) -> tuple[int, ...]:
        if id(node) not in self._param_counts:
            self._visit_lambda(node, {})
        return self._param_counts[id(node)][1]

    def free_names(self, node: itir.Node) -> frozenset[str]:
        if id(node) not in self._free_names:
            counts: dict[str, int] = {}
            self.visit(node, counts)
            self._free_names[id(node)] = (node, frozenset(counts))
        return self._free_names[id(node)][1]

    def visit(self, node: itir.Node, counts: dict[str, int]) -> None:
        if isinstance(node, itir.SymRef):
            counts[node.id] = counts.get(node.id, 0) + 1
        elif isinstance(node, itir.FunCall):
            if isinstance(node.fun, itir.Lambda):
                param_counts = self._visit_lambda(node.fun, counts)
                self.is_reducible |= not node.args
                for arg, count in zip(node.args, param_counts, strict=True):
                    self.is_reducible |= count <= 1 or isinstance(arg, _DUPLICABLE_NODES)
                    if count > 0:
                        self._visit_arg(arg, counts)
            elif _is_if(node) and (branch := _taken_branch(node, node.args[0])) is not None:
                self.is_reducible = True
                self.visit(branch, counts)
            else:
                self.visit(node.fun, counts)
                # the name might refer to a lambda function
                is_user_function = (
                    isinstance(node.fun, itir.SymRef) and node.fun.id not in builtins.BUILTINS
                )
                for arg in node.args:
                    if is_user_function:
                        self._visit_arg(arg, counts)
                    else:
                        self.visit(arg, counts)
        elif isinstance(node, itir.Lambda):
            self._visit_lambda(node, counts)
        elif not isinstance(node, itir.Expr):
            for child in node.iter_children_values():
                for el in child if isinstance(child, list) else [child]:
                    if isinstance(el, itir.Node):
                        self.visit(el, counts)

    def _visit_arg(self, node: itir.Expr, counts: dict[str, int]) -> None:
        """Visit a node whose free names are needed later, to avoid visiting it again."""
        arg_counts: dict[str, int] = {}
        self.visit(node, arg_counts)
        self._free_names[id(node)] = (node, frozenset(arg_counts))
        for name, count in arg_counts.items():
            counts[name] = counts.get(name, 0) + count

    def _visit_lambda(self, node: itir.Lambda, counts: dict[str, int]) -> tuple[int, ...]:
        names = [str(param.id) for param in node.params]
        shadowed = {name: counts.pop(name) for name in names if name in counts}
        self.visit(node.expr, counts)
        result = tuple(counts.pop(name, 0) for name in names)
        counts.update(shadowed)
        self._param_counts[id(node)] = (node, result)
        return result


@dataclasses.dataclass(frozen=True)
class _Binding:
    """The value of a name: `expr`, in which the names in `env` still have to be substituted."""

    expr: itir.Expr
    #: `None` if `expr` is already simplified
    env: Optional[_Env]
    #: free names of the value, i.e. after substitution
    free_names: frozenset[str]


@dataclasses.dataclass(frozen=True)
class _Env:
    #: names without a binding are left as is
    bindings: Mapping[str, _Binding]
    #: superset of the free names of all `bindings`
    free_names: frozenset[str]

    def update(self, unbind: Iterable[str], bind: Mapping[str, _Binding]) -> _Env:
        if not bind and not any(name in self.bindings for name in unbind):
            return self
        bindings = dict(self.bindings)
        for name in unbind:
            bindings.pop(name, None)
        bindings.update(bind)
        if not bindings:
            return _EMPTY_ENV
        return _Env(bindings, self.free_names.union(*(b.free_names for b in bind.values())))


_EMPTY_ENV = _Env({}, frozenset())

_T = TypeVar("_T", bound=itir.Node)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _ConstantFolding(constant_folding.ConstantFolding):
    # A fold can return a child of the input, which must not be modified.
    PRESERVED_ANNEX_ATTRS = ()  # type: ignore[assignment]


@dataclasses.dataclass
class Simplify(reuse_unchanged.ReuseUnchangedTranslator):
    """
    Inline lambda calls, fold constants and remove the dead code this exposes.

    - An argument is inlined if the parameter is referenced at most once or the argument is trivial
      (e.g. a symbol or literal) or a lambda function. Hence, no operation is duplicated, except for
      those in the body of a lambda function that is called more than once.
    - Constants are folded as in `ConstantFolding`.

    The bodies are visited once with an environment of all arguments to substitute, instead of once
    per inlined call. Nodes without a change are not copied, i.e. the result shares them with the
    input.

    >>> from gt4py.next.iterator.ir_utils import ir_makers as im
    >>> expr = im.let("f", im.lambda_("m")(im.if_(im.eq("m", 1), "a", im.plus("b", "m"))))(
    ...     im.call("f")(1)
    ... )
    >>> str(Simplify.apply(expr))
    'a'
    """

    _occurrences: _Occurrences = dataclasses.field(default_factory=_Occurrences)
    _constant_folding: _ConstantFolding = dataclasses.field(default_factory=_ConstantFolding)

    @classmethod
    def apply(cls, node: _T) -> _T:
        # Removing a branch can reduce the number of references to a parameter after it was visited,
        # so repeat until there is nothing left to inline. All types are finite, therefore this
        # terminates.
        occurrences = _Occurrences()
        occurrences.visit(node, {})
        while True:
            new_node = cls(_occurrences=occurrences).visit(node, env=_EMPTY_ENV)
            new_node = constant_folding.UndoCanonicalizeMinus().visit(new_node)
            occurrences = _Occurrences()
            occurrences.visit(new_node, {})
            if not occurrences.is_reducible:
                return new_node
            node = new_node

    def visit_Expr(self, node: itir.Expr, *, env: _Env) -> itir.Expr:
        return node

    def visit_SymRef(self, node: itir.SymRef, *, env: _Env) -> itir.Expr:
        binding = env.bindings.get(node.id)
        if binding is None:
            return node
        if binding.env is not None:
            return self.visit(binding.expr, env=binding.env)
        if isinstance(binding.expr, itir.SymRef):  # avoid using the same node multiple times
            return itir.SymRef(id=binding.expr.id, type=binding.expr.type, location=node.location)
        return binding.expr

    def visit_Lambda(self, node: itir.Lambda, *, env: _Env) -> itir.Lambda:
        params, env = self._enter_scope(node, node.params, {}, env)
        expr = self.visit(node.expr, env=env)
        if params is node.params and expr is node.expr:
            return node
        return itir.Lambda(params=params, expr=expr, type=node.type, location=node.location)

    def visit_FunCall(self, node: itir.FunCall, *, env: _Env) -> itir.Expr:
        fun, fun_env = node.fun, env
        if isinstance(fun, itir.SymRef) and (binding := env.bindings.get(fun.id)) is not None:
            if isinstance(binding.expr, itir.Lambda):
                fun, fun_env = binding.expr, binding.env or _EMPTY_ENV
        if not isinstance(fun, itir.Lambda):
            fun, fun_env = self.visit(fun, env=env), _EMPTY_ENV
        if isinstance(fun, itir.Lambda):
            return self._visit_lambda_call(node, fun, fun_env, env)

        args: list[itir.Expr] = []
        if isinstance(fun, itir.SymRef) and fun.id == "if_":
            args.append(self.visit(node.args[0], env=env))
            if (branch := _taken_branch(node, args[0])) is not None:
                return self.visit(branch, env=env)
        args.extend(self.visit(arg, env=env) for arg in node.args[len(args) :])

        if fun is not node.fun or any(a is not b for a, b in zip(args, node.args, strict=True)):
            node = itir.FunCall(fun=fun, args=args, type=node.type, location=node.location)
        if isinstance(fun, itir.SymRef) and fun.id in _FOLDABLE_BUILTINS:
            return self._fold(node)
        return node

    def _fold(self, node: itir.FunCall) -> itir.Expr:
        new_node = self._constant_folding.fp_transform(node)
        assert isinstance(new_node, itir.Expr)
        # `reinfer` types the untyped nodes it reaches, which are new only if all arguments are typed.
        if (
            new_node is not node
            and node.type is not None
            and all(arg.type is not None for arg in node.args)
        ):
            type_inference.reinfer(new_node)
        return new_node

    def _visit_lambda_call(
        self, node: itir.FunCall, fun: itir.Lambda, fun_env: _Env, env: _Env
    ) -> itir.Expr:
        """Visit the call `node` to `fun`, whose body is to be visited in `fun_env`."""
        bindings: dict[str, _Binding] = {}
        kept_params: list[itir.Sym] = []
        kept_args: list[itir.Expr] = []
        for param, arg, count in zip(
            fun.params, node.args, self._occurrences.param_counts(fun), strict=True
        ):
            if count == 0:
                continue
            binding = self._bind(arg, env)
            if count > 1 and not isinstance(binding.expr, _DUPLICABLE_NODES):
                new_arg = self.visit(arg, env=env)
                if not isinstance(new_arg, _DUPLICABLE_NODES):
                    kept_params.append(param)
                    kept_args.append(new_arg)
                    continue
                binding = self._bind(new_arg, _EMPTY_ENV)
            bindings[param.id] = binding

        new_params, body_env = self._enter_scope(fun, kept_params, bindings, fun_env)
        expr = self.visit(fun.expr, env=body_env)
        if not kept_params:
            return expr

        if (
            fun is node.fun
            and expr is fun.expr
            and new_params is kept_params
            and len(kept_params) == len(fun.params)
            and all(a is b for a, b in zip(kept_args, node.args, strict=True))
        ):
            return node
        fun_type = None
        if isinstance(fun.type, ts.FunctionType):
            kept = {param.id for param in kept_params}
            fun_type = ts.FunctionType(
                pos_only_args=[
                    type_
                    for param, type_ in zip(fun.params, fun.type.pos_only_args, strict=True)
                    if param.id in kept
                ],
                pos_or_kw_args={},
                kw_only_args={},
                returns=fun.type.returns,
            )
        return itir.FunCall(
            fun=itir.Lambda(params=new_params, expr=expr, type=fun_type, location=fun.location),
            args=kept_args,
            type=node.type,
            location=node.location,
        )

    def _bind(self, expr: itir.Expr, env: _Env) -> _Binding:
        if isinstance(expr, itir.SymRef):
            if (binding := env.bindings.get(expr.id)) is not None:
                return binding
            return _Binding(expr, None, frozenset({expr.id}))
        if isinstance(expr, _TRIVIAL_NODES):
            return _Binding(expr, None, frozenset())
        free_names = self._occurrences.free_names(expr)
        bound = [env.bindings[name] for name in free_names if name in env.bindings]
        if bound:
            free_names = free_names.difference(env.bindings).union(*(b.free_names for b in bound))
        return _Binding(expr, env, free_names)

    def _enter_scope(
        self,
        node: itir.Lambda,
        params: list[itir.Sym],
        bindings: dict[str, _Binding],
        env: _Env,
    ) -> tuple[list[itir.Sym], _Env]:
        """
        Return `params` and the environment for the body of `node`, whose other parameters are bound.

        Parameters that would capture a name in the substituted expressions are renamed.
        """
        env = env.update([param.id for param in params], bindings)
        if env.free_names.isdisjoint(param.id for param in params):
            return params, env

        body_names = self._occurrences.free_names(node.expr)
        substituted_names = frozenset[str]().union(
            *(env.bindings[name].free_names for name in body_names if name in env.bindings)
        )
        if substituted_names.isdisjoint(param.id for param in params):
            return params, env

        reserved_names = {*body_names, *substituted_names, *(param.id for param in params)}
        new_params: list[itir.Sym] = []
        renamed: dict[str, _Binding] = {}
        for param in params:
            if param.id in substituted_names:
                new_name = ir_misc.unique_symbol(str(param.id), reserved_names)
                reserved_names.add(new_name)
                new_ref = itir.SymRef(id=new_name, type=param.type)
                renamed[param.id] = _Binding(new_ref, None, frozenset({new_name}))
                param = itir.Sym(id=new_name, type=param.type, location=param.location)
            new_params.append(param)
        return new_params, env.update([], renamed)
