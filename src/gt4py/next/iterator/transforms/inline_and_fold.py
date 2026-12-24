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
from typing import Any, Final, TypeVar

from gt4py import eve
from gt4py.next.iterator import builtins, ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, misc as ir_misc
from gt4py.next.iterator.transforms import constant_folding, rewriting
from gt4py.next.type_system import type_specifications as ts


_T = TypeVar("_T", bound=itir.Node)

_TRIVIAL_NODES: Final = (itir.SymRef, itir.Literal, itir.OffsetLiteral, itir.CartesianOffset)
_DUPLICABLE_NODES: Final = (*_TRIVIAL_NODES, itir.Lambda)

#: The builtins to which any of `constant_folding.RULES` can apply.
_FOLDABLE_BUILTINS: Final = frozenset({*builtins.ARITHMETIC_BUILTINS, "if_"})


def inline_and_fold(node: _T) -> _T:
    """
    Inline lambda calls, fold constants and remove the dead code this exposes.

    - An argument is inlined if its parameter is used at most once, or if it is trivial (e.g. a
      symbol or literal) or a lambda function. Hence, no operation is duplicated, except for those in
      the body of a lambda function that is called more than once and for arguments captured by a
      function that another function returns.
    - Constants are folded as in `ConstantFolding`.
    - No parameter in the result has the name of a builtin.

    The input is not modified, but the result can share nodes with it. Expressions in the result have
    either the type they had in the input or, if they were folded, possibly none.

    >>> from gt4py.next.iterator.ir_utils import ir_makers as im
    >>> expr = im.let("f", im.lambda_("m")(im.if_(im.eq("m", 1), "a", im.plus("b", "m"))))(
    ...     im.call("f")(1)
    ... )
    >>> str(inline_and_fold(expr))
    'a'
    """
    return _RootExprTranslator().visit(node)


class _RootExprTranslator(rewriting.UnchangedNodeTranslator):
    """Transform each expression of a program on its own, as rebuilding an `itir.Program` is slow."""

    def __init__(self) -> None:
        self._fold = rewriting.Walk(constant_folding.RULES)
        # One of the `RULES` would undo this rule, hence the separate walk.
        self._undo_canonicalize_minus = rewriting.Walk([constant_folding.undo_canonicalize_minus])

    def visit_Expr(self, node: itir.Expr) -> itir.Expr:
        uses = _Uses(node)
        while True:
            # A branch can turn out to be dead only after the uses in it were counted, so repeat.
            # All types are finite, therefore this terminates.
            node = _InlineAndFold(uses, self._fold).visit(node, env=_EMPTY_ENV)
            node = self._undo_canonicalize_minus.visit(node)
            uses = _Uses(node)
            if not uses.is_reducible:
                return node


class _Uses:
    """
    Number of live uses of each lambda parameter and the free names of the parts of an expression.

    Uses in a branch that is not taken and in the argument of an unused parameter are not live.
    """

    def __init__(self, node: itir.Expr) -> None:
        # The nodes are stored to keep them alive, otherwise their `id` could be reused.
        self._param_counts: dict[int, tuple[itir.Lambda, tuple[int, ...]]] = {}
        self._free_names: dict[int, tuple[itir.Expr, frozenset[str]]] = {}
        #: Whether the expression contains a lambda call or branch that `inline_and_fold` removes.
        self.is_reducible = False
        self._visit(node, {})

    def param_counts(self, node: itir.Lambda) -> tuple[int, ...]:
        if id(node) not in self._param_counts:
            self._visit_lambda(node, {})
        return self._param_counts[id(node)][1]

    def free_names(self, node: itir.Expr) -> frozenset[str]:
        if id(node) not in self._free_names:
            self._visit_and_store_free_names(node, {})
        return self._free_names[id(node)][1]

    def _visit(self, node: itir.Expr, counts: dict[str, int]) -> None:
        # A plain recursive function, as a visitor is several times slower.
        if isinstance(node, itir.SymRef):
            counts[node.id] = counts.get(node.id, 0) + 1
        elif isinstance(node, itir.FunCall):
            fun = node.fun
            if isinstance(fun, itir.Lambda):
                param_counts = self._visit_lambda(fun, counts)
                self.is_reducible |= not node.args
                for arg, count in zip(node.args, param_counts, strict=True):
                    self.is_reducible |= count <= 1 or isinstance(arg, _DUPLICABLE_NODES)
                    if count > 0:
                        # Each use of a function (or alias) is also a use of the names in it.
                        self._visit_and_store_free_names(
                            arg, counts, factor=count if _can_be_duplicable(arg) else 1
                        )
            elif (branch := _taken_branch(node, node.args[0] if node.args else None)) is not None:
                self.is_reducible = True
                self._visit(branch, counts)
            else:
                self._visit(fun, counts)
                # The callee might become a lambda function, which can call its argument repeatedly.
                is_builtin = isinstance(fun, itir.SymRef) and fun.id in builtins.BUILTINS
                can_be_lambda = not is_builtin and _can_be_duplicable(fun)
                for arg in node.args:
                    if can_be_lambda:
                        is_function = not isinstance(arg, _TRIVIAL_NODES) and _can_be_duplicable(
                            arg
                        )
                        self._visit_and_store_free_names(
                            arg, counts, factor=2 if is_function else 1
                        )
                    else:
                        self._visit(arg, counts)
        elif isinstance(node, itir.Lambda):
            self._visit_lambda(node, counts)

    def _visit_and_store_free_names(
        self, node: itir.Expr, counts: dict[str, int], factor: int = 1
    ) -> None:
        node_counts: dict[str, int] = {}
        self._visit(node, node_counts)
        self._free_names[id(node)] = (node, frozenset(node_counts))
        for name, count in node_counts.items():
            counts[name] = counts.get(name, 0) + factor * count

    def _visit_lambda(self, node: itir.Lambda, counts: dict[str, int]) -> tuple[int, ...]:
        names = [str(param.id) for param in node.params]
        shadowed = {name: counts.pop(name) for name in names if name in counts}
        self._visit(node.expr, counts)
        result = tuple(counts.pop(name, 0) for name in names)
        counts.update(shadowed)
        self._param_counts[id(node)] = (node, result)
        return result


@dataclasses.dataclass(frozen=True)
class _Binding:
    """The value of a name: `expr`, in which the names in `env` still have to be substituted."""

    expr: itir.Expr
    env: _Env
    #: free names of the value, i.e. after substitution
    free_names: frozenset[str]


@dataclasses.dataclass(frozen=True)
class _Env:
    #: Names without a binding are left as is.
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


_EMPTY_ENV: Final = _Env({}, frozenset())


class _InlineAndFold(rewriting.UnchangedNodeTranslator):
    """
    Visit `node` once with an environment of all arguments to substitute.

    Invariant: In `visit(node, env=env)` a free name of `node` means its binding in `env` or, without
    one, the enclosing symbol of that name in the result.
    """

    PRESERVED_ANNEX_ATTRS = ("domain",)

    def __init__(self, uses: _Uses, fold: rewriting.Walk) -> None:
        self._uses = uses
        self._fold = fold
        self._substituted: set[int] = set()

    def visit(self, node: eve.RootNode, **kwargs: Any) -> Any:
        # `NodeTranslator.visit` would write to the result, which can be a part of the input.
        result = eve.NodeVisitor.visit(self, node, **kwargs)
        if result is node or not isinstance(node, itir.Expr):
            return result
        set_domain = hasattr(getattr(node, "__node_annex__", None), "domain") and not hasattr(
            getattr(result, "__node_annex__", None), "domain"
        )
        set_location = result.location is None and node.location is not None
        if set_domain or set_location:
            result = ir_misc.copy_root(result)
        if set_domain:
            result.annex.domain = node.annex.domain
        if set_location:
            result.location = node.location
        return result

    def visit_Expr(self, node: itir.Expr, *, env: _Env) -> itir.Expr:
        return node

    def visit_SymRef(self, node: itir.SymRef, *, env: _Env) -> itir.Expr:
        if (binding := env.bindings.get(node.id)) is None:
            return node
        return self.visit(self._expr_to_substitute(binding), env=binding.env)

    def visit_Lambda(self, node: itir.Lambda, *, env: _Env) -> itir.Lambda:
        params, env = self._enter_scope(node, node.params, {}, env)
        expr = self.visit(node.expr, env=env)
        if params is node.params and expr is node.expr:
            return node
        return self._with_metadata_of(
            node, itir.Lambda(params=params, expr=expr, type=node.type, location=node.location)
        )

    def visit_FunCall(self, node: itir.FunCall, *, env: _Env) -> itir.Expr:
        fun, fun_env = node.fun, env
        if isinstance(fun, itir.SymRef) and (binding := env.bindings.get(fun.id)) is not None:
            fun, fun_env = self._expr_to_substitute(binding), binding.env
        if not isinstance(fun, itir.Lambda):
            fun, fun_env = self.visit(fun, env=fun_env), _EMPTY_ENV
        if isinstance(fun, itir.Lambda):
            return self._visit_lambda_call(node, fun, fun_env, env)

        args: list[itir.Expr] = []
        if cpm.is_call_to(node, "if_"):
            args.append(self.visit(node.args[0], env=env))
            if (branch := _taken_branch(node, args[0])) is not None:
                return self.visit(branch, env=env)
        args.extend(self.visit(arg, env=env) for arg in node.args[len(args) :])

        if fun is not node.fun or any(a is not b for a, b in zip(args, node.args, strict=True)):
            node = self._with_metadata_of(
                node, itir.FunCall(fun=fun, args=args, type=node.type, location=node.location)
            )
        if not (isinstance(fun, itir.SymRef) and fun.id in _FOLDABLE_BUILTINS):
            return node
        result = self._fold.visit(node)
        if isinstance(result, itir.InfinityLiteral):
            return ir_misc.copy_root(result)  # it can be a global object
        return result

    def _visit_lambda_call(
        self, node: itir.FunCall, fun: itir.Lambda, fun_env: _Env, env: _Env
    ) -> itir.Expr:
        """Visit the call `node` to `fun`, whose body is to be visited in `fun_env`."""
        bindings: dict[str, _Binding] = {}
        kept_params: list[itir.Sym] = []
        kept_args: list[itir.Expr] = []
        for param, arg, count in zip(
            fun.params, node.args, self._uses.param_counts(fun), strict=True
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

        fun_type = fun.type
        if isinstance(fun_type, ts.FunctionType) and len(kept_params) != len(fun.params):
            kept_names = {param.id for param in kept_params}
            fun_type = ts.FunctionType(
                pos_only_args=[
                    type_
                    for param, type_ in zip(fun.params, fun_type.pos_only_args, strict=True)
                    if param.id in kept_names
                ],
                pos_or_kw_args={},
                kw_only_args={},
                returns=fun_type.returns,
            )
        new_fun = itir.Lambda(params=new_params, expr=expr, type=fun_type, location=fun.location)
        return self._with_metadata_of(
            node,
            itir.FunCall(
                fun=self._with_metadata_of(fun, new_fun),
                args=kept_args,
                type=node.type,
                location=node.location,
            ),
        )

    def _bind(self, expr: itir.Expr, env: _Env) -> _Binding:
        if isinstance(expr, itir.SymRef):
            # An alias of an expression must not be duplicated if the expression must not.
            return env.bindings.get(expr.id) or _Binding(expr, _EMPTY_ENV, frozenset({expr.id}))
        if isinstance(expr, _TRIVIAL_NODES):
            return _Binding(expr, _EMPTY_ENV, frozenset())
        free_names = self._uses.free_names(expr)
        bound = [env.bindings[name] for name in free_names if name in env.bindings]
        if not bound:
            return _Binding(expr, _EMPTY_ENV, free_names)
        free_names = free_names.difference(env.bindings).union(*(b.free_names for b in bound))
        return _Binding(expr, env, free_names)

    def _expr_to_substitute(self, binding: _Binding) -> itir.Expr:
        # No node object may occur twice in the result.
        expr = binding.expr
        if id(expr) in self._substituted:
            return ir_misc.copy_tree(expr)
        self._substituted.add(id(expr))
        return expr

    def _enter_scope(
        self,
        node: itir.Lambda,
        params: list[itir.Sym],
        bindings: dict[str, _Binding],
        env: _Env,
    ) -> tuple[list[itir.Sym], _Env]:
        """
        Return `params` and the environment for the body of `node`, whose other parameters are bound.

        Parameters that would capture a name in the substituted expressions are renamed, and so are
        those with the name of a builtin.
        """
        env = env.update([param.id for param in params], bindings)
        # Later passes also handle parts of an expression, in which such a parameter would be free
        # and hence be mistaken for the builtin.
        clashes = {param.id for param in params if param.id in builtins.BUILTINS}
        if not clashes and env.free_names.isdisjoint(param.id for param in params):
            return params, env

        body_names = self._uses.free_names(node.expr)
        substituted_names = frozenset[str]().union(
            *(env.bindings[name].free_names for name in body_names if name in env.bindings)
        )
        clashes.update(param.id for param in params if param.id in substituted_names)
        if not clashes:
            return params, env

        reserved_names = {*body_names, *substituted_names, *(param.id for param in params)}
        new_params: list[itir.Sym] = []
        renamed: dict[str, _Binding] = {}
        for param in params:
            if param.id in clashes:
                new_name = ir_misc.unique_symbol(str(param.id), reserved_names)
                reserved_names.add(new_name)
                renamed[param.id] = _Binding(
                    itir.SymRef(id=new_name, type=param.type), _EMPTY_ENV, frozenset({new_name})
                )
                param = itir.Sym(id=new_name, type=param.type, location=param.location)
            new_params.append(param)
        return new_params, env.update([], renamed)

    def _with_metadata_of(self, node: _T, new_node: _T) -> _T:
        if getattr(node, "__node_annex__", None):  # accessing `node.annex` would create it
            self._preserve_annex(node, new_node)
        return new_node


def _can_be_duplicable(node: itir.Expr) -> bool:
    """Return whether `node` is or can turn into one of the `_DUPLICABLE_NODES`."""
    if isinstance(node, itir.FunCall):
        if isinstance(node.fun, itir.Lambda):
            return _can_be_duplicable(node.fun.expr)
        return cpm.is_call_to(node, "if_") and any(map(_can_be_duplicable, node.args[1:]))
    return isinstance(node, _DUPLICABLE_NODES)


def _taken_branch(node: itir.FunCall, condition: Any) -> itir.Expr | None:
    if isinstance(condition, itir.Literal) and cpm.is_call_to(node, "if_"):
        return node.args[1] if condition.value == "True" else node.args[2]
    return None
