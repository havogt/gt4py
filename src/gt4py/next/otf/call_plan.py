# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Replay of repeated program calls with the same field arguments.

A call plan maps one call signature (identity of every non-scalar argument, values of static
scalar arguments) to a ready argument vector of the compiled program. On a hit the program is
called through that vector directly; only the non-static scalars are re-converted.
"""

from __future__ import annotations

import atexit
import functools
import inspect
import operator
import os
from collections.abc import Callable, Hashable, Sequence
from typing import Any, Protocol

import numpy as np

from gt4py.next.otf import arguments
from gt4py.next.type_system import type_specifications as ts


ENABLED: bool = os.environ.get("GT4PY_CALL_PLANS", "0") not in ("0", "false", "False")
#: Lower-bound experiment only: replay the first call's argument vector whatever is passed.
FREEZE: bool = os.environ.get("GT4PY_CALL_PLANS", "0") == "freeze"

MAX_PLANS_PER_PROGRAM = int(os.environ.get("GT4PY_CALL_PLANS_MAX", "8"))

SCALAR_TYPES: frozenset[type] = frozenset(
    {
        bool,
        int,
        float,
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float32,
        np.float64,
    }
)

#: An argument re-converted on every replay: (is_kwarg, position or name, param name, kind),
#: where kind is "scalar" or "zero_dim_field".
Patch = tuple[bool, int | str, str, str]

stats = {"hits": 0, "misses": 0, "plans": 0, "rejected": 0}
rejections: dict[str, str] = {}
#: program name -> parameter -> number of misses where this parameter's key item differed from the
#: newest plan's (the parameters whose identity changes between calls)
churn: dict[str, dict[str, int]] = {}

#: program name -> reason -> number of calls that did not look up a plan
skips: dict[str, dict[str, int]] = {}


def count_skip(program: Any, pool: Any) -> None:
    from gt4py.next.instrumentation import hooks, metrics  # diagnostics only

    if pool is None:
        reason = "no compiled programs pool"
    elif not pool.compiled_programs:
        reason = "no compiled variant yet"
    elif (plans := pool.call_plans) is None:
        reason = "program not supported"
    elif plans.disabled:
        reason = "disabled after misses or a variant without replay"
    elif metrics.is_any_level_enabled():
        reason = "metrics enabled"
    elif len(hooks.program_call_context.callbacks) != 1:
        reason = f"program_call_context callbacks {hooks.program_call_context.callbacks}"
    else:
        reason = "compiled_program_call_context callbacks"
    counts = skips.setdefault(program.definition_stage.definition.__name__, {})
    counts[reason] = counts.get(reason, 0) + 1


if os.environ.get("GT4PY_CALL_PLANS_REPORT"):

    @atexit.register
    def _report() -> None:
        if stats["hits"] or stats["misses"] or skips:  # compile worker processes call no programs
            print(
                f"gt4py call plans: {stats}, rejected parameters: {rejections}, churn: {churn}, "
                f"skips: {skips}",
                flush=True,
            )


class ReplayableProgram(Protocol):
    def make_replay(
        self, patches: Sequence[Patch]
    ) -> Callable[[tuple[Any, ...], dict[str, Any]], None] | None: ...


class ProgramCallPlans:
    """Call plans of one program, keyed by `key()`."""

    __slots__ = (
        "_getters",
        "_key_names",
        "_name",
        "_param_names",
        "_param_types",
        "_static",
        "disabled",
        "misses",
        "plans",
    )

    def __init__(
        self,
        name: str,
        param_names: Sequence[str],
        param_types: dict[str, ts.TypeSpec],
        static_names: frozenset[str],
    ):
        self._name = name
        self._param_names = tuple(param_names)
        self._param_types = param_types
        self._static = static_names
        # value: (replay, objects whose ids are in the key); keeping them alive keeps the ids from
        # being reused. A field's buffer is kept on its own: the field can swap it (`_set_buffer`).
        self.plans: dict[Hashable, tuple[Callable, Any]] = {}
        #: misses since the last hit; a program whose arguments never repeat stops building plans
        self.misses = 0
        self.disabled = False
        self._getters: dict[tuple[int, tuple[str, ...]], tuple[Callable, Callable, Callable]] = {}
        self._key_names: dict[tuple[int, tuple[str, ...]], tuple[str, ...]] = {}

    def key(self, args: tuple[Any, ...], kwargs: dict[str, Any], offset_provider: Any) -> Hashable:
        if FREEZE:
            return None
        names = tuple(kwargs)
        if (getters := self._getters.get((len(args), names))) is None:
            getters = self._getters[(len(args), names)] = self._make_getters(len(args), names)
        by_identity, by_buffer, by_value = getters
        values = (*args, *kwargs.values())
        return (
            len(args),
            names,
            # by entry, not by the mapping's identity: a mapping updated in place would otherwise
            # replay the connectivities of the call that built the plan
            tuple(offset_provider),
            *map(id, offset_provider.values()),
            *map(id, by_identity(values)),
            # A field object is often rebuilt per call around the same buffer and domain (a
            # wrapper or view), which describe the argument vector entries just as well.
            *[(f.__class__, *map(id, _buffer_and_domain(f))) for f in by_buffer(values)],
            *by_value(values),
        )

    def _make_getters(
        self, n_args: int, kwarg_names: tuple[str, ...]
    ) -> tuple[Callable, Callable, Callable]:
        """Select the key items of one call signature: static scalars by value, non-static scalars
        and 0-d fields not at all (they are re-converted on replay), fields by buffer and domain,
        everything else by identity."""
        by_identity, by_buffer, by_value = [], [], []
        names = (*self._param_names[:n_args], *kwarg_names)
        for i, name in enumerate(names):
            type_ = self._param_types.get(name)
            if name in self._static:
                by_value.append(i)
            elif isinstance(type_, ts.FieldType):
                if type_.dims:
                    by_buffer.append(i)
            elif not isinstance(type_, ts.ScalarType):
                by_identity.append(i)
        self._key_names[(n_args, kwarg_names)] = tuple(
            names[i] for i in (*by_identity, *by_buffer, *by_value)
        )
        return _items_getter(by_identity), _items_getter(by_buffer), _items_getter(by_value)

    def _count_churn(self, key: tuple[Any, ...]) -> None:
        newest = next(reversed(self.plans))
        if len(newest) != len(key) or newest[:3] != key[:3]:
            return
        names = (
            "<n_args>",
            "<kwarg names>",
            "<offset_provider keys>",
            *(f"<offset_provider[{k!r}]>" for k in key[2]),
            *self._key_names[(key[0], key[1])],
        )
        counts = churn.setdefault(self._name, {})
        for name, old, new in zip(names, newest, key):
            if old != new:
                counts[name] = counts.get(name, 0) + 1

    def _patch(self, is_kw: bool, src: int | str, name: str, value: Any) -> Patch | bool | None:
        """Return the patch for one argument, None if it needs none, False if plans can't handle it."""
        type_ = self._param_types.get(name)
        if type_ is None:
            return False
        # enum members and other scalar subclasses are keyed by identity, which is fine for
        # singletons and only costs a miss otherwise
        if value.__class__ in SCALAR_TYPES or isinstance(value, (int, float, np.generic)):
            if not isinstance(type_, ts.ScalarType):
                return False
            return None if name in self._static else (is_kw, src, name, "scalar")
        if isinstance(type_, ts.FieldType):
            if not _has_fixed_buffer(type(value)):
                return False
            return (is_kw, src, name, "zero_dim_field") if not type_.dims else None
        if isinstance(type_, ts.TupleType):
            # tuples are immutable, but scalars or 0-d fields inside would be baked into the vector
            return None if _only_nd_fields(type_, value) else False
        return False

    def add(
        self,
        key: Hashable,
        program: ReplayableProgram,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        offset_provider: Any,
    ) -> None:
        self.misses += 1
        if self.plans and key is not None:
            self._count_churn(key)  # type: ignore[arg-type]  # a tuple unless FREEZE
        if self.misses > 4 * MAX_PLANS_PER_PROGRAM:
            self.disabled = True
            return
        if len(args) > len(self._param_names):
            stats["rejected"] += 1
            return
        patches: list[Patch] = []
        for is_kw, items in (
            ()
            if FREEZE
            else (
                (False, ((i, self._param_names[i], a) for i, a in enumerate(args))),
                (True, ((k, k, v) for k, v in kwargs.items())),
            )
        ):
            for src, name, value in items:
                patch = self._patch(is_kw, src, name, value)
                if patch is False:
                    stats["rejected"] += 1
                    rejections[name] = f"{type(value).__name__}: {self._param_types.get(name)}"
                    return
                if patch is not None:
                    patches.append(patch)  # type: ignore[arg-type]
        replay = program.make_replay([] if FREEZE else patches)
        if replay is None:
            stats["rejected"] += 1
            rejections["<make_replay>"] = type(program).__name__
            return
        if len(self.plans) >= MAX_PLANS_PER_PROGRAM:
            del self.plans[next(iter(self.plans))]
        values = (*args, *kwargs.values())
        by_buffer = (
            self._getters[(len(args), tuple(kwargs))][1] if not FREEZE else _items_getter(())
        )
        self.plans[key] = (
            replay,
            (
                values,
                tuple(offset_provider.values()),
                [_buffer_and_domain(f) for f in by_buffer(values)],
            ),
        )
        stats["plans"] += 1


def _buffer_and_domain(field: Any) -> tuple[Any, Any]:
    return getattr(field, "_ndarray", field), getattr(field, "_domain", None)


def _items_getter(indices: Sequence[int]) -> Callable[[tuple[Any, ...]], tuple[Any, ...]]:
    if not indices:
        return lambda values: ()
    if len(indices) == 1:
        index = indices[0]
        return lambda values: (values[index],)
    return operator.itemgetter(*indices)


_fixed_buffer: dict[type, bool] = {}


def _has_fixed_buffer(cls: type) -> bool:
    """Whether the buffer of an instance can never change, so that its identity identifies it."""
    if (result := _fixed_buffer.get(cls)) is None:
        result = _fixed_buffer[cls] = isinstance(
            inspect.getattr_static(cls, "__gt_buffer_info__", None), functools.cached_property
        )
    return result


def _only_nd_fields(type_: ts.TypeSpec, value: Any) -> bool:
    if isinstance(type_, ts.TupleType):
        return isinstance(value, tuple) and all(
            _only_nd_fields(t, v) for t, v in zip(type_.types, value, strict=True)
        )
    return isinstance(type_, ts.FieldType) and bool(type_.dims) and _has_fixed_buffer(type(value))


def make_program_call_plans(
    name: str,
    param_names: Sequence[str],
    param_types: dict[str, ts.TypeSpec],
    argument_descriptor_mapping: dict[type[arguments.ArgStaticDescriptor], Sequence[str]] | None,
) -> ProgramCallPlans | None:
    descriptors = argument_descriptor_mapping or {}
    # field domains are fixed by the field's buffer and domain, which are in the key
    if set(descriptors) - {arguments.StaticArg, arguments.FieldDomainDescriptor}:
        return None
    static = frozenset(descriptors.get(arguments.StaticArg, ()))
    if not static <= set(param_names):
        return None
    return ProgramCallPlans(name, param_names, param_types, static)
