# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Replay of repeated program calls with the same field arguments.

A call plan maps one call signature (buffer and domain of every n-d field, values of static
scalar arguments, entries of the offset provider) to a ready argument vector of the compiled
program. On a hit the program is called through that vector directly; only the non-static scalars
and 0-d fields are re-converted.
"""

from __future__ import annotations

import functools
import inspect
import itertools
import operator
import weakref
from collections.abc import Callable, Hashable, Iterator, Sequence
from typing import Any, Protocol

import numpy as np

from gt4py.next import config
from gt4py.next.otf import arguments
from gt4py.next.type_system import type_specifications as ts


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

stats = {"hits": 0, "misses": 0, "plans": 0}


class ReplayableProgram(Protocol):
    def make_replay(
        self, patches: Sequence[Patch]
    ) -> Callable[[tuple[Any, ...], dict[str, Any]], None] | None: ...


class ProgramCallPlans:
    """Call plans of one program, keyed by `key()`."""

    __slots__ = (
        "_getters",
        "_param_names",
        "_param_types",
        "_static",
        "disabled",
        "misses",
        "plans",
    )

    def __init__(
        self,
        param_names: Sequence[str],
        param_types: dict[str, ts.TypeSpec],
        static_names: frozenset[str],
    ):
        self._param_names = tuple(param_names)
        self._param_types = param_types
        self._static = static_names
        # value: (replay, references to the objects whose ids are in the key). The references are
        # weak where possible and evict the plan when an object dies, before its id can be reused.
        self.plans: dict[Hashable, tuple[Callable, list]] = {}
        #: misses since the last hit; a program whose arguments never repeat stops building plans
        self.misses = 0
        self.disabled = False
        self._getters: dict[tuple[int, tuple[str, ...]], tuple[Any, ...]] = {}

    def key(self, args: tuple[Any, ...], kwargs: dict[str, Any], offset_provider: Any) -> Hashable:
        names = tuple(kwargs)
        if (getters := self._getters.get((len(args), names))) is None:
            getters = self._getters[(len(args), names)] = (
                len(self._getters),
                *self._make_getters(len(args), names),
            )
        signature, fields, tuples, static, patched = getters
        values = (*args, *kwargs.values())
        try:
            field_ids = [*map(id, itertools.chain.from_iterable(map(_ATTRS, fields(values))))]
        except AttributeError:
            field_ids = [i for f in fields(values) for i in _field_key(f)]
        return (
            signature,
            # by entry, not by the mapping's identity: a mapping updated in place would otherwise
            # replay the connectivities of the call that built the plan; the names are strings,
            # so they also delimit the ids that follow
            *offset_provider,
            *map(id, offset_provider.values()),
            # A field object is often rebuilt per call around the same buffer and domain (a
            # wrapper or view), which describe the argument vector entries just as well.
            *field_ids,
            *map(_tuple_key, tuples(values)),
            *static(values),
            # a value of another type is a miss, so that the call path validates it; a Python int
            # is typed int32 or int64 by its value
            *[
                (c, -(2**31) <= v < 2**31) if (c := v.__class__) is int else c
                for v in patched(values)
            ],
        )

    def _make_getters(self, n_args: int, kwarg_names: tuple[str, ...]) -> tuple[Callable, ...]:
        """Select the key items of one call signature: n-d fields and the fields in tuples by
        buffer and domain, static scalars by value, and non-static scalars and 0-d fields, which
        are re-converted on replay, by type."""
        fields: list[int] = []
        tuples: list[int] = []
        static: list[int] = []
        patched: list[int] = []
        names = (*self._param_names[:n_args], *kwarg_names)
        for i, name in enumerate(names):
            type_ = self._param_types.get(name)
            if name in self._static:
                static.append(i)
            elif isinstance(type_, ts.FieldType):
                (fields if type_.dims else patched).append(i)
            elif isinstance(type_, ts.TupleType):
                tuples.append(i)
            elif isinstance(type_, ts.ScalarType):
                patched.append(i)
        return tuple(map(_items_getter, (fields, tuples, static, patched)))

    def _patch(self, is_kw: bool, src: int | str, name: str, value: Any) -> Patch | bool | None:
        """Return the patch for one argument, None if it needs none, False if plans can't handle it."""
        type_ = self._param_types.get(name)
        if type_ is None:
            return False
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
        if self.misses > 4 * config.CALL_PLANS_MAX:
            self.disable()
            return
        if len(args) > len(self._param_names):
            return
        patches: list[Patch] = []
        for is_kw, items in (
            (False, ((i, self._param_names[i], a) for i, a in enumerate(args))),
            (True, ((k, k, v) for k, v in kwargs.items())),
        ):
            for src, name, value in items:
                patch = self._patch(is_kw, src, name, value)
                if patch is False:
                    return
                if patch is not None:
                    patches.append(patch)  # type: ignore[arg-type]
        replay = program.make_replay(patches)
        if replay is None:
            return
        while self.plans and len(self.plans) >= config.CALL_PLANS_MAX:
            try:
                oldest = next(iter(self.plans))
            except (RuntimeError, StopIteration):  # a weakref callback evicted a plan meanwhile
                continue
            self.plans.pop(oldest, None)
        self.plans[key] = (replay, self._references(key, args, kwargs, offset_provider))
        stats["plans"] += 1

    def _references(
        self, key: Hashable, args: tuple[Any, ...], kwargs: dict[str, Any], offset_provider: Any
    ) -> list:
        _, fields, tuples, *_ = self._getters[(len(args), tuple(kwargs))]
        values = (*args, *kwargs.values())
        objects = {id(c): c for c in offset_provider.values()}
        for field in (*fields(values), *(f for t in tuples(values) for f in _leaves(t))):
            for obj in _buffer_and_domain(field):
                objects[id(obj)] = obj
        plans = self.plans

        def evict(_: weakref.ref) -> None:
            plans.pop(key, None)

        references: list = []
        for obj in objects.values():
            try:
                references.append(weakref.ref(obj, evict))
            except TypeError:
                references.append(obj)
        return references

    def disable(self) -> None:
        self.disabled = True
        self.plans.clear()


def _buffer_and_domain(field: Any) -> tuple[Any, Any]:
    return getattr(field, "_ndarray", field), getattr(field, "_domain", None)


_ATTRS = operator.attrgetter("_ndarray", "_domain")


def _field_key(field: Any) -> tuple[int, int]:
    # not keyed by class: field classes are Protocols, whose metaclass hashes in Python
    return id(getattr(field, "_ndarray", field)), id(getattr(field, "_domain", None))


def _tuple_key(value: tuple) -> tuple:
    return tuple(_tuple_key(v) if isinstance(v, tuple) else _field_key(v) for v in value)


def _leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, tuple):
        for v in value:
            yield from _leaves(v)
    else:
        yield value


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
    return ProgramCallPlans(param_names, param_types, static)
