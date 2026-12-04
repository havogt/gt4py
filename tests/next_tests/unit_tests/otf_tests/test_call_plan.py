# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gc
import weakref

import numpy as np
import pytest

from gt4py import next as gtx
from gt4py.next import common, config
from gt4py.next.otf import arguments, call_plan
from gt4py.next.type_system import type_specifications as ts


IDim = gtx.Dimension("IDim")
F64 = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
I32 = ts.ScalarType(kind=ts.ScalarKind.INT32)
PARAM_TYPES = {
    "a": ts.FieldType(dims=[IDim], dtype=F64),
    "s": F64,
    "z": ts.FieldType(dims=[], dtype=F64),
    "n": I32,
    "out": ts.FieldType(dims=[IDim], dtype=F64),
}


class FakeProgram:
    def __init__(self):
        self.patches = None
        self.replayed = []

    def make_replay(self, patches):
        self.patches = list(patches)
        return lambda args, kwargs: self.replayed.append((args, kwargs))


def make_plans(static=()):
    plans = call_plan.make_program_call_plans(
        list(PARAM_TYPES),
        PARAM_TYPES,
        {arguments.StaticArg: static} if static else {},
    )
    assert plans is not None
    return plans


def field(size=5):
    return gtx.as_field([IDim], np.zeros(size))


def zero_dim(value=1.0):
    return gtx.as_field([], np.array(value))


def new_wrapper(f):
    return common._field(f.ndarray, domain=f.domain)


@pytest.fixture
def args():
    return [field(), 2.0, zero_dim(), 3, field()]


def add(plans, args, kwargs=None, offset_provider=None):
    kwargs = kwargs or {}
    offset_provider = {} if offset_provider is None else offset_provider
    key = plans.key(tuple(args), kwargs, offset_provider)
    plans.add(key, FakeProgram(), tuple(args), kwargs, offset_provider)
    return key


def test_hit(args):
    plans = make_plans()
    key = add(plans, args)
    assert key in plans.plans
    assert plans.key(tuple(args), {}, {}) == key


def test_miss_on_fresh_buffer(args):
    plans = make_plans()
    key = add(plans, args)
    args[0] = field()
    assert plans.key(tuple(args), {}, {}) != key


def test_hit_on_new_wrapper_around_same_buffer(args):
    plans = make_plans()
    key = add(plans, args)
    wrapper = new_wrapper(args[0])
    assert wrapper is not args[0] and wrapper.ndarray is args[0].ndarray
    args[0] = wrapper
    assert plans.key(tuple(args), {}, {}) == key


def test_miss_on_same_buffer_with_other_domain(args):
    plans = make_plans()
    key = add(plans, args)
    a = args[0]
    args[0] = common._field(a.ndarray, domain=common.domain({IDim: (1, 6)}))
    assert plans.key(tuple(args), {}, {}) != key


def test_scalar_and_zero_dim_field_are_patched_not_keyed(args):
    plans = make_plans()
    program = FakeProgram()
    key = plans.key(tuple(args), {}, {})
    plans.add(key, program, tuple(args), {}, {})
    assert program.patches == [
        (False, 1, "s", "scalar"),
        (False, 2, "z", "zero_dim_field"),
        (False, 3, "n", "scalar"),
    ]
    args[1] = 4.0
    args[2] = zero_dim(7.0)
    args[3] = 9
    assert plans.key(tuple(args), {}, {}) == key


def test_static_scalar_is_keyed_by_value(args):
    plans = make_plans(static=("n",))
    program = FakeProgram()
    key = plans.key(tuple(args), {}, {})
    plans.add(key, program, tuple(args), {}, {})
    assert (False, 3, "n", "scalar") not in program.patches
    assert plans.key(tuple(args), {}, {}) == key
    args[3] = 4
    assert plans.key(tuple(args), {}, {}) != key


def test_kwargs_are_a_separate_signature(args):
    plans = make_plans()
    key = add(plans, args)
    kwargs = {"out": args.pop()}
    assert plans.key(tuple(args), kwargs, {}) != key
    kw_key = add(plans, args, kwargs)
    assert plans.key(tuple(args), dict(kwargs), {}) == kw_key


def test_offset_provider_updated_in_place(args):
    plans = make_plans()
    offset_provider = {"Ioff": IDim}
    key = add(plans, args, offset_provider=offset_provider)
    assert plans.key(tuple(args), {}, dict(offset_provider)) == key
    offset_provider["Ioff"] = gtx.Dimension("JDim")
    assert plans.key(tuple(args), {}, offset_provider) != key
    offset_provider["Joff"] = offset_provider.pop("Ioff")
    assert plans.key(tuple(args), {}, offset_provider) != key


def test_miss_on_scalar_of_other_type(args):
    plans = make_plans()
    key = add(plans, args)
    args[1] = 2
    assert plans.key(tuple(args), {}, {}) != key


def test_miss_on_int_beyond_int32(args):
    plans = make_plans()
    key = add(plans, args)
    args[3] = 2**31
    assert plans.key(tuple(args), {}, {}) != key


def test_plan_holds_no_arguments_and_is_evicted_with_them(args):
    plans = make_plans()
    buffer = weakref.ref(args[0].ndarray)
    add(plans, args)
    assert len(plans.plans) == 1
    args[0] = field()
    gc.collect()
    assert buffer() is None
    assert not plans.plans


def test_plan_is_evicted_with_a_connectivity(args):
    plans = make_plans()
    offset_provider = {"Ioff": gtx.as_field([IDim], np.arange(5, dtype=gtx.IndexType))}
    add(plans, args, offset_provider=offset_provider)
    assert len(plans.plans) == 1
    del offset_provider["Ioff"]
    gc.collect()
    assert not plans.plans


def test_plan_survives_a_buffer_swap_only_as_a_miss(args):
    plans = make_plans()
    key = add(plans, args)
    args[0]._set_buffer(np.ones(5))
    gc.collect()
    assert not plans.plans
    assert plans.key(tuple(args), {}, {}) != key


def test_lru_eviction(args, monkeypatch):
    monkeypatch.setattr(config, "CALL_PLANS_MAX", 2)
    plans = make_plans()
    keys, alive = [], []
    for _ in range(3):
        args[0] = field()
        alive.append(args[0])
        keys.append(add(plans, args))
    assert list(plans.plans) == keys[1:]


def test_disabled_after_misses(args, monkeypatch):
    monkeypatch.setattr(config, "CALL_PLANS_MAX", 2)
    plans = make_plans()
    for _ in range(4 * 2):
        args[0] = field()
        add(plans, args)
    assert not plans.disabled
    args[0] = field()
    add(plans, args)
    assert plans.disabled
    assert not plans.plans


def test_disable_drops_plans(args):
    plans = make_plans()
    add(plans, args)
    plans.disable()
    assert plans.disabled
    assert not plans.plans


def test_tuple_keyed_by_its_fields():
    types = {"t": ts.TupleType(types=[PARAM_TYPES["a"], PARAM_TYPES["a"]])}
    plans = call_plan.make_program_call_plans(list(types), types, {})
    t = (field(), field())
    key = plans.key((t,), {}, {})
    plans.add(key, FakeProgram(), (t,), {}, {})
    assert key in plans.plans
    assert plans.key(((new_wrapper(t[0]), t[1]),), {}, {}) == key
    assert plans.key(((t[0], field()),), {}, {}) != key
    assert plans.key((((t[0], t[1]),),), {}, {}) != key
    t[1]._set_buffer(np.ones(5))
    gc.collect()
    assert not plans.plans


def test_scalar_for_field_parameter_is_rejected(args):
    plans = make_plans()
    args[0] = 1.0
    add(plans, args)
    assert not plans.plans


def test_unsupported_descriptor():
    class OtherDescriptor(arguments.ArgStaticDescriptor):
        pass

    assert (
        call_plan.make_program_call_plans(list(PARAM_TYPES), PARAM_TYPES, {OtherDescriptor: ("a",)})
        is None
    )
