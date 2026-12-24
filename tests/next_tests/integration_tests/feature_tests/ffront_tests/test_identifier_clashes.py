# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import float64

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import IDim, KDim, cartesian_case
from next_tests.integration_tests.cases_utils import exec_alloc_descriptor


@pytest.mark.uses_cpp_keywords_as_names
def test_program_parameters(cartesian_case):
    @gtx.field_operator
    def testee_op(
        a: cases.IFloatField,
        b: cases.IFloatField,
        c: cases.IFloatField,
        d: cases.IFloatField,
        e: cases.IFloatField,
        f: cases.IFloatField,
        g: cases.IFloatField,
    ) -> cases.IFloatField:
        return a + b + c + d + e + f + g

    @gtx.program
    def testee(
        backend: cases.IFloatField,
        new: cases.IFloatField,
        auto: cases.IFloatField,
        ArgT0: cases.IFloatField,
        tmp_alloc__: cases.IFloatField,
        connectivities__: cases.IFloatField,
        _gt_backend: cases.IFloatField,
        out: cases.IFloatField,
    ):
        testee_op(backend, new, auto, ArgT0, tmp_alloc__, connectivities__, _gt_backend, out=out)

    cases.verify_with_default_data(cartesian_case, testee, ref=lambda *args: sum(args))


@pytest.mark.uses_parameter_named_like_dimension
def test_program_parameter_named_like_dimension(cartesian_case):
    @gtx.field_operator
    def testee_op(a: cases.IFloatField) -> cases.IFloatField:
        return a + 1.0

    @gtx.program
    def testee(IDim: cases.IFloatField, out: cases.IFloatField):
        testee_op(IDim, out=out)

    cases.verify_with_default_data(cartesian_case, testee, ref=lambda a: a + 1.0)


@pytest.mark.uses_scan
@pytest.mark.uses_cpp_keywords_as_names
def test_scan_operator_parameters_and_local_names(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def testee_scan(new: float64, auto: float64) -> float64:
        this = auto * 2.0
        return new + this * this

    @gtx.program
    def testee(a: gtx.Field[[KDim], float64], out: gtx.Field[[KDim], float64]):
        testee_scan(a, out=out)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, "out").zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=np.cumsum((2.0 * a.asnumpy()) ** 2))


@pytest.mark.uses_scan
def test_scan_operator_parameter_named_like_builtin(cartesian_case):
    @gtx.scan_operator(range=(KDim, 0, cartesian_case.default_sizes[KDim]), forward=True, init=0.0)
    def testee_scan(state: float64, log: float64) -> float64:
        return state + log

    @gtx.program
    def testee(a: gtx.Field[[KDim], float64], out: gtx.Field[[KDim], float64]):
        testee_scan(a, out=out)

    a = cases.allocate(cartesian_case, testee, "a")()
    out = cases.allocate(cartesian_case, testee, "out").zeros()()

    cases.verify(cartesian_case, testee, a, out=out, ref=np.cumsum(a.asnumpy()))


@pytest.mark.parametrize("name", ["new", "backend", "tmp_alloc__"])
def test_dimension_names(cartesian_case, name):
    Dim = gtx.Dimension(name)
    Field = gtx.Field[gtx.Dims[Dim], float64]

    @gtx.field_operator
    def testee_op(a: Field) -> Field:
        return a + 1.0

    @gtx.program
    def testee(a: Field, out: Field):
        testee_op(a, out=out)

    a = gtx.as_field([Dim], np.arange(5.0), allocator=cartesian_case.allocator)
    out = gtx.zeros({Dim: 5}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() + 1.0)


def test_dimension_names_differing_by_type_suffix(cartesian_case):
    X = gtx.Dimension("X")
    X_t = gtx.Dimension("X_t")
    Field = gtx.Field[gtx.Dims[X, X_t], float64]

    @gtx.field_operator
    def testee_op(a: Field) -> Field:
        return a + 1.0

    @gtx.program
    def testee(a: Field, out: Field):
        testee_op(a, out=out)

    a = gtx.as_field([X, X_t], np.arange(12.0).reshape(3, 4), allocator=cartesian_case.allocator)
    out = gtx.zeros({X: 3, X_t: 4}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, a, out=out, ref=a.asnumpy() + 1.0)


def test_program_names(cartesian_case):
    @gtx.field_operator
    def testee_op(a: cases.IFloatField) -> cases.IFloatField:
        return a + 1.0

    @gtx.program
    def new(a: cases.IFloatField, out: cases.IFloatField):
        testee_op(a, out=out)

    @gtx.program
    def main(a: cases.IFloatField, out: cases.IFloatField):
        testee_op(a, out=out)

    for testee in (new, main):
        cases.verify_with_default_data(cartesian_case, testee, ref=lambda a: a + 1.0)


@gtx.field_operator
def _square_plus(x: float64) -> float64:
    return x * x + x


@gtx.field_operator
def _local_named_like_local_of_caller(y: float64) -> float64:
    t = y * 2.0
    return t * t + t


@gtx.field_operator
def _nested_local_named_like_local_of_caller(y: float64) -> float64:
    t = y * 2.0
    return _square_plus(t + 1.0) - t * t


def _local_ref(y):
    return (2 * y) ** 2 + 2 * y


def _nested_local_ref(y):
    return (2 * y + 1) ** 2 + (2 * y + 1) - (2 * y) ** 2


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_same_local(carry: float64, x: float64) -> float64:
    t = x * 3.0
    return _local_named_like_local_of_caller(x) - t * t


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_same_local_and_parameter(carry: float64, x: float64) -> float64:
    t = x * 3.0
    return _nested_local_named_like_local_of_caller(x + 1.0) - t * t - x * x


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_same_local_two_calls(carry: float64, x: float64) -> float64:
    t = x * 3.0
    return (
        _nested_local_named_like_local_of_caller(t - 1.0)
        - _nested_local_named_like_local_of_caller(t + 1.0)
        - _local_named_like_local_of_caller(x)
        - t * x
    )


@pytest.mark.uses_scan
@pytest.mark.parametrize(
    "testee, ref",
    [
        (_scan_same_local, lambda x: _local_ref(x) - (3 * x) ** 2),
        (
            _scan_same_local_and_parameter,
            lambda x: _nested_local_ref(x + 1) - (3 * x) ** 2 - x**2,
        ),
        (
            _scan_same_local_two_calls,
            lambda x: (
                _nested_local_ref(3 * x - 1)
                - _nested_local_ref(3 * x + 1)
                - _local_ref(x)
                - 3 * x**2
            ),
        ),
    ],
    ids=["same_local", "same_local_and_parameter", "two_calls"],
)
def test_locals_of_function_called_in_scan(cartesian_case, testee, ref):
    data = np.arange(12.0).reshape(3, 4)
    a = gtx.as_field([IDim, KDim], data, allocator=cartesian_case.allocator)
    out = gtx.zeros({IDim: 3, KDim: 4}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, a, out=out, ref=ref(data))


@gtx.field_operator
def _scalar_same_local(a: cases.IFloatField, s: float64) -> cases.IFloatField:
    t = s * 3.0
    return a * (_nested_local_named_like_local_of_caller(t + 1.0) - t * t)


def test_locals_of_function_called_with_scalar(cartesian_case):
    cases.verify_with_default_data(
        cartesian_case,
        _scalar_same_local,
        ref=lambda a, s: a * (_nested_local_ref(3 * s + 1) - (3 * s) ** 2),
    )


@gtx.field_operator
def _is_large(y: float64, z: float64) -> bool:
    t = z * 2.0
    return y * y + t * t > 30.0


@gtx.field_operator
def _condition_same_local(a: cases.IFloatField, x: float64, z: float64) -> cases.IFloatField:
    t = x + 3.0
    return (a if _is_large(t + 1.0, z) else a * 2.0) * t


@pytest.mark.parametrize("x, z", [(3.0, 1.0), (0.5, 0.5), (0.5, 4.0), (2.0, -1.0)])
def test_locals_of_function_called_in_condition(cartesian_case, x, z):
    a = cases.allocate(cartesian_case, _condition_same_local, "a")()
    out = cases.allocate(cartesian_case, _condition_same_local, cases.RETURN)()
    factor = (1.0 if (x + 4.0) ** 2 + (2.0 * z) ** 2 > 30.0 else 2.0) * (x + 3.0)

    cases.verify(cartesian_case, _condition_same_local, a, x, z, out=out, ref=a.asnumpy() * factor)


@gtx.field_operator
def _difference_of_products(
    a: tuple[cases.IFloatField, cases.IFloatField], c: tuple[cases.IFloatField, cases.IFloatField]
) -> cases.IFloatField:
    return a[0] - c[0] * a[1]


@gtx.field_operator
def _param_with_trailing_underscore(
    a: cases.IFloatField, b: cases.IFloatField, a_: tuple[cases.IFloatField, cases.IFloatField]
) -> cases.IFloatField:
    return _difference_of_products((a, b), a_)


def test_param_named_like_renamed_param_of_function(cartesian_case):
    cases.verify_with_default_data(
        cartesian_case, _param_with_trailing_underscore, ref=lambda a, b, a_: a - a_[0] * b
    )


@gtx.field_operator
def _scale_by_difference(f: cases.IFloatField, a: float64, c: float64) -> cases.IFloatField:
    values = (a * a, a - c)
    return f * values[1]


@gtx.program
def _scalar_param_with_trailing_underscore(
    f: cases.IFloatField, a: float64, a_: float64, out: cases.IFloatField
):
    _scale_by_difference(f, a * 3.0, a_, out=out)


def test_scalar_param_named_like_renamed_param_of_function(cartesian_case):
    cases.verify_with_default_data(
        cartesian_case,
        _scalar_param_with_trailing_underscore,
        ref=lambda f, a, a_: f * (a * 3.0 - a_),
    )


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _accumulate(state: float64, x: float64) -> float64:
    return state + x


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_abc(state: float64, a: float64, b: float64, c: float64) -> float64:
    return 0.5 * state + a - b * c


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_bac(state: float64, b: float64, a: float64, c: float64) -> float64:
    return 0.5 * state + a - b * c


@gtx.field_operator
def _arg_named_like_later_param(
    b: cases.IKFloatField, x: cases.IKFloatField, y: cases.IKFloatField
) -> cases.IKFloatField:
    return _scan_abc(b, _accumulate(x), y * y)


@gtx.field_operator
def _arg_named_like_earlier_param(
    b: cases.IKFloatField, x: cases.IKFloatField, y: cases.IKFloatField
) -> cases.IKFloatField:
    return _scan_bac(_accumulate(x), b, y * y)


@gtx.field_operator
def _arg_named_like_carry(
    state: cases.IKFloatField, x: cases.IKFloatField, y: cases.IKFloatField
) -> cases.IKFloatField:
    return _scan_abc(state, _accumulate(x), y * y)


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_ua(carry: float64, u: float64, a: float64) -> float64:
    return carry + 100.0 * u + a


@gtx.field_operator
def _field_in_arg_named_like_other_param(
    a: cases.IKFloatField, b: cases.IKFloatField
) -> cases.IKFloatField:
    return _scan_ua(a + 1.0, _accumulate(b))


@pytest.mark.uses_scan
def test_field_in_scan_operator_argument_named_like_other_param(cartesian_case):
    a, b = np.arange(24.0).reshape(2, 3, 4)
    ref = np.cumsum(100.0 * (a + 1.0) + np.cumsum(b, axis=1), axis=1)
    fields = (gtx.as_field([IDim, KDim], f, allocator=cartesian_case.allocator) for f in (a, b))
    out = gtx.zeros({IDim: 3, KDim: 4}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, _field_in_arg_named_like_other_param, *fields, out=out, ref=ref)


@pytest.mark.uses_scan
@pytest.mark.parametrize(
    "testee", [_arg_named_like_later_param, _arg_named_like_earlier_param, _arg_named_like_carry]
)
def test_scan_operator_argument_names(cartesian_case, testee):
    a, x, y = np.arange(36.0).reshape(3, 3, 4)
    ref = a - np.cumsum(x, axis=1) * y**2
    for k in range(1, 4):
        ref[:, k] += 0.5 * ref[:, k - 1]
    fields = (gtx.as_field([IDim, KDim], f, allocator=cartesian_case.allocator) for f in (a, x, y))
    out = gtx.zeros({IDim: 3, KDim: 4}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, *fields, out=out, ref=ref)


@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_param_named_like_builtin(state: float64, log: float64) -> float64:
    t = log + log
    return state + t * t * log


@gtx.field_operator
def _param_named_like_builtin(a: cases.IKFloatField, b: cases.IKFloatField) -> cases.IKFloatField:
    return _scan_param_named_like_builtin(a * b)


# `cast_` is the name of a builtin of the iterator IR
@gtx.scan_operator(range=(KDim, 0, 4), forward=True, init=0.0)
def _scan_param_named_cast(state: float64, cast: float64) -> float64:
    cast = cast + cast
    return state + cast * cast * cast / 4.0


@gtx.field_operator
def _params_named_cast(cast: cases.IKFloatField, b: cases.IKFloatField) -> cases.IKFloatField:
    return _scan_param_named_cast(cast * b) * 2.0


@pytest.mark.uses_scan
@pytest.mark.parametrize("testee", [_param_named_like_builtin, _params_named_cast])
def test_scan_operator_parameter_named_like_builtin_used_repeatedly(cartesian_case, testee):
    a, b = np.arange(24.0).reshape(2, 3, 4)
    ref = np.cumsum(4.0 * (a * b) ** 3, axis=1)
    fields = (gtx.as_field([IDim, KDim], f, allocator=cartesian_case.allocator) for f in (a, b))
    out = gtx.zeros({IDim: 3, KDim: 4}, allocator=cartesian_case.allocator)

    cases.verify(cartesian_case, testee, *fields, out=out, ref=ref)


@gtx.field_operator
def _shift_param_named_like_builtin(
    log: cases.IFloatField, b: cases.IFloatField
) -> cases.IFloatField:
    return log(IDim + 1) * log + b * b


@gtx.field_operator
def _field_operator_param_named_like_builtin(
    a: cases.IFloatField, b: cases.IFloatField
) -> cases.IFloatField:
    return _shift_param_named_like_builtin(a * b, b)


@pytest.mark.uses_cartesian_shift
def test_field_operator_parameter_named_like_builtin(cartesian_case):
    a = cases.allocate(
        cartesian_case, _field_operator_param_named_like_builtin, "a", extend={IDim: (0, 1)}
    )()
    b = cases.allocate(
        cartesian_case, _field_operator_param_named_like_builtin, "b", extend={IDim: (0, 1)}
    )()
    out = cases.allocate(cartesian_case, _field_operator_param_named_like_builtin, cases.RETURN)()
    ab = a.asnumpy() * b.asnumpy()

    cases.verify(
        cartesian_case,
        _field_operator_param_named_like_builtin,
        a,
        b,
        out=out,
        ref=ab[1:] * ab[:-1] + b.asnumpy()[:-1] ** 2,
    )
