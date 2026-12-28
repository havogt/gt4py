# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

# TODO(tehrengruber): All field operators and programs should be executable
#  as is at some point. Adopt tests to also run on the regular python objects.
import re
import warnings

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import errors, constructors, common, int32, neighbor_sum

from next_tests.integration_tests import cases
from next_tests.integration_tests.cases import (
    E2V,
    E2VDim,
    Edge,
    IDim,
    JDim,
    KDim,
    Vertex,
    cartesian_case,
    exec_alloc_descriptor,
    unstructured_case,
    unstructured_case_3d,
)
from next_tests.integration_tests.cases_utils import mesh_descriptor
from next_tests.fixtures.past_common import (
    copy_program_def,
    copy_restrict_program_def,
    double_copy_program_def,
    float64,
    identity_def,
)


def test_identity_fo_execution(cartesian_case, identity_def):
    identity = gtx.field_operator(identity_def, backend=cartesian_case.backend)

    in_field = cases.allocate(cartesian_case, identity, "in_field").strategy(
        cases.ConstInitializer(1)
    )()
    out_field = cases.allocate(cartesian_case, identity, "in_field").strategy(
        cases.ConstInitializer(0)
    )()

    cases.verify(
        cartesian_case,
        identity,
        in_field,
        out=out_field,
        ref=np.ones((cartesian_case.default_sizes[IDim])),
    )


@pytest.mark.uses_program_with_sliced_out_arguments
@pytest.mark.uses_cartesian_shift
def test_shift_by_one_execution(cartesian_case):
    @gtx.field_operator
    def shift_by_one(in_field: cases.IFloatField) -> cases.IFloatField:
        return in_field(IDim + 1)

    # direct call to field operator
    # TODO(tehrengruber): slicing located fields not supported currently
    # shift_by_one(in_field, out=out_field[:-1], offset_provider={"Ioff": IDim})

    @gtx.program
    def shift_by_one_program(in_field: cases.IFloatField, out_field: cases.IFloatField):
        shift_by_one(in_field, out=out_field[:-1])

    in_field = cases.allocate(cartesian_case, shift_by_one_program, "in_field").extend(
        {IDim: (0, 1)}
    )()
    out_field = cases.allocate(cartesian_case, shift_by_one_program, "out_field")()

    cases.verify(
        cartesian_case,
        shift_by_one_program,
        in_field,
        out_field,
        inout=out_field[:-1],
        ref=in_field[1:-1],
    )


def test_copy_execution(cartesian_case, copy_program_def):
    copy_program = gtx.program(copy_program_def, backend=cartesian_case.backend)

    cases.verify_with_default_data(cartesian_case, copy_program, ref=lambda in_field: in_field)


def test_embedded_program_call_is_silent():
    """Embedded execution is the default (no backend): calling it must not warn."""
    dim = gtx.Dimension("EmbeddedSilentDim")

    @gtx.field_operator
    def add_one(a: gtx.Field[gtx.Dims[dim], gtx.float64]) -> gtx.Field[gtx.Dims[dim], gtx.float64]:
        return a + 1.0

    @gtx.program
    def prog(a: gtx.Field[gtx.Dims[dim], gtx.float64], out: gtx.Field[gtx.Dims[dim], gtx.float64]):
        add_one(a, out=out)

    assert prog.backend is None
    a = gtx.as_field([dim], np.arange(3.0))
    out = gtx.zeros({dim: 3})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prog(a, out, offset_provider={})

    assert not [w for w in caught if "Using Python execution" in str(w.message)]
    np.testing.assert_array_equal(out.asnumpy(), np.arange(3.0) + 1.0)


def test_double_copy_execution(cartesian_case, double_copy_program_def):
    double_copy_program = gtx.program(double_copy_program_def, backend=cartesian_case.backend)

    cases.verify_with_default_data(
        cartesian_case, double_copy_program, ref=lambda in_field, intermediate_field: in_field
    )


@pytest.mark.uses_program_with_sliced_out_arguments
def test_copy_restricted_execution(cartesian_case, copy_restrict_program_def):
    copy_restrict_program = gtx.program(copy_restrict_program_def, backend=cartesian_case.backend)

    cases.verify_with_default_data(
        cartesian_case,
        copy_restrict_program,
        ref=lambda in_field: np.array(
            [
                in_field[i] if i in range(1, 2) else 0
                for i in range(0, cartesian_case.default_sizes[IDim])
            ]
        ),
    )


def test_calling_fo_from_fo_execution(cartesian_case):
    @gtx.field_operator
    def pow_two(field: cases.IFloatField) -> cases.IFloatField:
        return field * field

    @gtx.field_operator
    def pow_three(field: cases.IFloatField) -> cases.IFloatField:
        return field * pow_two(field)

    @gtx.program
    def fo_from_fo_program(in_field: cases.IFloatField, out: cases.IFloatField):
        pow_three(in_field, out=out)

    cases.verify_with_default_data(
        cartesian_case, fo_from_fo_program, ref=lambda in_field: in_field**3
    )


@pytest.mark.uses_tuple_returns
def test_tuple_program_return_constructed_inside(cartesian_case):
    @gtx.field_operator
    def pack_tuple(
        a: cases.IFloatField, b: cases.IFloatField
    ) -> tuple[cases.IFloatField, cases.IFloatField]:
        return (a, b)

    @gtx.program
    def prog(
        a: cases.IFloatField,
        b: cases.IFloatField,
        out_a: cases.IFloatField,
        out_b: cases.IFloatField,
    ):
        pack_tuple(a, b, out=(out_a, out_b))

    a = cases.allocate(cartesian_case, prog, "a")()
    b = cases.allocate(cartesian_case, prog, "b")()
    out_a = cases.allocate(cartesian_case, prog, "out_a")()
    out_b = cases.allocate(cartesian_case, prog, "out_b")()

    cases.verify(cartesian_case, prog, a, b, out_a, out_b, inout=(out_a, out_b), ref=(a, b))


@pytest.mark.uses_program_with_sliced_out_arguments
@pytest.mark.uses_tuple_returns
def test_tuple_program_return_constructed_inside_with_slicing(cartesian_case):
    @gtx.field_operator
    def pack_tuple(
        a: cases.IFloatField, b: cases.IFloatField
    ) -> tuple[cases.IFloatField, cases.IFloatField]:
        return (a, b)

    @gtx.program
    def prog(
        a: cases.IFloatField,
        b: cases.IFloatField,
        out_a: cases.IFloatField,
        out_b: cases.IFloatField,
    ):
        pack_tuple(a, b, out=(out_a[1:], out_b[1:]))

    a = cases.allocate(cartesian_case, prog, "a").strategy(cases.ConstInitializer(1))()
    b = cases.allocate(cartesian_case, prog, "b").strategy(cases.ConstInitializer(2))()
    out_a = cases.allocate(cartesian_case, prog, "out_a").strategy(cases.ConstInitializer(0))()
    out_b = cases.allocate(cartesian_case, prog, "out_b").strategy(cases.ConstInitializer(0))()

    cases.run(cartesian_case, prog, a, b, out_a, out_b, offset_provider={})

    assert np.allclose(
        (a[1:].asnumpy(), b[1:].asnumpy()), (out_a[1:].asnumpy(), out_b[1:].asnumpy())
    )
    assert out_a[0].as_scalar() == 0 and out_b[0].as_scalar() == 0


@pytest.mark.uses_tuple_returns
def test_tuple_program_return_constructed_inside_nested(cartesian_case):
    @gtx.field_operator
    def pack_tuple(
        a: cases.IFloatField, b: cases.IFloatField, c: cases.IFloatField
    ) -> tuple[tuple[cases.IFloatField, cases.IFloatField], cases.IFloatField]:
        return ((a, b), c)

    @gtx.program
    def prog(
        a: cases.IFloatField,
        b: cases.IFloatField,
        c: cases.IFloatField,
        out_a: cases.IFloatField,
        out_b: cases.IFloatField,
        out_c: cases.IFloatField,
    ):
        pack_tuple(a, b, c, out=((out_a, out_b), out_c))

    a = cases.allocate(cartesian_case, prog, "a").strategy(cases.ConstInitializer(1))()
    b = cases.allocate(cartesian_case, prog, "b").strategy(cases.ConstInitializer(2))()
    c = cases.allocate(cartesian_case, prog, "b").strategy(cases.ConstInitializer(3))()
    out_a = cases.allocate(cartesian_case, prog, "out_a").strategy(cases.ConstInitializer(0))()
    out_b = cases.allocate(cartesian_case, prog, "out_b").strategy(cases.ConstInitializer(0))()
    out_c = cases.allocate(cartesian_case, prog, "out_c").strategy(cases.ConstInitializer(0))()

    cases.verify(
        cartesian_case,
        prog,
        a,
        b,
        c,
        out_a,
        out_b,
        out_c,
        inout=((out_a, out_b), out_c),
        ref=((a, b), c),
    )


def test_wrong_argument_type(cartesian_case, copy_program_def):
    copy_program = gtx.program(copy_program_def, backend=cartesian_case.backend)

    inp = cartesian_case.as_field([JDim], np.ones((cartesian_case.default_sizes[JDim],)))
    out = cases.allocate(cartesian_case, copy_program, "out").strategy(cases.ConstInitializer(1))()

    with pytest.raises(errors.DSLError) as exc_info:
        # program is defined on Field[[IDim], ...], but we call with
        #  Field[[JDim], ...]
        copy_program(inp, out, offset_provider={})

    msgs = [
        r"- Expected argument 'in_field' to be of type 'Field\[\[IDim], float64\]',"
        r" got 'Field\[\[JDim\], float64\]'."
    ]
    for msg in msgs:
        assert re.search(msg, exc_info.value.__cause__.args[0]) is not None


@pytest.mark.checks_specific_error
def test_dimensions_domain(cartesian_case):
    @gtx.field_operator
    def empty_domain_fieldop(a: cases.IJField):
        return a

    @gtx.program
    def empty_domain_program(a: cases.IJField, out_field: cases.IJField):
        empty_domain_fieldop(a, out=out_field, domain={JDim: (0, 1), IDim: (0, 1)})

    a = cases.allocate(cartesian_case, empty_domain_program, "a")()
    out_field = cases.allocate(cartesian_case, empty_domain_program, "out_field")()

    with pytest.raises(
        ValueError, match=(r"Dimensions in out field and field domain are not equivalent")
    ):
        cases.run(cartesian_case, empty_domain_program, a, out_field, offset_provider={})


@pytest.mark.uses_origin
def test_out_field_arg_with_non_zero_domain_start(cartesian_case, copy_program_def):
    copy_program = gtx.program(copy_program_def, backend=cartesian_case.backend)

    size = cartesian_case.default_sizes[IDim]

    inp = cases.allocate(cartesian_case, copy_program, "in_field").unique()()
    out = constructors.empty(
        common.domain({IDim: (1, size - 2)}),
        allocator=cartesian_case.allocator,
    )
    ref = inp.asnumpy()[1:-2]

    cases.verify(cartesian_case, copy_program, inp, out=out, ref=ref)


@pytest.mark.uses_origin
def test_in_field_arg_with_non_zero_domain_start(cartesian_case, copy_program_def):
    @gtx.field_operator
    def identity(a: cases.IField) -> cases.IField:
        return a

    @gtx.program
    def copy_program(a: cases.IField, out: cases.IField):
        identity(a, out=out, domain={IDim: (1, 9)})

    inp = constructors.full(
        common.domain({IDim: (1, 9)}),
        42,
        dtype=np.int32,
        allocator=cartesian_case.allocator,
    )
    out = cases.allocate(cartesian_case, copy_program, "out", sizes={IDim: 10})()
    ref = out.asnumpy().copy()  # ensure we are not writing to `out` outside the domain
    ref[1:9] = inp.asnumpy()

    cases.verify(cartesian_case, copy_program, inp, out=out, ref=ref)


@pytest.mark.uses_scalar_in_domain
def test_parameters_named_like_binding_identifiers(cartesian_case):
    @gtx.field_operator
    def add(a: cases.IField, b: gtx.int32) -> cases.IField:
        return a + b

    @gtx.program
    def testee(
        inp: cases.IField,
        out: cases.IField,
        start: gtx.int32,
        stop: gtx.int32,
        exec_info: gtx.int32,
        _gt_exec_info: gtx.int32,
        _gt_start: gtx.int32,
        _gt_return: gtx.int32,
    ):
        add(
            inp,
            exec_info + _gt_exec_info + _gt_start + _gt_return,
            out=out,
            domain={IDim: (start, stop)},
        )

    start, stop = 1, cartesian_case.default_sizes[IDim] - 1
    inp = cases.allocate(cartesian_case, testee, "inp")()
    out = cases.allocate(cartesian_case, testee, "out")()
    ref = out.asnumpy().copy()
    ref[start:stop] = inp.asnumpy()[start:stop] + 10

    cases.verify(cartesian_case, testee, inp, out, start, stop, 1, 2, 3, 4, inout=out, ref=ref)


@pytest.mark.uses_unstructured_shift
@pytest.mark.uses_scalar_in_domain
@pytest.mark.parametrize("one_edge, one_level", [(False, True), (True, False), (True, True)])
def test_unstructured_shift_of_temporary_with_one_point(
    unstructured_case_3d, one_edge: bool, one_level: bool
):
    """The temporary has a size of one in the dimensions in which the domain has one point."""

    @gtx.field_operator
    def testee_op(
        a: gtx.Field[gtx.Dims[Vertex, KDim], int32],
    ) -> gtx.Field[gtx.Dims[Edge, KDim], int32]:
        tmp = a * 2
        return tmp(E2V[0]) + neighbor_sum(tmp(E2V), axis=E2VDim)

    @gtx.program
    def one_level_prog(
        a: gtx.Field[gtx.Dims[Vertex, KDim], int32],
        edge: int32,
        level: int32,
        out: gtx.Field[gtx.Dims[Edge, KDim], int32],
    ):
        testee_op(a, out=out, domain={Edge: (0, edge), KDim: (level - 1, level)})

    @gtx.program
    def one_edge_prog(
        a: gtx.Field[gtx.Dims[Vertex, KDim], int32],
        edge: int32,
        level: int32,
        out: gtx.Field[gtx.Dims[Edge, KDim], int32],
    ):
        testee_op(a, out=out, domain={Edge: (0, 1), KDim: (0, level)})

    @gtx.program
    def one_point_prog(
        a: gtx.Field[gtx.Dims[Vertex, KDim], int32],
        edge: int32,
        level: int32,
        out: gtx.Field[gtx.Dims[Edge, KDim], int32],
    ):
        testee_op(a, out=out, domain={Edge: (0, 1), KDim: (level - 1, level)})

    edge, level = 3, 4
    testee = {
        (False, True): one_level_prog,
        (True, False): one_edge_prog,
        (True, True): one_point_prog,
    }[one_edge, one_level]
    a = cases.allocate(unstructured_case_3d, testee, "a")()
    out = cases.allocate(unstructured_case_3d, testee, "out")()
    e2v_table = unstructured_case_3d.offset_provider["E2V"].asnumpy()
    region = (slice(0, 1 if one_edge else edge), slice(level - 1 if one_level else 0, level))
    ref = out.asnumpy().copy()
    tmp = a.asnumpy()[e2v_table] * 2
    ref[region] = (tmp[:, 0] + tmp.sum(axis=1))[region]
    cases.verify(unstructured_case_3d, testee, a, edge, level, out=out, ref=ref)
