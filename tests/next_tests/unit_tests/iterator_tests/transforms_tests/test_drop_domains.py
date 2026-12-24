# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy

import pytest

from gt4py import eve
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import infer_domain, remove_broadcast
from gt4py.next.iterator.transforms.drop_domains import drop_domains
from gt4py.next.iterator.type_system import inference as type_inference
from gt4py.next.type_system import type_specifications as ts


IDim = common.Dimension("IDim")
KDim = common.Dimension("KDim", kind=common.DimensionKind.VERTICAL)
Vertex = common.Dimension("Vertex")
Edge = common.Dimension("Edge")
V2EDim = common.Dimension("V2E", kind=common.DimensionKind.LOCAL)
V2E = common.NeighborConnectivityType(
    domain=(Vertex, V2EDim), codomain=Edge, skip_value=None, dtype=None, max_neighbors=4
)
INF = (itir.InfinityLiteral.NEGATIVE, itir.InfinityLiteral.POSITIVE)

float_type = ts.ScalarType(kind=ts.ScalarKind.FLOAT64)
int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)


def field(*dims: common.Dimension) -> ts.FieldType:
    return ts.FieldType(dims=list(dims), dtype=float_type)


def cartesian(ranges: dict) -> itir.FunCall:
    return im.domain(common.GridType.CARTESIAN, ranges)


ik_domain = cartesian({IDim: (0, 5), KDim: (3, 9)})
increment = im.lambda_("it")(im.plus(im.deref("it"), 1.0))
scan = im.scan(im.lambda_("carry", "it")(im.plus("carry", im.deref("it"))), True, 0.0, KDim)


def program(
    expr: itir.Expr, domain: itir.Expr = ik_domain, out_type: ts.TypeSpec = field(IDim, KDim)
) -> itir.Program:
    return itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("ik", field(IDim, KDim)),
            im.sym("i", field(IDim)),
            im.sym("k", field(KDim)),
            im.sym("edge", field(Edge)),
            im.sym("v2e", field(Vertex, V2EDim)),
            im.sym("scalar", float_type),
            im.sym("n", int_type),
            im.sym("out", out_type),
        ],
        declarations=[],
        body=[itir.SetAt(expr=expr, domain=domain, target=im.ref("out"))],
    )


def snapshot(node: itir.Node) -> list:
    """Everything `==` ignores."""
    return [
        (n, n.type, n.location, dict(vars(n.annex)))
        for n in node.pre_walk_values().if_isinstance(itir.Node)
    ]


def drop(testee: itir.Program, offset_provider_type: common.OffsetProviderType = {}) -> itir.Expr:
    result = drop_domains(testee, offset_provider_type=offset_provider_type)
    assert drop_domains(result, offset_provider_type=offset_provider_type) == result
    return result.body[0].expr


def test_map():
    testee = im.as_fieldop(increment, ik_domain)(im.as_fieldop(increment, ik_domain)("ik"))
    expected = im.as_fieldop(increment)(im.as_fieldop(increment)("ik"))

    assert drop(program(testee)) == expected


def test_map_with_referenced_domain():
    testee = im.let("d", ik_domain)(im.as_fieldop(increment, "d")("ik"))
    expected = im.let("d", ik_domain)(im.as_fieldop(increment)("ik"))

    assert drop(program(testee)) == expected


def test_shifted_map():
    # the dimension of the result follows from the shift
    stencil = im.lambda_("it")(im.deref(im.shift("V2E", 0)("it")))
    domain = im.domain(common.GridType.UNSTRUCTURED, {Vertex: (0, 9)})
    testee = im.as_fieldop(stencil, domain)("edge")

    actual = drop(program(testee, domain, field(Vertex)), {"V2E": V2E})
    assert actual == im.as_fieldop(stencil)("edge")


def test_scan_keeps_range_on_axis():
    domain = cartesian({IDim: (0, 5), KDim: (im.plus("n", 1), 9)})
    expected = im.as_fieldop(scan, cartesian({KDim: (im.plus("n", 1), 9)}))("ik")

    assert drop(program(im.as_fieldop(scan, domain)("ik"))) == expected


def test_scan_keeps_referenced_domain():
    testee = im.let("d", ik_domain)(im.as_fieldop(scan, "d")("ik"))

    assert drop(program(testee)) == testee


def test_scan_keeps_unrecoverable_dimension():
    expected = im.as_fieldop(scan, cartesian({IDim: INF, KDim: (3, 9)}))("k")

    assert drop(program(im.as_fieldop(scan, ik_domain)("k"))) == expected


@pytest.mark.parametrize("arg", ["i", "k", "scalar"])
def test_broadcast(arg):
    testee = im.as_fieldop("deref", ik_domain)(arg)

    assert drop(program(testee)) == im.broadcast(arg, [IDim, KDim])


def test_copy_is_no_broadcast():
    testee = im.as_fieldop("deref", ik_domain)("ik")

    assert drop(program(testee)) == im.as_fieldop("deref")("ik")


def test_copy_of_neighbor_list_is_no_broadcast():
    domain = im.domain(common.GridType.UNSTRUCTURED, {Vertex: (0, 9)})
    copied = im.as_fieldop("deref", domain)("v2e")
    first = im.lambda_("it")(im.list_get(0, im.deref("it")))
    testee = im.as_fieldop(first, domain)(copied)

    actual = drop(program(testee, domain, field(Vertex)), {"V2E": V2E})
    assert actual == im.as_fieldop(first)(im.as_fieldop("deref")("v2e"))


@pytest.mark.parametrize("arg", ["i", "scalar"])
def test_unrecoverable_dimension(arg):
    testee = im.as_fieldop(increment, ik_domain)(arg)
    expected = im.as_fieldop(increment, cartesian({IDim: INF, KDim: INF}))(arg)

    assert drop(program(testee)) == expected


def test_map_without_arguments():
    testee = im.as_fieldop(im.lambda_()(1.0), ik_domain)()
    expected = im.as_fieldop(im.lambda_()(1.0), cartesian({IDim: INF, KDim: INF}))()

    assert drop(program(testee)) == expected


def test_unread_argument_does_not_provide_dimension():
    stencil = im.lambda_("a", "b")(im.deref("a"))
    testee = im.as_fieldop(stencil, ik_domain)("i", "ik")
    expected = im.as_fieldop(stencil, cartesian({IDim: INF, KDim: INF}))("i", "ik")

    assert drop(program(testee)) == expected


def test_tuple_valued_map():
    stencil = im.lambda_("it")(im.make_tuple(im.deref("it"), im.deref("it")))
    recoverable = im.as_fieldop(stencil, ik_domain)("ik")
    unrecoverable = im.as_fieldop(stencil, ik_domain)("i")

    assert drop(program(im.tuple_get(0, recoverable))) == im.tuple_get(
        0, im.as_fieldop(stencil)("ik")
    )
    assert drop(program(im.tuple_get(0, unrecoverable))) == im.tuple_get(
        0, im.as_fieldop(stencil, cartesian({IDim: INF, KDim: INF}))("i")
    )


def test_statement_domain_and_region_are_kept():
    region = cartesian({KDim: (itir.InfinityLiteral.NEGATIVE, 4)})
    testee = im.concat_where(region, im.as_fieldop(increment, ik_domain)("ik"), "ik")
    expected = im.concat_where(region, im.as_fieldop(increment)("ik"), "ik")

    actual = drop_domains(program(testee), offset_provider_type={})
    assert actual == program(expected)


def test_metadata():
    location = eve.SourceLocation(filename="f", line=1, column=1)
    testee = im.let("x", im.as_fieldop(scan, ik_domain)("ik"))(im.as_fieldop(increment)("x"))
    inferred = infer_domain.infer_program(program(testee), offset_provider={})
    inferred.body[0].expr.args[0].location = location
    before = copy.deepcopy(snapshot(inferred))

    actual = drop_domains(inferred, offset_provider_type={})

    assert snapshot(inferred) == before
    assert [p.type for p in actual.params] == [p.type for p in inferred.params]
    for node in actual.body[0].pre_walk_values().if_isinstance(itir.Node):
        assert node.type is None or isinstance(node, itir.Literal)
        assert not hasattr(node.annex, "domain")
    assert actual.body[0].expr.args[0].location == location


@pytest.mark.parametrize(
    "expr",
    [
        im.as_fieldop(increment)(im.as_fieldop(increment)("ik")),
        im.as_fieldop(scan, cartesian({KDim: (2, 9)}))(im.as_fieldop(increment)("ik")),
        im.op_as_fieldop("plus")(im.broadcast("i", [IDim, KDim]), "ik"),
        im.as_fieldop(increment, cartesian({IDim: INF, KDim: INF}))("scalar"),
    ],
)
def test_inferring_again_restores_domains(expr):
    def infer(testee: itir.Program) -> itir.Program:
        return remove_broadcast.RemoveBroadcast.apply(
            infer_domain.infer_program(testee, offset_provider={})
        )

    inferred = infer(program(expr))
    dropped = drop_domains(inferred, offset_provider_type={})
    restored = infer(dropped)

    assert dropped == program(expr)
    assert restored == inferred
    assert type_inference.infer(restored, offset_provider_type={}).body[0].expr.type == field(
        IDim, KDim
    )
