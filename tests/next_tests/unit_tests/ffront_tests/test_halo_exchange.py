# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import NamedTuple

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import embedded, errors, neighbor_sum
from gt4py.next.errors.exceptions import EmbeddedExecutionError
from gt4py.next.experimental import halo_exchange
from gt4py.next.ffront.func_to_foast import FieldOperatorParser
from gt4py.next.iterator import ir as itir


Edge = gtx.Dimension("Edge")
Vertex = gtx.Dimension("Vertex")
E2C2VDim = gtx.Dimension("E2C2V", kind=gtx.DimensionKind.LOCAL)
V2EDim = gtx.Dimension("V2E", kind=gtx.DimensionKind.LOCAL)
E2C2V = gtx.FieldOffset("E2C2V", source=Vertex, target=(Edge, E2C2VDim))
V2E = gtx.FieldOffset("V2E", source=Edge, target=(Vertex, V2EDim))
EdgeField = gtx.Field[[Edge], gtx.float64]


class EdgePair(NamedTuple):
    a: EdgeField
    b: EdgeField


def test_halo_exchange_field_type_deduction():
    def testee(field: EdgeField):
        return halo_exchange(field, ((E2C2V, V2E),))

    parsed = FieldOperatorParser.apply_to_function(testee)

    assert parsed.body.stmts[0].value.type == parsed.params[0].type


def test_halo_exchange_tuple_type_deduction():
    def testee(field: tuple[EdgeField, tuple[EdgeField, EdgeField]]):
        return halo_exchange(field, ((E2C2V, V2E),))

    parsed = FieldOperatorParser.apply_to_function(testee)

    assert parsed.body.stmts[0].value.type == parsed.params[0].type


def test_halo_exchange_named_collection_type_deduction():
    def testee(field: EdgePair):
        return halo_exchange(field, ((E2C2V, V2E),))

    parsed = FieldOperatorParser.apply_to_function(testee)

    assert parsed.body.stmts[0].value.type == parsed.params[0].type


@pytest.mark.parametrize("extent", [(), ((),)])
def test_halo_exchange_empty_extent_type_deduction(extent):
    def testee(field: EdgeField):
        return halo_exchange(field, extent)

    with pytest.raises(errors.DSLError, match="non-empty tuple of non-empty tuples of offsets"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_non_nested_extent_type_deduction():
    def testee(field: EdgeField):
        return halo_exchange(field, (V2E,))

    with pytest.raises(errors.DSLError, match="non-empty tuple of non-empty tuples of offsets"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_non_offset_extent_type_deduction():
    def testee(field: EdgeField):
        return halo_exchange(field, ((V2E, 1),))

    with pytest.raises(errors.DSLError, match="non-empty tuple of non-empty tuples of offsets"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_non_tuple_extent_type_deduction():
    def testee(field: EdgeField):
        return halo_exchange(field, V2E)

    with pytest.raises(errors.DSLError, match="Invalid argument types"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_non_composable_chain_type_deduction():
    def testee(field: EdgeField):
        return halo_exchange(field, ((E2C2V, E2C2V),))

    with pytest.raises(errors.DSLError, match="is not composable"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_wrong_final_dimension_type_deduction():
    def testee(field: EdgeField):
        return halo_exchange(field, ((E2C2V,),))

    with pytest.raises(errors.DSLError, match="not a horizontal dimension"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_cartesian_offset_type_deduction():
    cartesian_dim = gtx.Dimension("I")
    cartesian_offset = gtx.FieldOffset("Ioff", source=cartesian_dim, target=(cartesian_dim,))

    def testee(field: gtx.Field[[cartesian_dim], gtx.float64]):
        return halo_exchange(field, ((cartesian_offset,),))

    with pytest.raises(errors.DSLError, match="Cartesian offsets are not supported"):
        FieldOperatorParser.apply_to_function(testee)


def test_halo_exchange_lowering():
    @gtx.field_operator(backend=None)
    def testee(field: EdgeField) -> EdgeField:
        return halo_exchange(field, ((E2C2V, V2E),))

    assert str(testee.__gt_gtir__().expr) == "halo_exchange(field, {{E2C2Vₒ, V2Eₒ}})"


def test_halo_exchange_tuple_lowering():
    @gtx.field_operator(backend=None)
    def testee(fields: tuple[EdgeField, EdgeField]) -> tuple[EdgeField, EdgeField]:
        return halo_exchange(fields, ((V2E,),))

    (exchange,) = [
        node
        for node in testee.__gt_gtir__().expr.pre_walk_values().if_isinstance(itir.FunCall)
        if node.fun == itir.SymRef(id="halo_exchange")
    ]
    assert str(exchange) == "halo_exchange(fields, {{V2Eₒ}})"


class RecordingExchange:
    def __init__(self):
        self.calls = []

    def __call__(self, fields, extent):
        self.calls.append((fields, extent))
        return tuple(
            gtx.as_field(
                field.domain,
                np.full(field.domain.shape, len(fields) * (len(self.calls) - 1) + i + 1),
            )
            for i, field in enumerate(fields)
        )


def _field(value):
    return gtx.as_field([Edge], np.full(3, value, dtype=np.float64))


@gtx.field_operator(backend=None)
def _exchange_field(field: EdgeField) -> EdgeField:
    return halo_exchange(field, ((E2C2V, V2E),))


@gtx.field_operator(backend=None)
def _exchange_tuple(
    fields: tuple[EdgeField, tuple[EdgeField, EdgeField]],
) -> tuple[EdgeField, tuple[EdgeField, EdgeField]]:
    return halo_exchange(fields, ((V2E,),))


@gtx.field_operator(backend=None)
def _exchange_named_collection(fields: EdgePair) -> EdgePair:
    return halo_exchange(fields, ((V2E,),))


def test_halo_exchange_embedded_field_uses_runtime_once():
    field, out = _field(10), _field(0)
    runtime = RecordingExchange()

    with embedded.context.update(halo_exchange=runtime):
        _exchange_field(field, offset_provider={}, out=out)

    assert len(runtime.calls) == 1
    fields, extent = runtime.calls[0]
    assert fields == (field,)
    assert extent == (("E2C2V", "V2E"),)
    np.testing.assert_array_equal(out.ndarray, [1, 1, 1])
    np.testing.assert_array_equal(field.ndarray, [10, 10, 10])


def test_halo_exchange_embedded_tuple_uses_runtime_once():
    fields = (_field(10), (_field(20), _field(30)))
    out = (_field(0), (_field(0), _field(0)))
    runtime = RecordingExchange()

    with embedded.context.update(halo_exchange=runtime):
        _exchange_tuple(fields, offset_provider={}, out=out)

    assert len(runtime.calls) == 1
    exchanged_fields, extent = runtime.calls[0]
    assert exchanged_fields == (fields[0], fields[1][0], fields[1][1])
    assert extent == (("V2E",),)
    for field, value in zip((out[0], *out[1]), (1, 2, 3), strict=True):
        np.testing.assert_array_equal(field.ndarray, np.full(3, value))


def test_halo_exchange_embedded_named_collection_uses_runtime_once():
    fields = EdgePair(_field(10), _field(20))
    out = EdgePair(_field(0), _field(0))
    runtime = RecordingExchange()

    with embedded.context.update(halo_exchange=runtime):
        _exchange_named_collection(fields, offset_provider={}, out=out)

    assert len(runtime.calls) == 1
    exchanged_fields, extent = runtime.calls[0]
    assert exchanged_fields == fields
    assert extent == (("V2E",),)
    np.testing.assert_array_equal(out.a.ndarray, [1, 1, 1])
    np.testing.assert_array_equal(out.b.ndarray, [2, 2, 2])


@gtx.field_operator(backend=None)
def _exchange_and_add_one(field: EdgeField) -> EdgeField:
    return halo_exchange(field, ((V2E,),)) + 1.0


@gtx.field_operator(backend=None)
def _nested_exchange(field: EdgeField) -> EdgeField:
    return _exchange_and_add_one(_exchange_and_add_one(field))


def test_halo_exchange_embedded_nested_operators_share_runtime():
    out = _field(0)
    runtime = RecordingExchange()

    with embedded.context.update(halo_exchange=runtime):
        _nested_exchange(_field(10), offset_provider={}, out=out)

    assert len(runtime.calls) == 2
    np.testing.assert_array_equal(out.ndarray, [3, 3, 3])


def test_halo_exchange_embedded_requires_runtime():
    with embedded.context.update(offset_provider={}):
        with pytest.raises(EmbeddedExecutionError, match="No halo exchange runtime"):
            _exchange_field(_field(10))


RingCell = gtx.Dimension("RingCell")
C2C1Dim = gtx.Dimension("C2C1", kind=gtx.DimensionKind.LOCAL)
C2C2Dim = gtx.Dimension("C2C2", kind=gtx.DimensionKind.LOCAL)
C2C1 = gtx.FieldOffset("C2C1", source=RingCell, target=(RingCell, C2C1Dim))
C2C2 = gtx.FieldOffset("C2C2", source=RingCell, target=(RingCell, C2C2Dim))
RingField = gtx.Field[[RingCell], gtx.float64]


@gtx.field_operator(backend=None)
def _first_ring_step(field: RingField) -> RingField:
    return neighbor_sum(field(C2C1), axis=C2C1Dim)


@gtx.field_operator(backend=None)
def _second_ring_step(field: RingField) -> RingField:
    return neighbor_sum(field(C2C2), axis=C2C2Dim)


class RingExchange:
    def __init__(self, rank, fields, owned, connectivities):
        self.rank = rank
        self.fields = fields
        self.owned = owned
        self.connectivities = connectivities
        self.calls = []

    def __call__(self, fields, extent):
        self.calls.append((fields, extent))
        assert len(fields) == 1 and fields[0] is self.fields[self.rank]
        results = []
        for field in fields:
            values = np.full(field.domain.shape, np.nan)
            values[self.owned[self.rank]] = field.ndarray[self.owned[self.rank]]
            extent_points = set()
            for chain in extent:
                points = np.asarray(self.owned[self.rank])
                for offset_name in chain:
                    points = self.connectivities[offset_name][points].reshape(-1)
                extent_points.update(points)
            for point in extent_points - set(self.owned[self.rank]):
                owner = point // len(self.owned[self.rank])
                values[point] = self.fields[owner].ndarray[point]
            results.append(gtx.as_field(field.domain, values))
        return tuple(results)


def _run_two_rank_ring(extent):
    size = 6
    owned = (np.arange(0, 3), np.arange(3, 6))
    indices = np.arange(size)
    provider = {
        "C2C1": gtx.as_connectivity(
            [RingCell, C2C1Dim], RingCell, ((indices - 1) % size).reshape(-1, 1)
        ),
        "C2C2": gtx.as_connectivity(
            [RingCell, C2C2Dim], RingCell, ((indices - 2) % size).reshape(-1, 1)
        ),
    }
    initial = tuple(gtx.as_field([RingCell], np.arange(size, dtype=np.float64)) for _ in owned)
    with embedded.context.update(offset_provider=provider):
        intermediates = tuple(_first_ring_step(field) for field in initial)

    runtimes = tuple(
        RingExchange(
            rank, intermediates, owned, {name: conn.ndarray for name, conn in provider.items()}
        )
        for rank in range(2)
    )
    exchanged_fields = []
    for rank, runtime in enumerate(runtimes):
        with embedded.context.update(halo_exchange=runtime):
            exchanged_fields.append(halo_exchange(intermediates[rank], extent))

    with embedded.context.update(offset_provider=provider):
        return tuple(_second_ring_step(field) for field in exchanged_fields), runtimes


@pytest.mark.parametrize(
    ("extent", "expected_nan"),
    [(((C2C2,),), ()), (((C2C1,),), (0, 3))],
    ids=("matching", "too-short"),
)
def test_halo_exchange_two_rank_ring(extent, expected_nan):
    result, runtimes = _run_two_rank_ring(extent)
    expected = np.roll(np.arange(6, dtype=np.float64), 3)
    owned = (np.arange(0, 3), np.arange(3, 6))

    for rank, field in enumerate(result):
        finite_points = [index for index in owned[rank] if index not in expected_nan]
        np.testing.assert_allclose(field.ndarray[finite_points], expected[finite_points])
    for index in expected_nan:
        assert np.isnan(result[index // 3].ndarray[index])
    assert all(len(runtime.calls) == 1 for runtime in runtimes)
