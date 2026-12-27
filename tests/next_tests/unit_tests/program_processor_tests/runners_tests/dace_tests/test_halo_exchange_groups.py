# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Run programs that exchange several fields in one message on simulated ranks."""

from collections.abc import Callable

import numpy as np
import pytest

dace = pytest.importorskip("dace")

from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im

from next_tests.unit_tests.program_processor_tests.runners_tests.dace_tests import (
    test_halo_exchange as simulation,
)
from next_tests.unit_tests.program_processor_tests.runners_tests.dace_tests.test_halo_exchange import (
    INFINITY,
    NUM_LEVELS,
    NUM_OWNED,
    NUM_RANKS,
    UNSTRUCTURED,
    K,
    _add,
    _below_limit,
    _cells,
    _edges,
    _exchange_of_type,
    _on_rank_0,
    _sum_of_types_reference,
    _to_cells,
    _to_edges,
    _tuple_on_edges,
    _tuple_reference,
    _within_levels,
    _within_levels_reference,
    float32,
    float64,
    int32,
)


def _two_levels() -> itir.Expr:
    def step(expr: itir.Expr | str) -> itir.Expr:
        return im.let(("u", _to_edges(expr, 1.0)), ("v", _to_edges(expr, 2.0)))(
            im.op_as_fieldop("multiplies")(_to_cells("u"), _to_cells("v"))
        )

    return step(step("b"))


def _two_levels_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    def step(cells: np.ndarray) -> np.ndarray:
        u, v = _edges(cells) + 1.0, _edges(cells) + 2.0
        return _cells(u) * _cells(v)

    return step(step(b))


def _on_no_level(expr: itir.Expr) -> itir.Expr:
    return im.concat_where(im.domain(UNSTRUCTURED, {K: (NUM_LEVELS, INFINITY)}), expr, "b")


Reference = Callable[[np.ndarray, np.ndarray], np.ndarray]
#: The dtype and the number of levels of the fields in a message.
Fields = list[tuple[dace.dtypes.typeclass, int]]

EXCHANGE_OF_B = [(dace.float64, 4)]

#: name -> expression, value of `limit` on each rank, fields of the messages, reference
PROGRAMS: dict[str, tuple[itir.Expr, list[int], list[Fields], Reference]] = {
    "two_levels": (
        _two_levels(),
        [0, 0],
        [EXCHANGE_OF_B, [(dace.float64, 4)] * 2] * 2,
        _two_levels_reference,
    ),
    "one_field_unread_on_one_rank": (
        _add(_below_limit(_to_cells(_to_edges("b", 1.0)), "b"), _to_cells(_to_edges("b", 2.0))),
        [NUM_OWNED, 0],
        [EXCHANGE_OF_B, [(dace.float64, 4)] * 2],
        lambda a, b: _on_rank_0(_cells(_edges(b) + 1.0), b) + _cells(_edges(b) + 2.0),
    ),
    "each_field_unread_on_another_rank": (
        _below_limit(_to_cells(_to_edges("b", 1.0)), _to_cells(_to_edges("b", 2.0))),
        [NUM_OWNED, 0],
        [EXCHANGE_OF_B, [(dace.float64, 4)] * 2],
        lambda a, b: _on_rank_0(_cells(_edges(b) + 1.0), _cells(_edges(b) + 2.0)),
    ),
    "different_types": (
        _add(
            _exchange_of_type(float32), _add(_exchange_of_type(int32), _exchange_of_type(float64))
        ),
        [0, 0],
        [EXCHANGE_OF_B, [(dace.float32, 4), (dace.int32, 4), (dace.float64, 4)]],
        lambda a, b: sum(
            _sum_of_types_reference(b, dtype) for dtype in (np.float32, np.int32, np.float64)
        ),
    ),
    "different_levels": (
        _add(
            _within_levels(_to_cells(_to_edges("b", 1.0)), "b"),
            _add(
                _on_no_level(_to_cells(_to_edges("b", 2.0))),
                _below_limit(_to_cells(_to_edges("b", 3.0)), "b"),
            ),
        ),
        [NUM_OWNED, 0],
        [EXCHANGE_OF_B, [(dace.float64, 2), (dace.float64, 0), (dace.float64, 4)]],
        lambda a, b: (
            _within_levels_reference(_cells(_edges(b) + 1.0), b)
            + b
            + _on_rank_0(_cells(_edges(b) + 3.0), b)
        ),
    ),
    "tuple_and_field": (
        im.let("t", _tuple_on_edges("b"))(
            _add(
                _to_cells(_to_edges("b", 3.0)),
                _add(
                    _to_cells(im.tuple_get(0, "t")),
                    _add(_to_cells(im.tuple_get(1, "t")), _to_cells(im.tuple_get(1, "t"))),
                ),
            )
        ),
        [0, 0],
        [EXCHANGE_OF_B, [(dace.float64, 4)] * 3],
        lambda a, b: _cells(_edges(b) + 3.0) + _tuple_reference(a, b),
    ),
}


def _messages(sdfg: dace.SDFG) -> list[tuple[list, list, Fields]]:
    """Return extent, dimensions and fields of each message in the order of the ids."""
    result = []
    for _, (node, state) in sorted(simulation._exchange_nodes(sdfg).items()):
        fields = [
            (state.sdfg.arrays[out.data.data].dtype, int(out.data.subset.size()[1]))
            for _, out in node.field_edges(state)
        ]
        result.append((node.extent, node.dims, fields))
    return result


@pytest.mark.parametrize("auto_optimize", [False, True])
@pytest.mark.parametrize("name", PROGRAMS)
def test_run_on_simulated_ranks(name: str, auto_optimize: bool, tmp_path) -> None:
    expr, limits, expected_fields, reference = PROGRAMS[name]
    sdfgs = [
        simulation._translate(expr, limit, rank, auto_optimize=auto_optimize)
        for rank, limit in enumerate(limits)
    ]
    messages = [_messages(sdfg) for sdfg in sdfgs]
    assert messages[0] == messages[1]
    assert [fields for *_, fields in messages[0]] == expected_fields

    a, b, out, ids = simulation._run_on_ranks(sdfgs, limits, True, tmp_path)
    assert ids == [list(range(len(expected_fields)))] * NUM_RANKS
    np.testing.assert_allclose(out[:, 1:], reference(a, b)[:, 1:])
    assert np.isnan(out[:, 0]).all()
