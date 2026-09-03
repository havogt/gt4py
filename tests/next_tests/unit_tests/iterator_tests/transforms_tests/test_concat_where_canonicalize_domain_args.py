# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from gt4py.next import common
import pytest
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms import (
    concat_where,
    inline_lambdas,
)
from gt4py.next.iterator.transforms.concat_where.canonicalize_domain_argument import (
    CanonicalizeDomainArgument,
)
from gt4py.next.type_system import type_specifications as ts

int_type = ts.ScalarType(kind=ts.ScalarKind.INT32)
IDim = common.Dimension(value="IDim", kind=common.DimensionKind.HORIZONTAL)
JDim = common.Dimension(value="JDim", kind=common.DimensionKind.HORIZONTAL)
KDim = common.Dimension(value="KDim", kind=common.DimensionKind.VERTICAL)
field_type = ts.FieldType(dims=[IDim], dtype=int_type)

NEG = itir.InfinityLiteral.NEGATIVE
POS = itir.InfinityLiteral.POSITIVE
CARTESIAN = common.GridType.CARTESIAN

Transformation = CanonicalizeDomainArgument.Transformation


def dom(dim, start, stop):
    return im.domain(CARTESIAN, {dim: (start, stop)})


def cases():
    return [
        # testee, expected
        (
            im.concat_where(im.and_("cond1", "cond2"), "a", "b"),
            im.concat_where("cond1", im.concat_where("cond2", "a", "b"), "b"),
        ),
        (
            im.concat_where(im.or_("cond1", "cond2"), "a", "b"),
            im.concat_where("cond1", "a", im.concat_where("cond2", "a", "b")),
        ),
        (
            im.concat_where(dom(IDim, 0, 1), "a", "b"),
            im.concat_where(
                dom(IDim, NEG, 0),
                "b",
                im.concat_where(dom(IDim, NEG, 1), "a", "b"),
            ),
        ),
        (  # C2: unbounded below orientation
            im.concat_where(dom(IDim, 0, POS), "a", "b"),
            im.concat_where(dom(IDim, NEG, 0), "b", "a"),
        ),
        (  # C2 with a symbolic bound
            im.concat_where(dom(IDim, "s", POS), "a", "b"),
            im.concat_where(dom(IDim, NEG, "s"), "b", "a"),
        ),
        (  # not transformed, already canonical
            im.concat_where(dom(IDim, NEG, 0), "a", "b"),
            im.concat_where(dom(IDim, NEG, 0), "a", "b"),
        ),
        (  # symbolic bounds: the split happens, the operand sort does not
            im.concat_where(dom(IDim, "s", "t"), "a", "b"),
            im.concat_where(
                dom(IDim, NEG, "s"), "b", im.concat_where(dom(IDim, NEG, "t"), "a", "b")
            ),
        ),
        (  # C0: the unsorted conjunction gives the same chain as the sorted one, and the
            # chain is ascending and right-nested because the key is the bound each range has
            # *after* `UNBOUNDED_BELOW`
            im.concat_where(im.and_(dom(IDim, 3, POS), dom(IDim, NEG, 5)), "a", "b"),
            im.concat_where(dom(IDim, NEG, 3), "b", im.concat_where(dom(IDim, NEG, 5), "a", "b")),
        ),
        (
            im.concat_where(im.and_(dom(IDim, NEG, 5), dom(IDim, 3, POS)), "a", "b"),
            im.concat_where(dom(IDim, NEG, 3), "b", im.concat_where(dom(IDim, NEG, 5), "a", "b")),
        ),
        (  # C0 across dimensions: horizontal before vertical, then by name
            im.concat_where(
                im.or_(dom(KDim, NEG, 2), im.or_(dom(JDim, NEG, 5), dom(IDim, NEG, 7))), "a", "b"
            ),
            im.concat_where(
                dom(IDim, NEG, 7),
                "a",
                im.concat_where(
                    dom(JDim, NEG, 5), "a", im.concat_where(dom(KDim, NEG, 2), "a", "b")
                ),
            ),
        ),
        (  # N1 prune, containment in the true branch
            im.concat_where(dom(IDim, NEG, 3), im.concat_where(dom(IDim, NEG, 5), "a", "b"), "c"),
            im.concat_where(dom(IDim, NEG, 3), "a", "c"),
        ),
        (  # N1 prune, containment in the false branch
            im.concat_where(dom(IDim, NEG, 5), "a", im.concat_where(dom(IDim, NEG, 3), "b", "c")),
            im.concat_where(dom(IDim, NEG, 5), "a", "c"),
        ),
        (  # not pruned, different dimensions
            im.concat_where(dom(IDim, NEG, 3), im.concat_where(dom(JDim, NEG, 5), "a", "b"), "c"),
            im.concat_where(dom(IDim, NEG, 3), im.concat_where(dom(JDim, NEG, 5), "a", "b"), "c"),
        ),
        (  # not pruned, undecidable bounds
            im.concat_where(
                dom(IDim, NEG, "s"), im.concat_where(dom(IDim, NEG, "t"), "a", "b"), "c"
            ),
            im.concat_where(
                dom(IDim, NEG, "s"), im.concat_where(dom(IDim, NEG, "t"), "a", "b"), "c"
            ),
        ),
    ]


@pytest.mark.parametrize("testee, expected", cases())
def test_nested_concat_where(testee, expected):
    actual = concat_where.canonicalize_domain_argument(testee)
    actual = inline_lambdas.InlineLambdas.apply(actual, opcount_preserving=True)

    assert actual == expected


def test_unbounded_below_alone():
    testee = im.concat_where(dom(IDim, 1, POS), "a", "b")
    expected = im.concat_where(dom(IDim, NEG, 1), "b", "a")

    assert CanonicalizeDomainArgument.apply(testee, Transformation.UNBOUNDED_BELOW) == expected
    assert CanonicalizeDomainArgument.apply(testee, Transformation.SPLIT_AND) == testee


def test_unbounded_below_is_a_fixed_point_on_the_full_space():
    testee = im.concat_where(dom(IDim, NEG, POS), "a", "b")

    assert CanonicalizeDomainArgument.apply(testee, Transformation.UNBOUNDED_BELOW) == testee


def test_sort_domain_operands_alone():
    testee = im.concat_where(im.and_(dom(IDim, NEG, 5), dom(IDim, 3, POS)), "a", "b")
    expected = im.concat_where(im.and_(dom(IDim, 3, POS), dom(IDim, NEG, 5)), "a", "b")

    assert CanonicalizeDomainArgument.apply(testee, Transformation.SORT_DOMAIN_OPERANDS) == expected


def test_sort_domain_operands_flattens_and_reassociates():
    testee = im.and_(im.and_(dom(IDim, NEG, 5), dom(JDim, NEG, 2)), dom(IDim, NEG, 3))
    expected = im.and_(dom(IDim, NEG, 3), im.and_(dom(IDim, NEG, 5), dom(JDim, NEG, 2)))

    assert CanonicalizeDomainArgument.apply(testee, Transformation.SORT_DOMAIN_OPERANDS) == expected


def test_sort_domain_operands_leaves_non_domain_operands():
    testee = im.and_("cond1", dom(IDim, NEG, 5))

    assert CanonicalizeDomainArgument.apply(testee, Transformation.SORT_DOMAIN_OPERANDS) == testee


def test_prune_contained_nest_disjoint():
    # only reachable with `UNBOUNDED_BELOW` disabled: two ranges that are both unbounded below
    # are never disjoint
    testee = im.concat_where(dom(IDim, NEG, 3), im.concat_where(dom(IDim, 5, POS), "a", "b"), "c")
    expected = im.concat_where(dom(IDim, NEG, 3), "b", "c")

    assert CanonicalizeDomainArgument.apply(testee, Transformation.PRUNE_CONTAINED_NEST) == expected
