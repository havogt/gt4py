# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.iterator.transforms.group_halo_exchanges import group_halo_exchanges


def _exchange(value: itir.Expr | str, id_: int, offset: str = "C2E") -> itir.Expr:
    return im.halo_exchange(value, [(offset,)], id_)


def _message(id_: int, *values: itir.Expr | str) -> tuple[str, itir.Expr]:
    return f"__halo_exchange_{id_}", _exchange(im.make_tuple(*values), id_)


def _element(id_: int, index: int) -> itir.Expr:
    return im.tuple_get(index, f"__halo_exchange_{id_}")


def _bound(value: itir.Expr | str, id_: int) -> itir.Expr:
    name = f"__halo_exchange_{id_}"
    return im.let(name, _exchange(value, id_))(name)


def _f(*args: itir.Expr | str) -> itir.Expr:
    params = [f"x{i}" for i in range(len(args))]
    return im.as_fieldop(im.lambda_(*params)(im.make_tuple(*map(im.deref, params))))(*args)


def _group(expr: itir.Expr) -> itir.Expr:
    return group_halo_exchanges(expr, uids=utils.IDGeneratorPool())


def test_nothing_to_group() -> None:
    for testee in (
        im.let("v", _f("a"))(_f("v")),
        im.let("v", _bound(_f("a"), 0))(_f(_bound(_f("v"), 1))),
        _f(_exchange("a", 0, "C2E"), _exchange("b", 1, "E2C")),
        im.if_("c", _f(_exchange("a", 0), _exchange("b", 1)), _exchange("b", 2)),
    ):
        assert _group(testee) is testee


def test_exchanges_are_ordered_by_level() -> None:
    testee = _f(_bound(_f(_bound("a", 0)), 1), _bound("b", 2), _bound(_f(_bound("c", 3)), 4))
    assert _group(testee) == im.let(*_message(0, "a", "b", "c"))(
        im.let(*_message(1, _f(_element(0, 0)), _f(_element(0, 2))))(
            _f(_element(1, 0), _element(0, 1), _element(1, 1))
        )
    )


def test_unread_argument_is_a_dependency() -> None:
    first_only = im.as_fieldop(im.lambda_("x", "y")(im.deref("x")))
    testee = _f(_bound(first_only("a", _bound("b", 0)), 1))
    assert _group(testee) is testee


def test_shadowed_names() -> None:
    testee = im.let("v", _f("a"))(
        _f(
            im.let("v", _f("v", 1))(im.let("v", _f("v", 2))(_exchange("v", 0))),
            im.let("a", _f("v", 3))(_exchange("a", 1)),
            "v",
            "a",
        )
    )
    assert _group(testee) == im.let("v", _f("a"))(
        im.let("__halo_let_0", _f("v", 1))(
            im.let("__halo_let_1", _f("__halo_let_0", 2))(
                im.let("__halo_let_2", _f("v", 3))(
                    im.let(*_message(0, "__halo_let_1", "__halo_let_2"))(
                        _f(_element(0, 0), _element(0, 1), "v", "a")
                    )
                )
            )
        )
    )


def test_alias_of_a_name_bound_in_a_branch() -> None:
    conditional = im.if_("c", im.let("v", _f("p"))(_f("v", "p")), "p")
    testee = im.let("p", "v")(_f(conditional, _exchange("p", 0), _exchange("b", 1)))
    assert _group(testee) == im.let("p", "v")(
        im.let(*_message(0, "p", "b"))(_f(conditional, _element(0, 0), _element(0, 1)))
    )


def test_branches_of_if_are_kept() -> None:
    conditional = im.if_("c", im.let("v", _f("v"))(_f(_bound("v", 1), _bound("w", 2))), "v")
    testee = im.let(("v", _f("a")), ("w", _f("b")))(
        _f(_bound("v", 0), im.let("z", conditional)(_f("z", _bound(_f("z"), 3))))
    )
    new_conditional = im.if_("c", im.let("v", _f("v"))(_f(_bound("v", 0), _bound("w", 1))), "v")
    assert _group(testee) == im.let("v", _f("a"))(
        im.let("w", _f("b"))(
            im.let("z", new_conditional)(
                im.let(*_message(2, "v", _f("z")))(_f(_element(2, 0), _f("z", _element(2, 1))))
            )
        )
    )


def test_scalar_bound_outside_is_replaced_in_domains_and_conditions() -> None:
    def condition(size: str) -> itir.Expr:
        return im.less(im.axis_literal(common.Dimension("Cell")), size)

    testee = im.let("n", im.plus("m", 1))(
        _f(im.let("n", im.plus("n", 2))(im.concat_where(condition("n"), _bound("a", 0), "b")))
    )
    testee = im.make_tuple(testee, _bound("b", 1))
    assert _group(testee) == im.let("n", im.plus("m", 1))(
        im.let("__halo_let_0", im.plus("n", 2))(
            im.let(*_message(0, "a", "b"))(
                im.make_tuple(
                    _f(im.concat_where(condition("__halo_let_0"), _element(0, 0), "b")),
                    _element(0, 1),
                )
            )
        )
    )
