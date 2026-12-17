# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from gt4py.next import common, utils
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.transforms.collapse_tuple import CollapseTuple
from gt4py.next.iterator.transforms.simplify import Simplify


def dead_code_elimination(
    program: itir.Program,
    *,
    uids: utils.IDGeneratorPool,
    offset_provider_type: common.OffsetProviderType,
) -> itir.Program:
    """
    Perform dead code elimination on a program by simplifying or removing
    unused or unreachable code constructs.

    This transformation is a composition of Simplify and CollapseTuple, repeated until the
    program does not change anymore.

    Example:
    ```
    let val = {inp1, inp2}[0]
      if_ True then
        val
      else
        inp3
    end
    ```
    is transformed into
    ```
    inp1
    ```

    Note: `concat_where.expand_tuple_args` is required to be executed before, in order to eliminate
    dead-code in cases like:
    ```
    let tmp = concat_where(cond, {a, b, c}, {d, e, f})
      non_trivial_expr(tmp[0], tmp[2])
    end
    ```
    That `tmp` is referenced twice in this example is important as otherwise function inlining
    and `tuple_get` propagation would also remove the tuple. Additionally, `non_trivial_expr`,
    must be a non-trivial expression as otherwise cps tuple inlining would also resolve this case.
    """
    program = Simplify.apply(program)
    for _ in range(10):
        # get rid of tuple elements that are never accessed
        # `{a, b}[0]` -> `a`
        new_program: itir.Program = CollapseTuple.apply(  # type: ignore[assignment]  # always an itir.Program
            program,
            # `Simplify` also removes the left-overs of `LETIFY_MAKE_TUPLE_ELEMENTS`
            remove_letified_make_tuple_elements=False,
            enabled_transformations=~CollapseTuple.Transformation.PROPAGATE_TO_IF_ON_TUPLES,
            uids=uids,
            offset_provider_type=offset_provider_type,
        )
        new_program = Simplify.apply(new_program)
        if new_program == program:
            return new_program
        program = new_program
    raise RuntimeError("Dead code elimination did not converge.")
