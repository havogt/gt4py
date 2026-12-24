# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import copy
from typing import Any

from gt4py.next.iterator import ir as itir


def metadata(node: itir.Node) -> list[tuple[Any, ...]]:
    """Copy what `==` on the IR ignores."""
    return [
        (
            id(child),
            copy.deepcopy(child.type),
            child.location,
            copy.deepcopy(getattr(getattr(child, "__node_annex__", None), "domain", None)),
        )
        for child in node.pre_walk_values()
        if isinstance(child, itir.Node)
    ]
