# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Protocol

from gt4py.next import common


class HaloExchange(Protocol):
    def __call__(
        self, fields: tuple[common.Field, ...], extent: tuple[tuple[str, ...], ...]
    ) -> tuple[common.Field, ...]: ...
