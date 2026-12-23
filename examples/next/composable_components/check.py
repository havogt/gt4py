# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Check that `step` is a single GTIR program and gives the same fields as icon4py's program.

usage: check.py gtir|embedded|dace_cpu
"""

import importlib.util
import sys
import types
import typing

import numpy as np

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.iterator.transforms import pass_manager
from gt4py.next.program_processors.runners import dace
from gt4py.next.type_system import type_specifications as ts, type_translation


for _missing in ("serialbox", "netCDF4", "pymetis"):  # imported by icon4py's grid package, not used
    if importlib.util.find_spec(_missing) is None:
        sys.modules[_missing] = types.ModuleType(_missing)

import diffusion_turbulence as dt  # noqa: E402

from icon4py.model.atmosphere.diffusion.stencils import (  # noqa: E402
    apply_diffusion_to_prognostic_fields as icon4py_diffusion,
)
from icon4py.model.common import dimension as dims  # noqa: E402
from icon4py.model.common.grid import simple  # noqa: E402


grid = simple.simple_grid()
NLEV = grid.num_levels
EDGES, CELLS = grid.num_edges, grid.num_cells
SIZES = {
    dims.EdgeDim: EDGES,
    dims.CellDim: CELLS,
    dims.VertexDim: grid.num_vertices,
    dims.KDim: NLEV,
    dims.KHalfDim: NLEV + 1,
}
CONFIG = dict(
    apply_to_temperature=True,
    apply_zdiffusion_t=True,
    limited_area=True,
    smag_offset=0.05,
    diff_multfac_w=0.1,
    fac_bdydiff_v=0.2,
    nudgezone_diff=0.3,
    thresh_tdiff=-0.2,
    smallest_vpfloat=1e-300,
    rd_o_cvd=0.4,
    start_2nd_nudge_line_idx_e=6,
    nrdmax=3,
    nlev=NLEV,
)
# icon4py's names for the fields that the pure version calls the old state
OLD = {"vn": "vn_in", "w": "w_old", "theta_v": "theta_v_in"}
rng = np.random.default_rng(0)


def random_field(type_: ts.FieldType) -> gtx.Field:
    def size(dim):
        if dim in SIZES:
            return SIZES[dim]
        return next(
            c.ndarray.shape[1]
            for c in grid.connectivities.values()
            if common.is_neighbor_table(c) and c.domain.dims[1] == dim
        )

    shape = [size(d) for d in type_.dims]
    if type_.dtype.kind == ts.ScalarKind.INT32:
        # `zd_vertoffset`: the stencil reads the levels `k + offset` and `k + offset + 1`
        k = np.arange(NLEV)
        offset = np.clip(k + rng.integers(-2, 3, shape), 0, NLEV - 2) - k
        return gtx.as_field(type_.dims, offset.astype(np.int32))
    return gtx.as_field(type_.dims, rng.random(shape))


def random_input():
    """One random field per field parameter of icon4py's program."""
    definition = icon4py_diffusion.apply_diffusion_to_prognostic_fields.definition_stage.definition
    hints = typing.get_type_hints(definition)
    hints.pop("return")
    types_ = {name: type_translation.from_type_hint(hint) for name, hint in hints.items()}
    return {name: random_field(t) for name, t in types_.items() if isinstance(t, ts.FieldType)}


def zeros(cls):
    types_ = (type_translation.from_type_hint(h) for h in typing.get_type_hints(cls).values())
    return cls(*(gtx.as_field(t.dims, np.zeros([SIZES[d] for d in t.dims])) for t in types_))


def run_icon4py(fields, config, backend):
    out = {n: gtx.as_field(f.domain, f.asnumpy().copy()) for n, f in fields.items()}
    for name in ("vn", "w", "theta_v", "div_ic", "hdef_ic", "dwdx", "dwdy"):
        out[name] = gtx.as_field(out[name].domain, np.zeros(out[name].shape))
    ends = dict(vertical_start=0, vertical_end=NLEV)
    for zone in ("edge_", "cell_", "w_", "hgrad_w_"):
        ends[f"{zone}horizontal_start"] = 0
        ends[f"{zone}horizontal_end"] = EDGES if zone == "edge_" else CELLS
    icon4py_diffusion.apply_diffusion_to_prognostic_fields.with_backend(backend)(
        **out,
        **config._asdict(),
        **{k: gtx.int32(v) for k, v in ends.items()},
        compute_flow_deformation=True,
        compute_hgrad_w=True,
        offset_provider=grid.connectivities,
    )
    return out


def main(mode: str) -> None:
    if mode == "gtir":
        gtir = dt.step.gtir
        inlined = pass_manager.apply_fieldview_transforms(gtir, offset_provider=grid.connectivities)
        for name, ir in {"as lowered": gtir, "after inlining": inlined}.items():
            functions = [str(f.id) for f in ir.function_definitions]
            print(f"{name}: {len(ir.body)} statement(s), functions: {functions}")
            assert len(ir.body) == 1
        return

    backend = {"embedded": None, "dace_cpu": dace.run_dace_cpu}[mode]
    fields = random_input()
    config = dt.DiffusionConfig(
        **{k: gtx.int32(v) if type(v) is int else v for k, v in CONFIG.items()}
    )

    def fill(cls):
        return cls(*(fields[OLD.get(name, name)] for name in cls._fields))

    state, inp, smag, geometry, static = (
        fill(cls)
        for cls in (
            dt.PrognosticState,
            dt.DiffusionInput,
            dt.Smagorinsky,
            dt.Geometry,
            dt.DiffusionStatic,
        )
    )
    bounds = dt.Bounds(*(gtx.int32(i) for i in (0, EDGES, 0, CELLS, NLEV)))
    new_state, turbulence, turbulence_alone = (
        zeros(cls) for cls in (dt.PrognosticState, dt.TurbulenceInput, dt.TurbulenceInput)
    )
    dt.step.with_backend(backend).with_compilation_options(static_params=("config",))(
        *state, inp, smag, geometry, static, config, new_state, turbulence, bounds,
        offset_provider=grid.connectivities,
    )  # fmt: skip
    dt.turbulence_input_alone.with_backend(backend)(
        state, smag, geometry, turbulence_alone, bounds, offset_provider=grid.connectivities
    )
    reference = run_icon4py(fields, config, backend)

    for label, result in {
        "step": new_state,
        "step (turbulence input)": turbulence,
        "turbulence input alone": turbulence_alone,
    }.items():
        for name, field in result._asdict().items():
            assert field.asnumpy().any()
            np.testing.assert_allclose(field.asnumpy(), reference[name].asnumpy(), rtol=1e-13)
        print(f"{label}: {', '.join(result._fields)} equal to icon4py's program")


if __name__ == "__main__":
    main(sys.argv[1])
