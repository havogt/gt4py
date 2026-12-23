# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Two components, diffusion and the turbulence input, composed into one gt4py program.

The stencils called here (`_apply_diffusion_to_vn`, ...) are icon4py's own.
"""

from typing import NamedTuple

import gt4py.next as gtx
from gt4py.next.experimental import concat_where

from icon4py.model.atmosphere.diffusion.stencils.apply_diffusion_to_prognostic_fields import (
    _limit_smag_coefficients,
)
from icon4py.model.atmosphere.diffusion.stencils.apply_diffusion_to_theta_and_exner import (
    _apply_diffusion_to_theta_and_exner,
)
from icon4py.model.atmosphere.diffusion.stencils.apply_diffusion_to_vn import _apply_diffusion_to_vn
from icon4py.model.atmosphere.diffusion.stencils.apply_diffusion_to_w import _apply_diffusion_to_w
from icon4py.model.atmosphere.diffusion.stencils.calculate_enhanced_diffusion_coefficients_for_grid_point_cold_pools import (
    _calculate_enhanced_diffusion_coefficients_for_grid_point_cold_pools,
)
from icon4py.model.atmosphere.diffusion.stencils.compute_diagnostic_quantities_for_turbulence import (
    _flow_deformation,
)
from icon4py.model.common import dimension as dims, field_type_aliases as fa
from icon4py.model.common.math.differential_operators import (
    cell_horizontal_gradients_by_green_gauss_method_on_half_levels,
)
from icon4py.model.common.type_alias import vpfloat, wpfloat


# ---------------------------------------------------------------- shared by the components


class PrognosticState(NamedTuple):
    vn: fa.EdgeKField[wpfloat]
    w: fa.CellKHalfField[wpfloat]
    theta_v: fa.CellKField[wpfloat]
    exner: fa.CellKField[wpfloat]


class Smagorinsky(NamedTuple):
    kh_smag: fa.EdgeKField[vpfloat]
    diff_multfac_smag: fa.KField[vpfloat]


class Geometry(NamedTuple):
    area: fa.CellField[wpfloat]
    area_edge: fa.EdgeField[wpfloat]
    inv_primal_edge_length: fa.EdgeField[wpfloat]
    inv_dual_edge_length: fa.EdgeField[wpfloat]
    inv_vert_vert_length: fa.EdgeField[wpfloat]
    primal_normal_vert_x: gtx.Field[gtx.Dims[dims.EdgeDim, dims.E2C2VDim], wpfloat]
    primal_normal_vert_y: gtx.Field[gtx.Dims[dims.EdgeDim, dims.E2C2VDim], wpfloat]
    e_bln_c_s: gtx.Field[gtx.Dims[dims.CellDim, dims.C2EDim], wpfloat]
    geofac_div: gtx.Field[gtx.Dims[dims.CellDim, dims.C2EDim], wpfloat]
    geofac_n2s: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CODim], wpfloat]
    geofac_grg_x: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CODim], wpfloat]
    geofac_grg_y: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CODim], wpfloat]
    wgtfac_c: fa.CellKHalfField[vpfloat]


# ---------------------------------------------------------------- component 1: diffusion


class DiffusionStatic(NamedTuple):
    smag_limit: fa.KField[vpfloat]
    diff_multfac_vn: fa.KField[wpfloat]
    diff_multfac_n2w: fa.KHalfField[wpfloat]
    nudgecoeff_e: fa.EdgeField[wpfloat]
    theta_ref_mc: fa.CellKField[vpfloat]
    zd_vertoffset: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CDim, dims.KDim], gtx.int32]
    zd_diffcoef: fa.CellKField[wpfloat]
    vcoef: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CDim, dims.KDim], wpfloat]
    geofac_n2s_c: fa.CellField[wpfloat]
    geofac_n2s_nbh: gtx.Field[gtx.Dims[dims.CellDim, dims.C2E2CDim], wpfloat]


class DiffusionConfig(NamedTuple):
    apply_to_temperature: bool
    apply_zdiffusion_t: bool
    limited_area: bool
    smag_offset: vpfloat
    diff_multfac_w: wpfloat
    fac_bdydiff_v: wpfloat
    nudgezone_diff: vpfloat
    thresh_tdiff: wpfloat
    smallest_vpfloat: vpfloat
    rd_o_cvd: vpfloat
    start_2nd_nudge_line_idx_e: gtx.int32
    nrdmax: gtx.int32
    nlev: gtx.int32


class DiffusionInput(NamedTuple):
    u_vert: fa.VertexKField[vpfloat]
    v_vert: fa.VertexKField[vpfloat]
    z_nabla2_e: fa.EdgeKField[wpfloat]


@gtx.field_operator
def _diffusion(
    state: PrognosticState,
    inp: DiffusionInput,
    smag: Smagorinsky,
    geometry: Geometry,
    static: DiffusionStatic,
    config: DiffusionConfig,
) -> PrognosticState:
    kh_smag = _limit_smag_coefficients(smag.kh_smag, static.smag_limit, config.smag_offset)
    vn = _apply_diffusion_to_vn(
        u_vert=inp.u_vert,
        v_vert=inp.v_vert,
        primal_normal_vert_x=geometry.primal_normal_vert_x,
        primal_normal_vert_y=geometry.primal_normal_vert_y,
        z_nabla2_e=inp.z_nabla2_e,
        inv_vert_vert_length=geometry.inv_vert_vert_length,
        inv_primal_edge_length=geometry.inv_primal_edge_length,
        area_edge=geometry.area_edge,
        kh_smag_e=kh_smag,
        diff_multfac_vn=static.diff_multfac_vn,
        nudgecoeff_e=static.nudgecoeff_e,
        vn=state.vn,
        nudgezone_diff=config.nudgezone_diff,
        fac_bdydiff_v=config.fac_bdydiff_v,
        start_2nd_nudge_line_idx_e=config.start_2nd_nudge_line_idx_e,
        limited_area=config.limited_area,
    )
    w = _apply_diffusion_to_w(
        area=geometry.area,
        geofac_n2s=geometry.geofac_n2s,
        w_old=state.w,
        diff_multfac_w=config.diff_multfac_w,
        diff_multfac_n2w=static.diff_multfac_n2w,
        nrdmax=config.nrdmax,
    )
    kh_smag_cold_pools = concat_where(
        dims.KDim >= config.nlev - 2,
        _calculate_enhanced_diffusion_coefficients_for_grid_point_cold_pools(
            theta_v=state.theta_v,
            theta_ref_mc=static.theta_ref_mc,
            thresh_tdiff=config.thresh_tdiff,
            smallest_vpfloat=config.smallest_vpfloat,
            kh_smag_e=kh_smag,
        ),
        kh_smag,
    )
    theta_v, exner = (
        _apply_diffusion_to_theta_and_exner(
            kh_smag_e=kh_smag_cold_pools,
            inv_dual_edge_length=geometry.inv_dual_edge_length,
            theta_v=state.theta_v,
            geofac_div=geometry.geofac_div,
            zd_vertoffset=static.zd_vertoffset,
            zd_diffcoef=static.zd_diffcoef,
            geofac_n2s_c=static.geofac_n2s_c,
            geofac_n2s_nbh=static.geofac_n2s_nbh,
            vcoef=static.vcoef,
            area=geometry.area,
            exner=state.exner,
            rd_o_cvd=config.rd_o_cvd,
            apply_zdiffusion_t=config.apply_zdiffusion_t,
        )
        if config.apply_to_temperature
        else (state.theta_v, state.exner)
    )
    return PrognosticState(vn=vn, w=w, theta_v=theta_v, exner=exner)


# ---------------------------------------------------------------- component 2: turbulence input


class TurbulenceInput(NamedTuple):
    div_ic: fa.CellKHalfField[vpfloat]
    hdef_ic: fa.CellKHalfField[vpfloat]
    dwdx: fa.CellKHalfField[vpfloat]
    dwdy: fa.CellKHalfField[vpfloat]


@gtx.field_operator
def _turbulence_input(
    state: PrognosticState, smag: Smagorinsky, geometry: Geometry
) -> TurbulenceInput:
    div_ic, hdef_ic = _flow_deformation(
        smag.kh_smag,
        state.vn,
        geometry.e_bln_c_s,
        geometry.geofac_div,
        smag.diff_multfac_smag,
        geometry.wgtfac_c,
    )
    dwdx, dwdy = cell_horizontal_gradients_by_green_gauss_method_on_half_levels(
        state.w, geometry.geofac_grg_x, geometry.geofac_grg_y
    )
    return TurbulenceInput(div_ic=div_ic, hdef_ic=hdef_ic, dwdx=dwdx, dwdy=dwdy)


# ---------------------------------------------------------------- the composition


@gtx.field_operator
def _step(
    state: PrognosticState,
    inp: DiffusionInput,
    smag: Smagorinsky,
    geometry: Geometry,
    static: DiffusionStatic,
    config: DiffusionConfig,
) -> tuple[PrognosticState, TurbulenceInput]:
    # The turbulence input is defined on the state before diffusion.
    turbulence_input = _turbulence_input(state, smag, geometry)
    return _diffusion(state, inp, smag, geometry, static, config), turbulence_input


# ---------------------------------------------------------------- programs: where to write


class Bounds(NamedTuple):
    edge_start: gtx.int32
    edge_end: gtx.int32
    cell_start: gtx.int32
    cell_end: gtx.int32
    nlev: gtx.int32


# WORKAROUND: gt4py fails with a `NotImplementedError` when `as_offset` shifts a field that is
# read from a struct argument of the program (here `theta_v`), so the struct is built in here.
@gtx.field_operator
def _step_from_fields(
    vn: fa.EdgeKField[wpfloat],
    w: fa.CellKHalfField[wpfloat],
    theta_v: fa.CellKField[wpfloat],
    exner: fa.CellKField[wpfloat],
    inp: DiffusionInput,
    smag: Smagorinsky,
    geometry: Geometry,
    static: DiffusionStatic,
    config: DiffusionConfig,
) -> tuple[PrognosticState, TurbulenceInput]:
    state = PrognosticState(vn=vn, w=w, theta_v=theta_v, exner=exner)
    return _step(state, inp, smag, geometry, static, config)


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def step(
    vn: fa.EdgeKField[wpfloat],
    w: fa.CellKHalfField[wpfloat],
    theta_v: fa.CellKField[wpfloat],
    exner: fa.CellKField[wpfloat],
    inp: DiffusionInput,
    smag: Smagorinsky,
    geometry: Geometry,
    static: DiffusionStatic,
    config: DiffusionConfig,
    new_state: PrognosticState,
    turbulence_input: TurbulenceInput,
    b: Bounds,
) -> None:
    _step_from_fields(
        vn,
        w,
        theta_v,
        exner,
        inp,
        smag,
        geometry,
        static,
        config,
        out=(new_state, turbulence_input),
        domain=(
            (
                {dims.EdgeDim: (b.edge_start, b.edge_end), dims.KDim: (0, b.nlev)},
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (0, b.nlev)},
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KDim: (0, b.nlev)},
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KDim: (0, b.nlev)},
            ),
            (
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
                {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
            ),
        ),
    )


@gtx.program(grid_type=gtx.GridType.UNSTRUCTURED)
def turbulence_input_alone(
    state: PrognosticState,
    smag: Smagorinsky,
    geometry: Geometry,
    turbulence_input: TurbulenceInput,
    b: Bounds,
) -> None:
    _turbulence_input(
        state,
        smag,
        geometry,
        out=turbulence_input,
        domain=(
            {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
            {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
            {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
            {dims.CellDim: (b.cell_start, b.cell_end), dims.KHalfDim: (1, b.nlev)},
        ),
    )
