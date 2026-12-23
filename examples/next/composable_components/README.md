# Composable components: diffusion and turbulence input

`diffusion_turbulence.py` has two components, each a pure field operator over structs. `_step` calls both, and the program `step`
is one GTIR program. The stencils are icon4py's own.

In icon4py today, the turbulence input is computed inside the diffusion operator. Here diffusion does not know about it.
The switches `compute_flow_deformation` and `compute_hgrad_w` and the pass-through inputs are gone.

`check.py` needs icon4py's `common` and `diffusion` packages on `PYTHONPATH`:

- `python check.py gtir`: `step` is a single statement, before and after inlining.
- `python check.py embedded` and `python check.py dace_cpu`: `step` and the turbulence input on its own give the same fields as icon4py's program, on random input.

Two gaps in gt4py show up:

- `as_offset` on a field read from a struct argument of the program fails with `NotImplementedError`. `_step_from_fields` works around it.
- gtfn does not compile when a struct argument holds a field with a neighbour dimension, such as `geofac_div`. dace works.
