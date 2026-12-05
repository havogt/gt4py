---
tags: []
---

# Call Plans: Replaying the Argument Vector of Repeated Program Calls

- **Status**: valid
- **Authors**: Hannes Vogt (@havogt)
- **Created**: 2026-12-05
- **Updated**: 2026-12-05

In the context of applications that call the same compiled programs with the same fields many
times (a model time loop), facing a host cost per call that, for small domains, is larger than
the GPU work, we decided to cache per program the ready argument vector of each call signature and
call the compiled program through it directly. This removes argument inspection, conversion and
dispatch from repeated calls. It is opt-in and limited to the dace backend.

## Context

A program call that hits the compiled-program cache still converts every argument: field buffer
info (DLPack), strides and domain ranges as symbols, connectivities, scalars. It also hashes the
offset provider for the lookup and runs the instrumentation hooks. In ICON (the blueline
integration, 4 GH200 ranks, about 12k cells per GPU) this is about 100 us per program call, against
about 30 us for the compiled call itself.

The arguments of such calls rarely change between steps. The same field objects, or new wrappers
around the same buffers, are passed every time, and only some scalars (a time step, a factor)
change.

## Decision

`ProgramCallPlans` (in `gt4py.next.otf.call_plan`) belongs to the compiled-program pool of a
`Program`. It maps a key of the call to a replay function that the backend builds from the argument
vector of the call that created the plan.

- **Key.** A number for the call signature (positional count and keyword names), then the offset
  provider's names and the identities of its values, then the identities of the buffer and domain
  of every n-d field, including fields in tuples. Static scalars are keyed by value. Non-static
  scalars and 0-d fields are keyed by type, and a Python `int` also by whether it fits int32. A
  value of another type is therefore a miss, so the normal path validates it.
- **Patches.** Non-static scalars and 0-d fields are re-converted on every replay. Everything else
  is taken from the argument vector unchanged.
- **Identity, not equality.** Keying on the buffer object, not the field object, makes a new
  wrapper around the same buffer a hit. Keying on the offset provider's entries, not the mapping,
  makes a mapping updated in place a miss.
- **Lifetime.** A plan holds weak references to the buffers, domains and connectivities its key is
  made of, and is evicted when one of them dies, so an identity is never reused while its plan
  exists. Objects that can't be weakly referenced are held strongly.
- **Limits.** At most `CALL_PLANS_MAX` plans per program, evicted LRU. After `4 * CALL_PLANS_MAX`
  misses without a hit, plans are disabled for the program, so argument patterns that never repeat
  cost nothing.
- **Bypass.** Plans are not used while metrics are collected, or while program-call or
  compiled-program-call hooks are registered, since a replay would skip them.
- **Scope.** The dace backend implements `make_replay`. Programs with argument descriptors other
  than static arguments and field domains, generic programs, and programs with named-collection
  arguments get no plans.
- **Opt-in.** `GT4PY_CALL_PLANS=1` (`config.CALL_PLANS`), `GT4PY_CALL_PLANS_MAX` (default 8).

## Consequences

- A repeated call costs the key (a few microseconds), one dict lookup, the scalar conversions and
  the compiled call. In ICON, `solve_nh_run` gets 18 % faster and `diffusion_run` 19 %.
- A field whose buffer is swapped in place (`_set_buffer`, used for immutable array libraries) drops
  its plans, through the weak reference to the old buffer.
- The key relies on `id()`. Any process-wide slowdown of `id()` shows up directly; `filelock`
  3.30 and later installs a Python audit hook that does exactly that.

## Alternatives considered

- **Keying by value** (`BufferInfo` and `Domain` hashes). It makes building the key cheaper, but
  both hashes are Python methods, so the lookup gets more expensive. It also needs the buffer info
  of new wrappers on every call. It is slower than keying by identity once `id()` is cheap.
- **Keying by field object.** It is about 2.5x faster, but misses whenever a caller rewraps
  buffers per call, which the ICON bindings do.
- **Keying the offset provider by the mapping's identity.** It replays stale connectivities when the
  mapping is updated in place.
