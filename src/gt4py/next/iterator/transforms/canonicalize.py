# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from typing import Final, TypeAlias

from gt4py import eve
from gt4py.next import common, utils, visitors
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm
from gt4py.next.iterator.transforms import (
    concat_where,
    conditions,
    constant_folding,
    dead_code_elimination,
    drop_domains,
    expand_tuple_maps,
    infer_domain,
    infer_domain_ops,
    inline_dynamic_shifts,
    inline_fundefs,
    inline_lambdas,
    inline_lifts,
    inline_scan_domains,
    normalize_shifts,
    prune_empty_concat_where,
    remove_broadcast,
    symbol_ref_utils,
    trace_shifts,
)
from gt4py.next.iterator.type_system import inference as type_inference


#: Rewrites a program without domains (except those kept by `drop_domains`) into another one.
_Group: TypeAlias = Callable[[itir.Program], itir.Program]

_MAX_SWEEPS: Final = 30
_MAX_INFERENCES: Final = 10


def canonicalize(
    program: itir.Program,
    *,
    offset_provider: common.OffsetProvider | common.OffsetProviderType,
    symbolic_domain_sizes: dict[str, itir.Expr] | None,
    uids: utils.IDGeneratorPool,
) -> itir.Program:
    """
    Simplify a program until nothing changes anymore and infer its domains.

    All rewrites work on a program without inferred domains. Pruning a `concat_where` needs the
    domains, but can enable further rewrites, in which case the domains are dropped and everything
    is repeated.

    Applying the function to its own result does not change it. The input is not modified.
    """
    offset_provider_type = common.offset_provider_to_type(offset_provider)

    program = inline_fundefs.inline_fundefs(program)
    program = inline_scan_domains.inline_scan_domains(program)
    program = drop_domains.drop_domains(program, offset_provider_type=offset_provider_type)
    # required for dead-code-elimination and `prune_empty_concat_where` pass
    program = concat_where.expand_tuple_args(program, offset_provider_type=offset_provider_type)  # type: ignore[assignment]  # always an itir.Program
    program = expand_tuple_maps.ExpandTupleMaps.apply(
        program, uids=uids, offset_provider_type=offset_provider_type
    )

    groups = _groups(uids=uids, offset_provider_type=offset_provider_type)
    program, inferred = _loop(
        program,
        groups,
        offset_provider=offset_provider,
        symbolic_domain_sizes=symbolic_domain_sizes,
    )

    if any(_computed_dynamic_reads(program)):
        # Domain inference leaves the producer of a dynamically shifted value without a domain.
        def inline_reads(program: itir.Program) -> itir.Program:
            if not any(_computed_dynamic_reads(program)):
                return program
            return inline_dynamic_shifts.InlineDynamicShifts.apply(
                type_inference.infer(program, offset_provider_type=offset_provider_type),
                offset_provider_type=offset_provider_type,
                uids=uids,
            )

        program = inline_reads(_InlineDynamicallyReadNames.apply(program))
        _, inferred = _loop(
            drop_domains.drop_domains(program, offset_provider_type=offset_provider_type),
            {**groups, "inline_dynamic_shifts": inline_reads},
            offset_provider=offset_provider,
            symbolic_domain_sizes=symbolic_domain_sizes,
        )

    return remove_broadcast.RemoveBroadcast.apply(inferred)


def _groups(
    *, uids: utils.IDGeneratorPool, offset_provider_type: common.OffsetProviderType
) -> dict[str, _Group]:
    return {
        # domain inference does not support dead code
        "dead_code_elimination": lambda program: dead_code_elimination.dead_code_elimination(
            program, uids=uids, offset_provider_type=offset_provider_type
        ),
        "normalize_shifts": normalize_shifts.NormalizeShifts().visit,
        # TODO(tehrengruber): Many iterator test contain lifts that need to be inlined, e.g.
        #  test_can_deref. We didn't notice previously as FieldOpFusion did this implicitly everywhere.
        "inline_lifts": inline_lifts.InlineLifts().visit,
        "conditions": conditions.canonicalize_conditions,
        "infer_domain_ops": infer_domain_ops.InferDomainOps.apply,
        "canonicalize_domain_argument": concat_where.canonicalize_domain_argument,
        "constant_folding": constant_folding.ConstantFolding.apply,  # type: ignore[dict-item]  # returns an itir.Program for an itir.Program
        "inline_scan_domains": inline_scan_domains.inline_scan_domains,
    }


def _loop(
    program: itir.Program,
    groups: dict[str, _Group],
    *,
    offset_provider: common.OffsetProvider | common.OffsetProviderType,
    symbolic_domain_sizes: dict[str, itir.Expr] | None,
) -> tuple[itir.Program, itir.Program]:
    """
    Apply `groups` and prune empty regions until nothing changes.

    Returns:
        The resulting program without and with inferred domains.
    """
    for _ in range(_MAX_INFERENCES):
        program = _settle(program, groups)
        inferred = infer_domain.infer_program(
            program, offset_provider=offset_provider, symbolic_domain_sizes=symbolic_domain_sizes
        )
        pruned = prune_empty_concat_where.prune_empty_concat_where(
            inferred, offset_provider=offset_provider, symbolic_domain_sizes=symbolic_domain_sizes
        )
        if pruned == inferred:
            return program, inferred
        program = drop_domains.drop_domains(
            pruned, offset_provider_type=common.offset_provider_to_type(offset_provider)
        )
    raise RuntimeError(
        f"Canonicalization did not converge: 'prune_empty_concat_where' still changed the program"
        f" after {_MAX_INFERENCES} domain inferences."
    )


def _settle(program: itir.Program, groups: dict[str, _Group]) -> itir.Program:
    """Apply `groups` in turn until none of them changes the program."""
    unchanged = 0  # number of groups in a row that did not change the current program
    changed_by: list[str] = []
    for _ in range(_MAX_SWEEPS):
        for name, group in groups.items():
            new_program = group(program)
            if new_program == program:
                unchanged += 1
            else:
                program = new_program
                unchanged = 0
                changed_by.append(name)
            if unchanged == len(groups):
                return program
    raise RuntimeError(
        f"Canonicalization did not converge after {_MAX_SWEEPS} sweeps. Last changes by:"
        f" {', '.join(changed_by[-10:])}."
    )


def _dynamically_read_args(program: itir.Program) -> Iterator[itir.Expr]:
    for node in program.pre_walk_values().if_isinstance(itir.FunCall):
        if cpm.is_applied_as_fieldop(node):
            shifts = trace_shifts.trace_stencil(node.fun.args[0], num_args=len(node.args))
            for arg, arg_shifts in zip(node.args, shifts, strict=True):
                if any(trace_shifts.Sentinel.VALUE in shift for shift in arg_shifts):
                    yield arg


def _computed_dynamic_reads(program: itir.Program) -> Iterator[itir.Expr]:
    """Arguments read through a dynamic shift that are not an input or a temporary."""
    fields = {param.id for param in program.params} | {tmp.id for tmp in program.declarations}
    for node in program.pre_walk_values().if_isinstance(itir.FunCall):
        if cpm.is_let(node):
            fields -= {param.id for param in node.fun.params}  # possibly shadowed
    for arg in _dynamically_read_args(program):
        if not (isinstance(arg, itir.SymRef) and arg.id in fields):
            yield arg


@dataclasses.dataclass
class _InlineDynamicallyReadNames(
    eve.PreserveLocationVisitor, visitors.ImmutableLeafSharingTranslator
):
    """
    Inline let-bound values that are read through a dynamic shift, regardless of their other uses.

        let c = a + b in c + as_fieldop(λ(it, o) → ·⟪Koff, ·o⟫(it))(c, off)
        →  (a + b) + as_fieldop(λ(it, o) → ·⟪Koff, ·o⟫(it))(a + b, off)

    Values containing a scan or a `concat_where` can not be fused into the reader and are kept.
    """

    #: Symbols read through a dynamic shift, possibly through an inlined value.
    refs: set[str]

    @classmethod
    def apply(cls, program: itir.Program) -> itir.Program:
        refs = set(symbol_ref_utils.collect_symbol_refs(list(_dynamically_read_args(program))))
        return cls(refs=refs).visit(program)

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        # Post-order, so that names in an inlined value are seen by the enclosing `let`s.
        node = self.generic_visit(node)
        if not cpm.is_let(node):
            return node
        eligible = [
            param.id in self.refs
            and not any(
                cpm.is_call_to(expr, ("scan", "concat_where")) for expr in arg.pre_walk_values()
            )
            for param, arg in zip(node.fun.params, node.args, strict=True)
        ]
        if not any(eligible):
            return node
        for arg, is_eligible in zip(node.args, eligible, strict=True):
            if is_eligible:
                self.refs.update(symbol_ref_utils.collect_symbol_refs(arg))
        return inline_lambdas.inline_lambda(node, eligible_params=eligible)
