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
from typing import Final, TypeAlias, TypeVar

from gt4py import eve
from gt4py.next import common, utils, visitors
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, ir_makers as im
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


_T = TypeVar("_T", bound=itir.Node)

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
            return _InlineDynamicReads.apply(
                type_inference.infer(program, offset_provider_type=offset_provider_type),
                offset_provider_type=offset_provider_type,
                uids=uids,
            )

        _, inferred = _loop(
            drop_domains.drop_domains(
                inline_reads(program), offset_provider_type=offset_provider_type
            ),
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


def _dynamic_args(node: itir.Expr) -> list[bool]:
    """For each argument of an applied `as_fieldop`, whether it is read through a dynamic shift."""
    if not cpm.is_applied_as_fieldop(node):
        return []
    shifts = trace_shifts.trace_stencil(node.fun.args[0], num_args=len(node.args))
    return [
        any(trace_shifts.Sentinel.VALUE in shift for shift in arg_shifts) for arg_shifts in shifts
    ]


def _computed_dynamic_reads(program: itir.Program) -> Iterator[itir.Expr]:
    """Arguments read through a dynamic shift that are not an input or a temporary."""
    fields = {param.id for param in program.params} | {tmp.id for tmp in program.declarations}
    for node in program.pre_walk_values().if_isinstance(itir.FunCall):
        if cpm.is_let(node):
            fields -= {param.id for param in node.fun.params}  # possibly shadowed
    for node in program.pre_walk_values().if_isinstance(itir.FunCall):
        for arg, is_dynamic in zip(node.args, _dynamic_args(node)):
            if is_dynamic and not (isinstance(arg, itir.SymRef) and arg.id in fields):
                yield arg


@dataclasses.dataclass
class _RenameDynamicReads(eve.PreserveLocationVisitor, visitors.ImmutableLeafSharingTranslator):
    """Rename the references in arguments that are read through a dynamic shift."""

    #: Names that were found.
    found: set[str] = dataclasses.field(default_factory=set)

    def visit_FunCall(self, node: itir.FunCall, *, names: dict[str, str]) -> itir.FunCall:
        new_node = self.generic_visit(node, names=names)
        if not any(is_dynamic := _dynamic_args(node)):
            return new_node
        args = []
        for arg, new_arg, dynamic in zip(node.args, new_node.args, is_dynamic, strict=True):
            refs = {str(ref) for ref in symbol_ref_utils.collect_symbol_refs(arg)} & names.keys()
            if dynamic and refs:
                self.found |= refs
                new_arg = inline_lambdas.rename_symbols(arg, {ref: names[ref] for ref in refs})
            args.append(new_arg)
        return itir.FunCall(fun=new_node.fun, args=args)

    def visit_Lambda(self, node: itir.Lambda, *, names: dict[str, str]) -> itir.Lambda:
        params = {param.id for param in node.params}
        return self.generic_visit(
            node, names={old: new for old, new in names.items() if old not in params}
        )


@dataclasses.dataclass(kw_only=True)
class _InlineDynamicReads(eve.PreserveLocationVisitor, visitors.ImmutableLeafSharingTranslator):
    """
    Fuse computed values that are read through a dynamic shift into the reader.

        let c = a + b in c + as_fieldop(λ(it, o) → ·⟪Koff, ·o⟫(it))(c, off)
        →  let c = a + b in c + as_fieldop(λ(a, b, o) → ·⟪Koff, ·o⟫(a) + ·⟪Koff, ·o⟫(b))(a, b, off)

    The value is not altered where it is read in another way. Values containing a scan or a
    `concat_where` can not be fused into the reader and keep their name.
    """

    offset_provider_type: common.OffsetProviderType
    uids: utils.IDGeneratorPool

    @classmethod
    def apply(
        cls,
        program: itir.Program,
        *,
        offset_provider_type: common.OffsetProviderType,
        uids: utils.IDGeneratorPool,
    ) -> itir.Program:
        self = cls(offset_provider_type=offset_provider_type, uids=uids)
        return self.visit(self._fuse(program))

    def _fuse(self, node: _T) -> _T:
        return inline_dynamic_shifts.InlineDynamicShifts(
            offset_provider_type=self.offset_provider_type, uids=self.uids
        ).visit(node)

    def visit_FunCall(self, node: itir.FunCall) -> itir.Expr:
        # Post-order: once a value is fused, the names it refers to are read by the fused stencil.
        # Fusing one value at a time merges equal arguments, inlining all of them first would let
        # the term grow exponentially.
        node = self.generic_visit(node)
        if not cpm.is_let(node):
            return node
        names = {
            str(param.id): next(self.uids["_dyn"])
            for param, arg in zip(node.fun.params, node.args, strict=True)
            if not any(
                cpm.is_call_to(expr, ("scan", "concat_where")) for expr in arg.pre_walk_values()
            )
        }
        rename = _RenameDynamicReads()
        body = rename.visit(node.fun.expr, names=names)
        if not rename.found:
            return node
        copies = [
            (itir.Sym(id=names[param.id], type=param.type), arg)
            for param, arg in zip(node.fun.params, node.args, strict=True)
            if param.id in rename.found
        ]
        let = im.let(*zip(node.fun.params, node.args, strict=True), *copies)(body)
        is_copy = [False] * len(node.args) + [True] * len(copies)
        return self._fuse(inline_lambdas.inline_lambda(let, eligible_params=is_copy))
