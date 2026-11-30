# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import dataclasses

from gt4py.next.otf import definitions, stages, workflow


@dataclasses.dataclass(frozen=True)
class OTFCompileWorkflow(
    workflow.NamedStepSequence[definitions.CompilableProgramDef, stages.CompilationArtifact]
):
    """The typical compiled backend steps composed into a workflow."""

    translation: definitions.TranslationStep
    bindings: workflow.Workflow[stages.ProgramSource, stages.ExtensionSource]
    compilation: workflow.Workflow[stages.ExtensionSource, stages.CompilationArtifact]

    def lookup(self, inp: definitions.CompilableProgramDef) -> stages.CompilationArtifact | None:
        """Return the artifact of a completed build of `inp`, or None, without building.

        Requires the `translation` and `compilation` steps to support `lookup`.
        """
        if not (hasattr(self.translation, "lookup") and hasattr(self.compilation, "lookup")):
            return None
        program_source = self.translation.lookup(inp)
        if program_source is None:
            return None
        return self.compilation.lookup(self.bindings(program_source))
