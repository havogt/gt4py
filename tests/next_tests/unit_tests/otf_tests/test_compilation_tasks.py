# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import types

import pytest

from gt4py.next import config
from gt4py.next.ffront import stages as ffront_stages
from gt4py.next.otf import arguments, compilation_tasks, stages


_calls: list[str] = []


@dataclasses.dataclass(frozen=True)
class _RecordingTransforms:
    def __call__(self, inp: stages.ConcreteProgramDef) -> tuple[str, int]:
        _calls.append(inp.data.definition.__name__)
        return (inp.data.definition.__name__, len(_calls))


@dataclasses.dataclass(frozen=True)
class _Backend:
    transforms: _RecordingTransforms = dataclasses.field(default_factory=_RecordingTransforms)


def first(a):
    return a


def second(a):
    return a + 1


def _inp(definition: types.FunctionType) -> stages.ConcreteProgramDef:
    return stages.ConcreteProgramDef(
        data=ffront_stages.DSLProgramDef(definition=definition),
        args=arguments.CompileTimeArgs.empty(),
    )


@pytest.fixture
def persistent_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BUILD_CACHE_LIFETIME", config.BuildCacheLifetime.PERSISTENT)
    monkeypatch.setattr(config, "BUILD_CACHE_DIR", tmp_path)
    monkeypatch.setattr(compilation_tasks, "_frontend_caches", {})
    _calls.clear()


def test_frontend_result_is_reused_by_a_new_process(persistent_cache, monkeypatch):
    backend = _Backend()
    lowered = compilation_tasks._lower(backend, _inp(first))
    monkeypatch.setattr(compilation_tasks, "_frontend_caches", {})

    assert compilation_tasks._lower(_Backend(), _inp(first)) == lowered
    assert _calls == ["first"]


def test_frontend_cache_distinguishes_definitions(persistent_cache):
    backend = _Backend()
    compilation_tasks._lower(backend, _inp(first))
    compilation_tasks._lower(backend, _inp(second))

    assert _calls == ["first", "second"]
