"""Benchmark registry for LIBERO-YAM.

Mirrors the shape of LIBERO-PRO's `libero.benchmark` (Task, Benchmark, register /
get_benchmark) but without the Panda-specific suite map. New suites register
themselves with @register_benchmark.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import NamedTuple

from libero_yam import BDDL_FILES_PATH, INIT_FILES_PATH

BENCHMARK_MAPPING: dict[str, type] = {}


def register_benchmark(target_class):
    BENCHMARK_MAPPING[target_class.__name__.lower()] = target_class
    return target_class


def get_benchmark(benchmark_name: str):
    return BENCHMARK_MAPPING[benchmark_name.lower()]


def list_benchmarks() -> list[str]:
    return sorted(BENCHMARK_MAPPING.keys())


class Task(NamedTuple):
    name: str
    language: str
    bddl_file: str
    init_states_file: str


class Benchmark:
    """Base class. A suite subclasses this and sets `problem_folder`."""

    problem_folder: str = ""

    def __init__(self):
        self._tasks: list[Task] = self._discover_tasks()

    def _discover_tasks(self) -> list[Task]:
        suite_dir = BDDL_FILES_PATH / self.problem_folder
        tasks: list[Task] = []
        for bddl in sorted(glob.glob(str(suite_dir / "*.bddl"))):
            stem = Path(bddl).stem
            init = INIT_FILES_PATH / self.problem_folder / f"{stem}.pt"
            tasks.append(Task(
                name=stem,
                language=_grab_language(bddl),
                bddl_file=bddl,
                init_states_file=str(init),
            ))
        return tasks

    @property
    def n_tasks(self) -> int:
        return len(self._tasks)

    def get_task(self, i: int) -> Task:
        return self._tasks[i]

    def get_task_bddl_file_path(self, i: int) -> str:
        return self._tasks[i].bddl_file

    def get_task_init_states(self, i: int):
        import torch
        p = self._tasks[i].init_states_file
        if not os.path.exists(p):
            return None
        return torch.load(p, weights_only=False)


def _grab_language(bddl_path: str) -> str:
    """Pull the :language string out of a BDDL file. Empty string if not present."""
    try:
        text = Path(bddl_path).read_text()
        key = ":language"
        idx = text.find(key)
        if idx < 0:
            return ""
        after = text[idx + len(key):].lstrip()
        if after.startswith('"'):
            end = after.find('"', 1)
            return after[1:end] if end > 0 else ""
        candidates = [i for i in (after.find(")"), after.find("\n")) if i > 0]
        if not candidates:
            return ""
        return after[:min(candidates)].strip()
    except Exception:
        return ""


@register_benchmark
class LIBERO_YAM_TABLETOP(Benchmark):
    problem_folder = "libero_yam_tabletop"
