"""Run independent solves concurrently without changing the ordered publication sequence."""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True, kw_only=True)
class _BatchExecution:
    """The owner thread controls preparation, hazard checks, and all commits."""

    chunk: int
    shape: tuple[int, ...]
    ordered: np.ndarray
    visit: np.ndarray
    local_workers: int
    pool: ThreadPoolExecutor | None
    bounds: Callable[..., Any]
    exterior_reader: Callable[..., Any]
    block_rows: Callable[..., Any]
    prepare_block: Callable[..., Any]
    solve_block: Callable[..., Any]
    commit_block: Callable[..., Any]
    stopped: Callable[[], bool]
    worker: Callable[..., Any]
    boundary_time: Callable[[], float]
    corrected: Callable[[], bool]
    observed: Callable[[], bool]
    warm: bool = field(default=False, init=False)

    def colour_batch(self, sweep, start, end):
        """Solve blocks ``start:end`` (one colour) against the field as it was before them.

        Every read of the batch happens before its first commit, and commits follow block
        order, so the field does not depend on how many workers ran or in which order the
        solves finished. Up to ``2 * local_workers`` prepared blocks wait for a worker.
        """
        solved: dict[int, dict[str, Any]] = {}
        jobs: dict[int, dict[str, Any]] = {}
        if self.local_workers == 1:
            for block in range(start, end):
                job = self.prepare_block(sweep, block, start, gate=False)
                solved[block] = self.solve_block(job)
                jobs[block] = dict(
                    job,
                    target=None,
                    weights=None,
                    observed=None,
                    current=None,
                    rows=None,
                    rows_reader=None,
                    guard_rows=None,
                    fixed_values=None,
                )
                del job
        else:
            waiting: deque = deque()

            def collect():
                block, future = waiting.popleft()
                solved[block] = future.result()
                jobs[block].update(
                    target=None,
                    weights=None,
                    observed=None,
                    current=None,
                    rows=None,
                    rows_reader=None,
                    guard_rows=None,
                    fixed_values=None,
                )

            for block in range(start, end):
                job = self.prepare_block(sweep, block, start, gate=False)
                jobs[block] = job
                waiting.append((block, self.pool.submit(self.worker, job)))
                del job
                # The first solve of a process runs alone: kernels and probes initialise once.
                while waiting and (not self.warm or len(waiting) >= 2 * self.local_workers):
                    collect()
                    self.warm = True
            while waiting:
                collect()
        if self.stopped():
            return "stop"
        for block in range(start, end):
            self.commit_block(sweep, jobs.pop(block), solved.pop(block), None, self.boundary_time())
        return None

    def guarded_batch(self, sweep, start, end):
        """Solve the coupled colour ``start:end`` under the energy guard, one stamp per block.

        The field is the one obtained by solving and committing the blocks one after
        another. A block whose crop and exterior reads stay clear of the cores still
        being solved sees the same values either way, so its solve (iteration, energy
        step and decoded-energy bound) runs on a worker while the next blocks are
        prepared. A block that does read such a core waits for those commits and reads
        its rows again. Commits follow block order.
        """
        self.visit[tuple(self.ordered[start:end].T)] = np.arange(start, end)
        if self.pool is None:
            for block in range(start, end):
                job = self.prepare_block(sweep, block, block, gate=False)
                self.commit_block(sweep, job, self.solve_block(job), None, self.boundary_time())
            return
        waiting: deque = deque()

        def collect():
            _, job, future = waiting.popleft()
            self.commit_block(sweep, job, future.result(), None, self.boundary_time())

        def unsettled(stamps, block):
            """Whether any of these chunks is a core of this batch still being solved."""
            return bool(waiting) and bool(((stamps >= waiting[0][0]) & (stamps < block)).any())

        for block in range(start, end):
            _, _, lo, hi = self.bounds(self.ordered[block])
            crop = tuple(slice(int(a), int(b) + 1) for a, b in zip(lo // self.chunk, (hi - 1) // self.chunk))
            if unsettled(self.visit[crop], block):
                while waiting:
                    collect()
            reads: list[np.ndarray] = []
            job = self.prepare_block(sweep, block, block, gate=False, reads=reads)
            if waiting and reads:
                zyx = np.column_stack(np.unravel_index(np.concatenate(reads), self.shape))
                if unsettled(self.visit[tuple((zyx // self.chunk).T)], block):
                    while waiting:
                        collect()
                    reader = self.exterior_reader(block if self.corrected() else None)
                    job["rows"], job["guard_rows"] = self.block_rows(job["lo"], job["hi"], reader)
            waiting.append((block, job, self.pool.submit(self.worker, job)))
            del job
            # The first solve of a process runs alone: kernels and probes initialise once.
            while waiting and (not self.warm or len(waiting) >= 2 * self.local_workers):
                collect()
                self.warm = True
        while waiting:
            collect()

    def run_native_plan(
        self, native_plan, sweeps, first_sweep, first_block, coupled_mask, colours, begin_sweep, policy
    ):
        """Keep Python provider, worker and observer objects live until C++ retires their block."""
        jobs: dict[int, dict[str, Any]] = {}
        results: dict[int, Any] = {}
        block_started = None
        block_boundary = 0.0

        def prepare(sweep, block, stamp, reads):
            nonlocal block_started, block_boundary
            if self.observed():
                block_started, block_boundary = time.perf_counter(), self.boundary_time()
            job = self.prepare_block(sweep, block, stamp, gate=not colours, reads=reads)
            if isinstance(job, str):
                return False
            jobs[block] = job
            return True

        def refresh(block):
            job = jobs[block]
            reader = self.exterior_reader(block if self.corrected() else None)
            job["rows"], job["guard_rows"] = self.block_rows(job["lo"], job["hi"], reader)

        def submit(block):
            job = jobs[block]
            results[block] = self.pool.submit(self.worker, job) if self.pool is not None else self.solve_block(job)

        def collect(block):
            if self.pool is not None:
                results[block] = results[block].result()
            # A frozen colour retains only its owned outputs and commit metadata.
            job = jobs[block]
            jobs[block] = {k: job[k] for k in ("block", "key", "low", "prepared", "prepared_key")}

        def publish(sweep, block):
            self.commit_block(sweep, jobs.pop(block), results.pop(block), block_started, block_boundary)

        return native_plan.run(
            sweeps,
            first_sweep,
            first_block,
            self.local_workers,
            coupled_mask,
            stop=self.stopped,
            policy=policy,
            begin=begin_sweep,
            prepare=prepare,
            refresh=refresh,
            submit=submit,
            collect=collect,
            commit=publish,
        )
