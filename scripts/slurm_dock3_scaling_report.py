"""Compare a 4-task SlurmDock3Oracle round with one task on the same molecules.

Run inside a 48-core job (jobs/slurm_dock3_scaling_baseline.sh):

    python scripts/slurm_dock3_scaling_report.py <run_dir> <parent_job_id>

Writes ``scaling_baseline_observations.csv`` and ``scaling_report.txt`` to the
run directory.

speedup    = baseline docking time / slowest array task's run time
efficiency = speedup / number of array tasks

The baseline time is measured around the docking call only. An array task's run
time comes from Slurm and also includes its environment setup, so the reported
speedup is slightly conservative.
"""

from __future__ import annotations

import csv
import logging
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from omegaconf import OmegaConf

from activelearning.oracle.config import Dock3OracleConfig
from activelearning.utils.types import Candidate

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = (
    "config/ampc/subset_fixed_gp.yaml",
    "config/ampc/overrides/slurm_dock3_scaling_test.yaml",
)
SLURM_ONLY_KEYS = (
    "shared_work_dir",
    "num_array_tasks",
    "max_parallel_tasks",
    "poll_interval",
    "max_wait",
    "sbatch_args",
)


def sacct(*arguments: str) -> list[dict[str, str]]:
    """Run one sacct query and return its rows."""
    fields = "JobID,JobName,State,Submit,Start,End,ElapsedRaw,NodeList,AllocCPUS,TotalCPU"
    output = subprocess.run(
        ["sacct", "-X", "-P", f"--format={fields}", *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout
    return list(csv.DictReader(output.splitlines(), delimiter="|"))


def when(value: str) -> datetime:
    return datetime.fromisoformat(value)


def array_tasks(parent_job_id: str) -> list[dict[str, str]]:
    """Return the docking array tasks submitted while the parent was running."""
    parent = sacct("-j", parent_job_id)[0]
    rows = [
        row
        for row in sacct(f"--starttime={parent['Start']}")
        if row["JobName"].startswith("dock3-")
        and when(parent["Start"]) <= when(row["Submit"]) <= when(parent["End"])
    ]
    names = {row["JobName"] for row in rows}
    if len(names) != 1:
        raise RuntimeError(f"expected one docking array, found {sorted(names)}")
    return sorted(rows, key=lambda row: int(row["JobID"].rsplit("_", 1)[1]))


def is_success(value: str) -> bool:
    return value not in ("", "None") and math.isfinite(float(value))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_dir, parent_job_id = Path(sys.argv[1]), sys.argv[2]

    (source,) = run_dir.glob("artifacts/oracle/general/*/oracle_query_observations.csv")
    with source.open(newline="", encoding="utf-8") as handle:
        array_rows = list(csv.DictReader(handle))
    tasks = array_tasks(parent_job_id)

    merged = OmegaConf.merge(*(OmegaConf.load(REPO_ROOT / path) for path in CONFIGS))
    settings = OmegaConf.to_container(merged.oracle)
    for key in SLURM_ONLY_KEYS:
        settings.pop(key)
    settings["type"] = "Dock3Oracle"
    oracle = Dock3OracleConfig(**settings).build()

    candidates = [Candidate(x=row["x"], fidelity=1) for row in array_rows]
    start = time.monotonic()
    baseline = list(oracle.query(candidates))
    baseline_seconds = time.monotonic() - start

    baseline_ok = [math.isfinite(float(obs.y)) for obs in baseline]
    with (run_dir / "scaling_baseline_observations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "dock3_raw_score", "dock3_failure_reason"])
        for obs in baseline:
            metadata = obs.metadata or {}
            writer.writerow(
                [
                    obs.x,
                    obs.y,
                    metadata.get("dock3_raw_score"),
                    metadata.get("dock3_failure_reason"),
                ]
            )

    array_ok = [is_success(row["y"]) for row in array_rows]
    total = len(candidates)
    count = len(tasks)
    lines = [
        f"molecules: {total}",
        "",
        "task  state       node      queue_s  run_s  cpu_time      molecules  succeeded",
    ]
    # The oracle splits the batch into contiguous, balanced chunks in order.
    size, remainder = divmod(total, count)
    offset = 0
    for index, task in enumerate(tasks):
        length = size + (index < remainder)
        succeeded = sum(array_ok[offset : offset + length])
        offset += length
        queued = (when(task["Start"]) - when(task["Submit"])).total_seconds()
        lines.append(
            f"{index:<5} {task['State']:<11} {task['NodeList']:<9} {queued:<8.0f} "
            f"{task['ElapsedRaw']:<6} {task['TotalCPU']:<13} {length:<10} {succeeded}"
        )

    run_seconds = [float(task["ElapsedRaw"]) for task in tasks]
    slowest = max(run_seconds)
    turnaround = (
        max(when(task["End"]) for task in tasks)
        - min(when(task["Submit"]) for task in tasks)
    ).total_seconds()
    nodes = len({task["NodeList"] for task in tasks})
    disagree = sum(a != b for a, b in zip(array_ok, baseline_ok))
    speedup = baseline_seconds / slowest
    lines += [
        "",
        f"distinct nodes used by the {count} tasks: {nodes}",
        f"baseline, 1 task: {baseline_seconds:.0f} s "
        f"({60 * total / baseline_seconds:.1f} molecules/min)",
        f"slowest array task: {slowest:.0f} s "
        f"({60 * total / slowest:.1f} molecules/min for the array)",
        f"array submit to last task end: {turnaround:.0f} s",
        f"speedup, run time only: {speedup:.2f}x of {count}x ideal "
        f"(efficiency {speedup / count:.0%})",
        f"speedup including queue wait: {baseline_seconds / turnaround:.2f}x",
        f"slowest / fastest task run time: {slowest / min(run_seconds):.2f}",
        f"succeeded: array {sum(array_ok)}/{total}, baseline "
        f"{sum(baseline_ok)}/{total}; molecules where they disagree: {disagree}",
    ]
    report = "\n".join(lines) + "\n"
    (run_dir / "scaling_report.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
