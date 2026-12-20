#!/usr/bin/env python3
"""Measure how ``ligbuild`` scales with concurrency, stock launcher vs wrapper.

The question this answers is not chemical: it is whether per-molecule docking
throughput can be made independent of how many calls run at once on a node.

``NIBI_LIGBUILD_SCALING.md`` established that it currently is not. Each
``ligbuild`` call invokes ``cxcalc`` twice (``tautomerize()`` runs
``dominanttautomerdistribution`` then ``microspeciesdistribution``), and the
freechem ``cxcalc`` is an install4j shell launcher that creates ~575 processes
before starting Java. The resulting kernel cost grows faster than the number of
concurrent calls, so adding workers past ~48 made each call slower rather than
raising throughput.

``~/dock/cxcalc_fast`` execs the same JVM directly, with a wildcard classpath,
creating one process instead of ~575. This script measures whether that flattens
the scaling curve.

It runs three phases:

1. **Equivalence.** Both ``cxcalc`` paths are run on a few molecules with the
   exact two command lines ``ligbuild`` uses, and their stdout is compared byte
   for byte, except each molfile's program/timestamp header line, which Marvin
   stamps with the wall-clock minute. A difference here invalidates everything after it, so the ladder is
   skipped unless this passes (override with ``--skip-equivalence``).
2. **Warmup.** One serial ``ligbuild`` call, so the first-load
   ``pip install`` the ``dock_env`` module performs into ``$SLURM_TMPDIR`` is not
   charged to the first measured phase.
3. **Ladder.** For each arm and each concurrency N, N distinct molecules are
   built at once, one molecule per call, launched the way ``Dock3Oracle`` does
   (``bash -c 'source <dockenv> && ligbuild ...'``). Both arms use the same
   molecules, and concurrency N always uses the first N of them, so every cell
   is comparable.

Reported per cell: successes, median and slowest call, and node CPU split into
user, system and iowait. System time per call is the number that matters --- it
is the quantity the stock launcher inflates, and iowait is reported to keep the
"docking is I/O bound" hypothesis falsifiable rather than assumed.

Must run inside a Slurm allocation on a CPU node, ideally an exclusive one: the
node-level CPU figures attribute all of the node's time to this job.

Usage
-----
    python scripts/cxcalc_scaling_bench.py \
        --smiles-csv data/dock_scaling_top1000.csv \
        --concurrency 24,48,96,192 \
        --out cxcalc_scaling_results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

# The two command lines ligbuild's tautomerize() builds, in order. Kept here
# verbatim so the equivalence check exercises what ligbuild actually runs
# rather than a simplified stand-in.
_CXCALC_STAGE_ARGS = (
    (
        "dominanttautomerdistribution",
        ["-g", "dominanttautomerdistribution", "-H", "7.4", "-C", "false",
         "-t", "tautomer-dist"],
    ),
    (
        "microspeciesdistribution",
        ["-g", "microspeciesdistribution", "-H", "7.4", "-t", "protomer-dist"],
    ),
)

_CLK_TCK = os.sysconf("SC_CLK_TCK")


@dataclass
class CpuSnapshot:
    """Node-wide CPU time, in seconds, from ``/proc/stat``."""

    user: float
    nice: float
    system: float
    idle: float
    iowait: float

    @classmethod
    def read(cls) -> "CpuSnapshot":
        with open("/proc/stat", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("cpu "):
                    fields = [int(value) for value in line.split()[1:8]]
                    return cls(
                        user=fields[0] / _CLK_TCK,
                        nice=fields[1] / _CLK_TCK,
                        system=fields[2] / _CLK_TCK,
                        idle=fields[3] / _CLK_TCK,
                        iowait=fields[4] / _CLK_TCK,
                    )
        raise RuntimeError("no 'cpu ' line in /proc/stat")

    def since(self, earlier: "CpuSnapshot") -> dict[str, float]:
        return {
            "user_s": round(self.user - earlier.user, 1),
            "nice_s": round(self.nice - earlier.nice, 1),
            "system_s": round(self.system - earlier.system, 1),
            "idle_s": round(self.idle - earlier.idle, 1),
            "iowait_s": round(self.iowait - earlier.iowait, 1),
        }


@dataclass
class CallResult:
    index: int
    wall_s: float
    returncode: Optional[int]
    timed_out: bool
    tgz_found: bool


def read_smiles(csv_path: Path, column: str, count: int) -> list[str]:
    """Return ``count`` distinct SMILES from ``csv_path``."""
    seen: list[str] = []
    unique: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise SystemExit(
                f"column {column!r} not in {csv_path} "
                f"(have: {reader.fieldnames})"
            )
        for row in reader:
            smiles = (row[column] or "").strip()
            if not smiles or smiles in unique:
                continue
            unique.add(smiles)
            seen.append(smiles)
            if len(seen) == count:
                return seen
    raise SystemExit(
        f"needed {count} distinct SMILES, found {len(seen)} in {csv_path}"
    )


def normalize_sdf(data: bytes) -> list[bytes]:
    """Return the SDF's lines with each record's program/timestamp line blanked.

    Line 2 of every MDL molfile header carries the program name and the
    MMDDYYHHmm wall-clock time it was written (``  Mrv1915 11272621032D``), so
    two otherwise identical runs that straddle a minute boundary differ there.
    That line is the first after the record name, i.e. line 2 of the file and
    the second line after every ``$$$$`` separator.
    """
    lines = data.split(b"\n")
    record_start = 0
    for position, line in enumerate(lines):
        if position == record_start + 1:
            lines[position] = b""
        if line.rstrip(b"\r") == b"$$$$":
            record_start = position + 1
    return lines


def first_difference(left: list[bytes], right: list[bytes]) -> Optional[dict]:
    """Return the first differing line between two line lists, if any."""
    for position in range(max(len(left), len(right))):
        a = left[position] if position < len(left) else None
        b = right[position] if position < len(right) else None
        if a != b:
            return {
                "line": position + 1,
                "stock": None if a is None else a.decode("utf-8", "replace"),
                "wrapper": None if b is None else b.decode("utf-8", "replace"),
            }
    return None


def run_equivalence_check(
    smiles: list[str], dockenv: Path, wrapper: Path, stock: str, timeout: int
) -> list[dict]:
    """Compare stock and wrapper ``cxcalc`` output on a few molecules.

    Returns one record per (molecule, stage). ``identical`` is the only field
    that matters; the rest is for diagnosing a mismatch.
    """
    records: list[dict] = []
    for position, one_smiles in enumerate(smiles):
        stdin_text = f"{one_smiles} lig\n"
        for stage, stage_args in _CXCALC_STAGE_ARGS:
            outputs: dict[str, subprocess.CompletedProcess] = {}
            for arm, exe in (("stock", stock), ("wrapper", str(wrapper))):
                quoted = " ".join(f'"{argument}"' for argument in stage_args)
                command = f'source "{dockenv}" && "{exe}" {quoted}'
                outputs[arm] = subprocess.run(
                    ["bash", "-c", command],
                    input=stdin_text.encode(),
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
            stock_out = outputs["stock"].stdout
            wrapper_out = outputs["wrapper"].stdout
            # Compare with the molfile timestamp line blanked; byte-identical
            # raw output is recorded too, but is not required.
            difference = first_difference(
                normalize_sdf(stock_out), normalize_sdf(wrapper_out)
            )
            identical = difference is None
            record = {
                "smiles_index": position,
                "stage": stage,
                "identical": identical,
                "raw_identical": stock_out == wrapper_out,
                "stock_returncode": outputs["stock"].returncode,
                "wrapper_returncode": outputs["wrapper"].returncode,
                "stock_bytes": len(stock_out),
                "wrapper_bytes": len(wrapper_out),
            }
            if not identical:
                record["first_difference"] = difference
                # Only on mismatch, and truncated: these are SDF blocks.
                record["stock_head"] = stock_out[:400].decode(
                    "utf-8", "replace"
                )
                record["wrapper_head"] = wrapper_out[:400].decode(
                    "utf-8", "replace"
                )
                record["wrapper_stderr_tail"] = outputs["wrapper"].stderr[
                    -400:
                ].decode("utf-8", "replace")
            records.append(record)
    return records


def launch_wave(
    smiles: list[str],
    work_dir: Path,
    dockenv: Path,
    cxcalc_exe: Optional[str],
    ligbuild_timeout: int,
    call_timeout: int,
) -> tuple[list[CallResult], dict[str, float], dict[str, float], float]:
    """Build every molecule in ``smiles`` concurrently, one call per molecule.

    Mirrors ``Dock3Oracle._dock3_score``'s ligbuild stage: a private directory
    per call, a one-line ``.smi`` file, and ``bash -c 'source <dockenv> &&
    ligbuild ...'`` with the output directory's parent as the working
    directory.
    """
    work_dir.mkdir(parents=True, exist_ok=True)

    processes: list[tuple[int, subprocess.Popen, Path, float]] = []
    parameters: dict[str, object] = {"verbose": 1, "timeout": ligbuild_timeout}
    if cxcalc_exe is not None:
        parameters["cxcalc_exe"] = cxcalc_exe

    before_cpu = CpuSnapshot.read()
    before_rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
    wave_start = time.monotonic()

    for index, one_smiles in enumerate(smiles):
        call_dir = work_dir / f"call_{index:04d}"
        out_dir = call_dir / "ligbuild_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        smi_file = call_dir / "lig.smi"
        smi_file.write_text(f"{one_smiles} lig\n")
        parms_file = call_dir / "custom_parms.json"
        parms_file.write_text(json.dumps(parameters))

        command = (
            f'source "{dockenv}" && '
            f'ligbuild "{smi_file}" "{out_dir}" "{parms_file}"'
        )
        stdout_file = (call_dir / "stdout.log").open("wb")
        stderr_file = (call_dir / "stderr.log").open("wb")
        process = subprocess.Popen(
            ["bash", "-c", command],
            cwd=call_dir,
            stdout=stdout_file,
            stderr=stderr_file,
        )
        processes.append((index, process, call_dir, time.monotonic()))

    results: list[CallResult] = []
    deadline = wave_start + call_timeout
    for index, process, call_dir, started in processes:
        remaining = max(0.0, deadline - time.monotonic())
        timed_out = False
        try:
            returncode: Optional[int] = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            try:
                returncode = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                returncode = None
        wall = time.monotonic() - started
        # ligbuild commonly exits non-zero after a successful build (its
        # db2_outputs cleanup races), so the artifact is the success test,
        # exactly as Dock3Oracle._run_ligbuild does it.
        tgz_found = any(call_dir.rglob("*.tgz"))
        results.append(
            CallResult(
                index=index,
                wall_s=round(wall, 1),
                returncode=returncode,
                timed_out=timed_out,
                tgz_found=tgz_found,
            )
        )

    wave_wall = time.monotonic() - wave_start
    after_cpu = CpuSnapshot.read()
    after_rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
    node_cpu = after_cpu.since(before_cpu)
    child_cpu = {
        "user_s": round(after_rusage.ru_utime - before_rusage.ru_utime, 1),
        "system_s": round(after_rusage.ru_stime - before_rusage.ru_stime, 1),
    }
    return results, node_cpu, child_cpu, wave_wall


def summarize(
    arm: str,
    concurrency: int,
    results: list[CallResult],
    node_cpu: dict[str, float],
    child_cpu: dict[str, float],
    wave_wall: float,
) -> dict:
    walls = sorted(result.wall_s for result in results)
    successes = sum(1 for result in results if result.tgz_found)
    succeeded_walls = [r.wall_s for r in results if r.tgz_found]
    return {
        "arm": arm,
        "concurrency": concurrency,
        "succeeded": successes,
        "attempted": len(results),
        "timed_out": sum(1 for result in results if result.timed_out),
        "wave_wall_s": round(wave_wall, 1),
        "call_wall_median_s": round(statistics.median(walls), 1) if walls else None,
        "call_wall_max_s": walls[-1] if walls else None,
        "succeeded_wall_median_s": (
            round(statistics.median(succeeded_walls), 1) if succeeded_walls else None
        ),
        "node_cpu": node_cpu,
        "node_system_s_per_call": round(node_cpu["system_s"] / len(results), 1),
        "node_user_s_per_call": round(node_cpu["user_s"] / len(results), 1),
        "child_cpu": child_cpu,
        "calls": [asdict(result) for result in results],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--smiles-csv", type=Path, required=True)
    parser.add_argument("--smiles-column", default="SMILE")
    parser.add_argument(
        "--concurrency",
        default="24,48,96,192",
        help="Comma-separated wave sizes, run in the order given.",
    )
    parser.add_argument(
        "--arms",
        default="stock,wrapper",
        help="Comma-separated subset of stock,wrapper.",
    )
    parser.add_argument(
        "--dockenv", type=Path, default=Path("/home/ethankrz/dock/dockenv_nibi.sh")
    )
    parser.add_argument(
        "--wrapper", type=Path, default=Path("/home/ethankrz/dock/cxcalc_fast")
    )
    parser.add_argument(
        "--stock-cxcalc",
        default=(
            "/project/def-mailhoto/soft/software/freechem-19.15.r4/bin/cxcalc"
        ),
    )
    parser.add_argument("--ligbuild-timeout", type=int, default=150)
    parser.add_argument(
        "--call-timeout",
        type=int,
        default=300,
        help="Wall-clock cap per wave, matching NIBI_LIGBUILD_SCALING.md.",
    )
    parser.add_argument("--equivalence-molecules", type=int, default=3)
    parser.add_argument("--skip-equivalence", action="store_true")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Default: $SLURM_TMPDIR/cxcalc_bench (node-local).",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep per-call directories for debugging (they are large).",
    )
    args = parser.parse_args()

    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir is None:
        raise SystemExit(
            "No $SLURM_TMPDIR: this must run inside a Slurm job, not on a "
            "login node. ligbuild is a heavy parallel workload."
        )
    work_root = args.work_dir or Path(slurm_tmpdir) / "cxcalc_bench"

    if not args.wrapper.exists():
        raise SystemExit(f"wrapper not found: {args.wrapper}")
    if not os.access(args.wrapper, os.X_OK):
        raise SystemExit(f"wrapper is not executable: {args.wrapper}")

    concurrencies = [int(value) for value in args.concurrency.split(",") if value]
    arms = [value.strip() for value in args.arms.split(",") if value.strip()]
    for arm in arms:
        if arm not in ("stock", "wrapper"):
            raise SystemExit(f"unknown arm {arm!r}")

    smiles = read_smiles(args.smiles_csv, args.smiles_column, max(concurrencies))
    print(
        f"Loaded {len(smiles)} distinct SMILES from {args.smiles_csv}", flush=True
    )

    report: dict[str, object] = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.uname().nodename,
        "cpu_count": os.cpu_count(),
        "cpus_on_task": len(os.sched_getaffinity(0)),
        "arms": arms,
        "concurrencies": concurrencies,
        "ligbuild_timeout": args.ligbuild_timeout,
        "call_timeout": args.call_timeout,
        "wrapper": str(args.wrapper),
        "stock_cxcalc": args.stock_cxcalc,
        "smiles_csv": str(args.smiles_csv),
    }

    if not args.skip_equivalence:
        print("Phase 1: cxcalc equivalence check", flush=True)
        equivalence = run_equivalence_check(
            smiles[: args.equivalence_molecules],
            args.dockenv,
            args.wrapper,
            args.stock_cxcalc,
            timeout=args.call_timeout,
        )
        report["equivalence"] = equivalence
        mismatches = [record for record in equivalence if not record["identical"]]
        for record in equivalence:
            print(
                f"  molecule {record['smiles_index']} {record['stage']}: "
                f"identical={record['identical']} "
                f"stock={record['stock_bytes']}B "
                f"wrapper={record['wrapper_bytes']}B",
                flush=True,
            )
        if mismatches:
            report["verdict"] = "equivalence failed; ladder not run"
            args.out.write_text(json.dumps(report, indent=2))
            print(
                f"\n{len(mismatches)} mismatch(es). The wrapper does not "
                f"reproduce the stock launcher, so the scaling comparison "
                f"would be meaningless. Wrote {args.out}",
                file=sys.stderr,
            )
            return 1
        print("  all identical\n", flush=True)

    print("Phase 2: warmup (one serial stock call)", flush=True)
    warmup_results, _, _, warmup_wall = launch_wave(
        smiles[:1],
        work_root / "warmup",
        args.dockenv,
        cxcalc_exe=None,
        ligbuild_timeout=args.ligbuild_timeout,
        call_timeout=args.call_timeout,
    )
    report["warmup"] = {
        "wall_s": round(warmup_wall, 1),
        "tgz_found": warmup_results[0].tgz_found,
        "returncode": warmup_results[0].returncode,
    }
    print(
        f"  {round(warmup_wall, 1)}s, tgz_found={warmup_results[0].tgz_found}\n",
        flush=True,
    )
    if not args.keep_work_dir:
        shutil.rmtree(work_root / "warmup", ignore_errors=True)

    print("Phase 3: scaling ladder", flush=True)
    cells: list[dict] = []
    for arm in arms:
        cxcalc_exe = str(args.wrapper) if arm == "wrapper" else None
        for concurrency in concurrencies:
            print(f"  {arm} x{concurrency} ...", end=" ", flush=True)
            wave_dir = work_root / f"{arm}_{concurrency}"
            results, node_cpu, child_cpu, wave_wall = launch_wave(
                smiles[:concurrency],
                wave_dir,
                args.dockenv,
                cxcalc_exe=cxcalc_exe,
                ligbuild_timeout=args.ligbuild_timeout,
                call_timeout=args.call_timeout,
            )
            cell = summarize(
                arm, concurrency, results, node_cpu, child_cpu, wave_wall
            )
            cells.append(cell)
            print(
                f"{cell['succeeded']}/{cell['attempted']} ok, "
                f"median {cell['call_wall_median_s']}s, "
                f"sys {cell['node_system_s_per_call']}s/call, "
                f"iowait {node_cpu['iowait_s']}s",
                flush=True,
            )
            # Written after every cell: a job that hits its time limit in a
            # later cell still leaves the earlier ones on disk.
            report["cells"] = cells
            args.out.write_text(json.dumps(report, indent=2))
            if not args.keep_work_dir:
                shutil.rmtree(wave_dir, ignore_errors=True)

    print(f"\nWrote {args.out}", flush=True)
    print(
        f"{'arm':9s} {'N':>4s} {'ok':>8s} {'median':>8s} "
        f"{'sys/call':>9s} {'iowait':>8s}",
        flush=True,
    )
    for cell in cells:
        print(
            f"{cell['arm']:9s} {cell['concurrency']:>4d} "
            f"{cell['succeeded']:>4d}/{cell['attempted']:<3d} "
            f"{str(cell['call_wall_median_s']):>8s} "
            f"{cell['node_system_s_per_call']:>9.1f} "
            f"{cell['node_cpu']['iowait_s']:>8.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
