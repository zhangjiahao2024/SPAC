"""
Run one SPAC phase for the four CF models using all allocated CPU cores.

Step 1  one process per model: Stage-I elites (reused if present), all priors, slim inputs.
Step 2  models x shards worker processes, each running a disjoint share of the
        (trajectory, seed, arm) runs with 1 numba thread (MOEA/D and the Python-side
        work are single-threaded, so process-level parallelism is what scales).
Extra arguments are forwarded to run_spac.py (e.g. --budget 500 --max-traj 2 for a test).
Already finished run files are skipped, so the launcher can be restarted at any time.
"""
from pathlib import Path
import argparse
import concurrent.futures
import os
import subprocess
import sys
import time

HERE = Path(__file__).with_name("run_spac.py")


def launch(cmd, log, threads):
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMBA_NUM_THREADS=str(threads))
    with open(log, "a") as f:
        return subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", type=int, choices=[1, 2, 3, 4], required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--prep", required=True)
    p.add_argument("--models", nargs="+", default=["idm", "ghr", "gipps", "ovm"])
    p.add_argument("--threads", type=int, default=1, help="numba threads per worker")
    p.add_argument("--shards", type=int, default=0, help="workers per model (0 = use all CPUs)")
    p.add_argument("--reserve", type=int, default=2, help="cores left free")
    args, extra = p.parse_known_args()
    root = Path(args.root)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    shards = args.shards or max(1, (ncpu - args.reserve) // (len(args.models) * args.threads))
    base = [sys.executable, "-u", str(HERE), "--phase", str(args.phase), "--prep", args.prep, "--root", str(root)] + extra
    t0 = time.monotonic()

    print(f"CPUs available {ncpu}; models {len(args.models)}; shards per model {shards}; "
          f"threads per worker {args.threads}; workers {len(args.models) * shards}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.models)) as pool:
        futs = {pool.submit(launch, base + ["--cfm", m, "--prepare-only", "--threads", "1"],
                            logs / f"spac_phase{args.phase}_{m}_prepare.log", 1): m for m in args.models}
        bad = [futs[f] for f in concurrent.futures.as_completed(futs) if f.result()]
    if bad:
        raise RuntimeError(f"preparation failed for {bad}; see logs/*_prepare.log")
    print("PREPARATION COMPLETE", round(time.monotonic() - t0), "s", flush=True)

    jobs = [(m, i) for i in range(shards) for m in args.models]
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futs = {pool.submit(launch, base + ["--cfm", m, "--shard", str(i), "--nshards", str(shards), "--threads", str(args.threads)],
                            logs / f"spac_phase{args.phase}_{m}_s{i:02d}.log", args.threads): (m, i)
                for m, i in jobs}
        for f in concurrent.futures.as_completed(futs):
            m, i = futs[f]
            if f.result():
                failures.append((m, i))
                print("SHARD FAILED", m, i, flush=True)
    if failures:
        raise RuntimeError(f"failed shards {failures}; rerun the same command to resume")
    print("PHASE", args.phase, "COMPLETE", round(time.monotonic() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
