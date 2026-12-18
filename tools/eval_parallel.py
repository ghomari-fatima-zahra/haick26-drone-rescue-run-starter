"""Fast local scoring: the official evaluate_one + official scorer, run on many maps in parallel.

Only the LiDAR is swapped for the bit-identical NumPy version (tools/fast_sim.py).

    python tools/eval_parallel.py --agent-file submission/agent.py --seed-set val
    python tools/eval_parallel.py --agent-file submission/agent.py --seed-set sample --workers 12 --tag v1

Prints one row per map, the mean J, per-difficulty means and the 3 worst maps,
and saves results/<tag>_<seed-set>.csv.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_AGENT_CLASS = None
_RAW = None
_MISSION = None


def _init(agent_file: str) -> None:
    global _AGENT_CLASS, _RAW, _MISSION
    sys.path.insert(0, str(ROOT))
    import tools.fast_sim  # noqa: F401  (patch LiDAR in this worker)
    import evaluate_local as ev

    _AGENT_CLASS = ev.load_agent(Path(agent_file))
    _RAW, _MISSION = ev.read_config()


def _run(job: tuple[int, str]) -> dict:
    import evaluate_local as ev

    seed, difficulty = job
    t0 = time.time()
    try:
        ok, score, status = ev.evaluate_one(_AGENT_CLASS, _RAW, _MISSION, seed, difficulty)
        error = ""
    except Exception as exc:  # an agent error counts as the official failure score
        ok, score, status, error = False, 2.0, "EXECUTION_ERROR", f"{type(exc).__name__}: {exc}"
    return dict(seed=seed, difficulty=difficulty, status=status, feasible=bool(ok), J=float(score),
                seconds=round(time.time() - t0, 1), error=error)


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import evaluate_local as ev

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent-file", type=Path, default=ROOT / "agent.py")
    parser.add_argument("--seed-set", choices=("sample", "val", "train"), default="val")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"))
    parser.add_argument("--max-seeds", type=int)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--tag", default=None, help="name for the CSV file (default: agent folder name)")
    args = parser.parse_args()

    seeds = ev.public_seeds(args.seed_set)
    if args.difficulty:
        seeds = [(s, d) for s, d in seeds if d == args.difficulty]
    if args.max_seeds is not None:
        seeds = seeds[: args.max_seeds]
    tag = args.tag or args.agent_file.resolve().parent.name

    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(args.workers, len(seeds)), initializer=_init, initargs=(str(args.agent_file.resolve()),)) as pool:
        rows = pool.map(_run, seeds, chunksize=1)

    print(f"Agent: {args.agent_file} | seed set: {args.seed_set} | maps: {len(rows)} | {time.time() - t0:.0f}s")
    print(f"{'Seed':>6} | {'Diff':<6} | {'Status':<22} | {'Feas':<5} | {'J':>7}")
    for r in rows:
        print(f"{r['seed']:>6} | {r['difficulty']:<6} | {r['status']:<22} | {str(r['feasible']):<5} | {r['J']:7.4f}"
              + (f"  ERROR {r['error']}" if r["error"] else ""))
    scores = [r["J"] for r in rows]
    print(f"Mean J: {statistics.fmean(scores):.4f}   Std J: {statistics.pstdev(scores):.4f}   "
          f"Feasibility: {sum(r['feasible'] for r in rows) / len(rows):.1%}")
    for d in ("easy", "medium", "hard"):
        sub = [r["J"] for r in rows if r["difficulty"] == d]
        if sub:
            feas = sum(r["feasible"] for r in rows if r["difficulty"] == d) / len(sub)
            print(f"  {d:<6} mean J {statistics.fmean(sub):.4f}  feasible {feas:.0%}  ({len(sub)} maps)")
    worst = sorted(rows, key=lambda r: -r["J"])[:3]
    print("Worst maps: " + ", ".join(f"{r['seed']} ({r['difficulty']}, {r['status']}, J={r['J']:.3f})" for r in worst))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{tag}_{args.seed_set}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
