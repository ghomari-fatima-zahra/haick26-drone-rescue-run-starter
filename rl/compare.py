"""Paired comparison of agent folders against a reference agent, map by map (fair ruler).

    .venv/Scripts/python rl/compare.py --ref C:/Users/DELL/rr_runs/pnn_e_full/agent_v8_reference \
        C:/Users/DELL/rr_runs/pnn_e_full/best_agent --sets fresh_select --procs 18 --save rows_select.json

Every agent flies the SAME maps (official evaluate_one steps, rl.evaluate.run_job_detailed). For each agent
it prints mean J and the paired difference to the reference: mean diff, standard error sd(diff)/sqrt(n),
z = diff / SE, and how many maps flipped worse / better (feasible <-> infeasible). Negative diff = better.
A map that fails for any agent with a map-generation error is dropped for all agents.
--load reuses rows saved by an earlier --save (same agent path + set: no re-flying).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _job(args):
    from rl.evaluate import run_job_detailed
    return run_job_detailed(*args)


def paired(ref_rows: list[dict], rows: list[dict]) -> dict:
    """Paired statistics of rows minus ref_rows (same maps, same order)."""
    diffs = [b["J"] - a["J"] for a, b in zip(ref_rows, rows)]
    n = len(diffs)
    mean = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    out = {"maps": n, "mean_J": statistics.fmean(r["J"] for r in rows),
           "ref_J": statistics.fmean(r["J"] for r in ref_rows), "diff": mean, "se": se,
           "z": mean / se if se > 0 else 0.0,
           "flips_worse": sum(a["feasible"] and not b["feasible"] for a, b in zip(ref_rows, rows)),
           "flips_better": sum(b["feasible"] and not a["feasible"] for a, b in zip(ref_rows, rows)),
           "feasible": sum(r["feasible"] for r in rows) / n, "errors": sum(1 for r in rows if r.get("error")),
           "max_act_ms": max(r.get("max_act_ms", 0.0) for r in rows)}
    for d in ("easy", "medium", "hard"):
        idx = [i for i, r in enumerate(rows) if r["difficulty"] == d]
        if idx:
            out[f"J_{d}"] = statistics.fmean(rows[i]["J"] for i in idx)
            out[f"diff_{d}"] = statistics.fmean(diffs[i] for i in idx)
    return out


def _gen_error(row: dict) -> bool:
    return "MapGeneration" in row.get("error", "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agents", nargs="*", help="agent folders (each with agent.py)")
    parser.add_argument("--ref", required=True, help="reference agent folder (e.g. Agent v8)")
    parser.add_argument("--sets", default="fresh_select")
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--save", type=Path, default=None, help="write all rows to this JSON file")
    parser.add_argument("--load", type=Path, action="append", default=[], help="reuse rows from a --save file")
    args = parser.parse_args()
    from rl.evaluate import eval_seeds

    seeds = eval_seeds(args.sets)
    cache: dict[str, list[dict]] = {}
    for f in args.load:
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("sets") == args.sets:
            cache.update(data["rows"])
    names = [args.ref] + list(args.agents)
    for a in names:
        if not (Path(a) / "agent.py").is_file():
            raise SystemExit(f"no agent.py in {a}")
    keys = [str(Path(a).resolve()) for a in names]
    todo = [k for k in dict.fromkeys(keys) if k not in cache]
    if todo:
        with get_context("spawn").Pool(args.procs) as pool:
            for k in todo:
                cache[k] = pool.map(_job, [(str(Path(k) / "agent.py"), s, d) for s, d in seeds])
                print(f"scored {k} on {len(seeds)} maps", file=sys.stderr, flush=True)
    if args.save:
        args.save.write_text(json.dumps({"sets": args.sets, "rows": cache}, indent=0), encoding="utf-8")

    keep = [i for i in range(len(seeds)) if not any(_gen_error(cache[k][i]) for k in set(keys))]
    dropped = len(seeds) - len(keep)
    ref_rows = [cache[keys[0]][i] for i in keep]
    print(f"set {args.sets}: {len(keep)} maps (dropped {dropped} map-generation failures); "
          f"reference {names[0]}")
    print(f"{'agent':60s} {'mean J':>7s} {'diff':>7s} {'SE':>6s} {'z':>6s} {'worse':>5s} {'better':>6s} "
          f"{'feas':>5s} {'easy':>6s} {'med':>6s} {'hard':>6s} {'err':>3s} {'act ms':>6s}")
    results = {}
    for name, k in zip(names, keys):
        rows = [cache[k][i] for i in keep]
        r = paired(ref_rows, rows)
        results[name] = r
        print(f"{name[-60:]:60s} {r['mean_J']:7.4f} {r['diff']:+7.4f} {r['se']:6.4f} {r['z']:+6.2f} "
              f"{r['flips_worse']:5d} {r['flips_better']:6d} {r['feasible']:5.0%} {r.get('J_easy', 0):6.3f} "
              f"{r.get('J_medium', 0):6.3f} {r.get('J_hard', 0):6.3f} {r['errors']:3d} {r['max_act_ms']:6.1f}")
    print("JSON " + json.dumps({n: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
                                for n, r in results.items()}))


if __name__ == "__main__":
    main()
