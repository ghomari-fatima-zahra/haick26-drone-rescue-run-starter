"""Overnight chain of progressive training stages (pure RL, pure J-now reward, failed-map replay).

    .venv/Scripts/python -u rl/chain.py --out C:/Users/DELL/rr_runs/chain --start-run C:/Users/DELL/rr_runs/pnn_h1

Each stage is one rl/train_progressive.py run, chosen on the 300 fresh_select maps. It starts from the BEST
agent so far (its checkpoint, same network, critic kept) or, for a new network size, from Agent v8 itself
(column 2 = 0, Stage 0 identity check, critic warm-up). A stage is KEPT only if (1) its best fresh_select J is
lower than the best so far AND (2) on 300 other maps (fresh_check) it beats the best so far, map by map:
paired diff <= -0.02 or z <= -2. Rule 2 stops a lucky fresh_select score (the best of many evals on the same
maps) from being kept: a bad or merely lucky stage can never replace a good one. A gamma change gets a fresh critic
(the critic's values depend on gamma); the reward never changes.

At the end the best agent is compared with Agent v8, map by map (rl/compare.py), on fresh_select, on
fresh_confirm2 (300 maps never looked at before) and on holdout2, and report.md says whether the upload rule
holds. Nothing is packaged here: rl/promote.py replaces submission/ and dist/submission.zip (the upload file),
so packaging is done by hand in the morning.
Stop after the current stage: create <out>/STOP (the running stage can be stopped with <stage>/STOP).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable                         # the same Python (Windows .venv or Linux)
PROCS = 18                                  # scoring processes (set from --workers)
RR_RUNS = os.environ.get("RR_RUNS", "C:/Users/DELL/rr_runs").replace("\\", "/")   # run folder (other PC: set RR_RUNS)
V8_REF = f"{RR_RUNS}/agent_v8_ref"          # the uploaded v8 ZIP, extracted
V8_SELECT_ROWS = f"{RR_RUNS}/compare/baseline_fresh_select.json"

# name, minutes, start ("best" or "v8"), and train_progressive options. hidden / gamma not given = the best's.
# 2026-12-18 17:00, user-approved "bolder" plan: the fresh_check gate now throws away bad or lucky stages, so
# the stages take bigger steps (lr-col x2.5), a weaker pull back to v8 (kl x1/4) and more failed-map replay (0.5).
STAGES = [
    dict(name="s1_bold128", minutes=110, start="best", lr_col=1.5e-4, kl=0.05, replay=0.5),
    dict(name="s2_gru256", minutes=150, start="v8", hidden=256, gamma=1.0, lr_col=1.5e-4, kl=0.05, replay=0.5),
    dict(name="s3_gamma999", minutes=120, start="best", gamma=0.999, lr_col=1e-4, kl=0.05, replay=0.5),
    dict(name="s4_unfreeze", minutes=120, start="best", lr_col=1e-4, kl=0.05, lr_base=1e-5, unfreeze_after=20,
         replay=0.5),
    dict(name="s5_cont", minutes=120, start="best", lr_col=1e-4, kl=0.05, replay=0.5),
    dict(name="s6_polish", minutes=90, start="best", lr_col=4e-5, kl=0.1, replay=0.3),
]
# Stages for a SECOND computer (--stages p2_...): a different experiment, so the two PCs never repeat each other.
EXTRA_STAGES = [
    # 2026-12-18 18:05 midnight plan: the most different idea first (bigger memory, from v8), moderate steps.
    dict(name="d2_gru256", minutes=150, start="v8", hidden=256, gamma=1.0, lr_col=1e-4, kl=0.1, replay=0.5),
    dict(name="p2_gru256_g999", minutes=180, start="v8", hidden=256, gamma=0.999, lr_col=1.5e-4, kl=0.05, replay=0.5),
    dict(name="p2_cont", minutes=150, start="best", lr_col=1e-4, kl=0.05, replay=0.5),
    dict(name="p2_unfreeze", minutes=150, start="best", lr_col=1e-4, kl=0.05, lr_base=1e-5, unfreeze_after=20,
         replay=0.5),
    dict(name="p2_polish", minutes=120, start="best", lr_col=4e-5, kl=0.1, replay=0.3),
]
CHECK_DIFF, CHECK_Z = -0.02, -2.0
EARLY_STOP_DIFF = 0.03     # stop a stage early when its last 2 fresh_select scores are both > start + this
MIN_STAGE_MINUTES = 40     # with --deadline: no new stage with less time than this left       # second opinion on fresh_check: paired diff or z vs the best so far
COMMON = ["--envs-per-worker", "2", "--eval-sets", "fresh_select", "--eval-minutes", "20",
          "--mix", "0.25,0.35,0.40"]


def run_best(run: Path) -> dict | None:
    """The best fresh_select result of a train_progressive run, with what is needed to continue it."""
    best = run / "best.json"
    if not best.is_file() or not (run / "best.pt").is_file():
        return None
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if cfg.get("eval_sets") != "fresh_select":
        raise SystemExit(f"{run} was not chosen on fresh_select: its J cannot be compared")
    rec = json.loads(best.read_text(encoding="utf-8"))
    return {"run": str(run), "ckpt": str(run / "best.pt"), "agent": str(run / "best_agent"), "J": float(rec["mean_J"]),
            "tag": rec["tag"], "hidden": int(cfg["hidden"]), "gamma": float(cfg["gamma"])}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start-run", type=Path, required=True, help="train_progressive run chosen on fresh_select")
    p.add_argument("--only-final", action="store_true", help="skip training: final comparison of state.json's best")
    p.add_argument("--workers", type=int, default=18, help="simulator processes (about: logical CPU threads - 2)")
    p.add_argument("--stages", default="", help="comma list of stage names (default: STAGES; second PC: p2_...)")
    p.add_argument("--seed-base", type=int, default=31, help="use a different value on another PC")
    p.add_argument("--no-final", action="store_true",
                   help="do not run the final check (keeps fresh_confirm2 unused; second PC)")
    p.add_argument("--until-plateau", type=int, default=2,
                   help="after the listed stages, keep adding stages from the best agent until this many stages in a "
                        "row are not kept (the model has stopped improving); 0 = only the listed stages")
    p.add_argument("--max-hours", type=float, default=24.0, help="no new stage after this many hours (this launch)")
    p.add_argument("--deadline", default="", help="HH:MM: training ends by then (stage minutes are cut to fit, no new "
                                                  "stage with < 40 min left), then the final check")
    args = p.parse_args()
    deadline = None
    if args.deadline:
        import datetime as _dt
        hh, mm = (int(x) for x in args.deadline.split(":"))
        now = _dt.datetime.now()
        d = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        deadline = (d if d > now else d + _dt.timedelta(days=1)).timestamp()
    global PROCS
    PROCS = args.workers
    by_name = {st["name"]: st for st in STAGES + EXTRA_STAGES}
    stages = [by_name[n.strip()] for n in args.stages.split(",") if n.strip()] if args.stages else STAGES
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # stay awake between stages too
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    log_file = out / "chain.log"

    def log(text: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
    else:
        start = run_best(args.start_run)
        if start is None:
            raise SystemExit(f"no best.json in {args.start_run}")
        state = {"best": start, "done": [], "history": [dict(stage="start", **start, kept=True)]}
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    state["launches"] = state.get("launches", 0) + 1     # a relaunch draws new seeds (no repeat of a stopped run)
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    log(f"Chain start (launch {state['launches']}): best so far {state['best']['J']:.4f} "
        f"({state['best']['run']} {state['best']['tag']})")

    t_launch = time.time()

    def not_kept_streak() -> int:
        n = 0
        for h in reversed(state["history"]):
            if h.get("kept"):
                break
            n += 1
        return n

    def minutes_left() -> float:
        return (deadline - time.time()) / 60 if deadline else float("inf")

    def stage_at(i: int) -> dict | None:
        """The listed stages, then "until well trained": more stages from the best agent while it still improves."""
        if i < len(stages):
            return stages[i]
        if args.until_plateau <= 0 or args.only_final:
            return None
        if not_kept_streak() >= args.until_plateau:
            log(f"Plateau: the last {not_kept_streak()} stages did not beat the best: training is finished")
            return None
        if (time.time() - t_launch) / 3600 >= args.max_hours:
            log(f"--max-hours {args.max_hours:g} reached: no new stage")
            return None
        k = i - len(stages) + 1
        if k % 2:
            return dict(name=f"auto{k:02d}_cont", minutes=120, start="best", lr_col=1e-4, kl=0.05, replay=0.5)
        return dict(name=f"auto{k:02d}_polish", minutes=90, start="best", lr_col=4e-5, kl=0.1, replay=0.3)

    i = -1
    while True:
        i += 1
        st = stage_at(i)
        if st is None:
            break
        if args.only_final or st["name"] in state["done"]:
            continue
        if (out / "STOP").exists():
            log("STOP file: no more stages")
            break
        if minutes_left() - 5 < MIN_STAGE_MINUTES:
            log(f"Deadline {args.deadline}: {minutes_left():.0f} min left, no new stage")
            break
        best = state["best"]
        minutes = min(st["minutes"], minutes_left() - 5)
        hidden = st.get("hidden", best["hidden"])
        gamma = st.get("gamma", best["gamma"])
        run = out / st["name"]
        cmd = [PY, "-u", "rl/train_progressive.py", "--out", str(run), "--minutes", f"{minutes:.0f}", *COMMON,
               "--seed", str(args.seed_base + 10 * i + 1000 * state["launches"]), "--workers", str(args.workers), "--hidden", str(hidden), "--gamma", str(gamma),
               "--lr-col", str(st["lr_col"]), "--kl-v8-coef", str(st["kl"]),
               "--replay-share", str(st.get("replay", 0.3))]
        if st["start"] == "best":
            if hidden != best["hidden"]:
                raise SystemExit(f"stage {st['name']}: cannot start from a {best['hidden']}-unit network")
            cmd += ["--init", best["ckpt"]]
            if gamma != best["gamma"]:
                cmd += ["--fresh-critic"]          # the critic's values depend on gamma: learn them again
        if st.get("lr_base"):
            cmd += ["--lr-base", str(st["lr_base"]), "--unfreeze-after", str(st.get("unfreeze_after", 0))]
        log(f"Stage {st['name']}: {' '.join(cmd[2:])}")
        (out / f"{st['name']}.console.log").write_text("", encoding="utf-8")
        code = run_with_early_stop(cmd, run, st["name"], out, log)
        result = run_best(run)
        if result is None:
            kept = False
            log(f"Stage {st['name']} ended with code {code} and no result: skipped")
            state["history"].append(dict(stage=st["name"], kept=False, error=f"exit {code}, no result"))
        else:
            check = second_opinion(result["agent"], best["agent"], st["name"], out)
            select_ok = code == 0 and result["J"] < best["J"]
            check_ok = check["diff"] <= CHECK_DIFF or check["z"] <= CHECK_Z
            kept = bool(select_ok and check_ok)
            log(f"Stage {st['name']} (exit {code}): fresh_select best {result['J']:.4f} at {result['tag']} vs best "
                f"so far {best['J']:.4f} ({'lower' if select_ok else 'NOT lower'}); fresh_check paired vs best so far: "
                f"{check['mean_J']:.4f} vs {check['ref_J']:.4f}, diff {check['diff']:+.4f}, z {check['z']:+.2f}, "
                f"flips worse {check['flips_worse']} / better {check['flips_better']} "
                f"({'passes' if check_ok else 'FAILS'} diff <= {CHECK_DIFF} or z <= {CHECK_Z}) "
                f"-> {'KEPT (new best)' if kept else 'not kept'}")
            state["history"].append(dict(stage=st["name"], **result, kept=kept,
                                         check={k: check[k] for k in ("mean_J", "ref_J", "diff", "z", "flips_worse",
                                                                      "flips_better", "errors")}))
            if kept:
                state["best"] = result
        state["done"].append(st["name"])
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    if Path(state["best"]["run"]).resolve() == args.start_run.resolve() and not args.only_final:
        log("No stage beat the start agent: final check skipped (fresh_confirm2 stays unused); v8 stays the upload")
        return 0
    if args.no_final:
        log(f"No final check (--no-final): best {state['best']['J']:.4f} at {state['best']['agent']}")
        return 0
    final(state["best"], out, log)
    return 0


def stage_scores(run: Path) -> list[float]:
    """fresh_select mean J of every evaluation of a running stage, in order (the first one is its start)."""
    import csv
    f = run / "eval.csv"
    if not f.is_file():
        return []
    with f.open(encoding="utf-8") as fh:
        return [float(r["mean_J"]) for r in csv.DictReader(fh)]


def run_with_early_stop(cmd: list[str], run: Path, name: str, out: Path, log, poll: float = 30.0) -> int:
    """Run one stage. If its last 2 fresh_select scores are both worse than its start by more than
    EARLY_STOP_DIFF, ask the stage to stop (its own STOP file: final evaluation, clean exit), so the next
    stage can start. Never the chain's STOP file."""
    console = out / f"{name}.console.log"
    with console.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        asked = False
        while proc.poll() is None:
            time.sleep(poll)
            scores = stage_scores(run)
            if not asked and len(scores) >= 3 and min(scores[-2:]) > scores[0] + EARLY_STOP_DIFF:
                asked = True
                (run / "STOP").touch()
                line = (f"- {time.strftime('%H:%M')} seen: {name} fresh_select {scores[0]:.4f} -> "
                        f"{' -> '.join(f'{x:.4f}' for x in scores[1:])} / changed: stage STOP file (stops after its "
                        f"final eval), next stage starts / why: last 2 scores worse than the start by > "
                        f"{EARLY_STOP_DIFF}")
                log("Early stop: " + line[2:])
                with (out / "fixes.md").open("a", encoding="utf-8") as fx:
                    fx.write(line + "\n")
        return proc.returncode


def second_opinion(agent: str, best_agent: str, name: str, out: Path) -> dict:
    """Paired fresh_check comparison of a stage's best agent against the best agent so far (rows of earlier
    checks are reused, so the best so far is flown only once)."""
    earlier = sorted(str(f) for f in out.glob("check_*.json"))
    return compare(agent, "fresh_check", out, earlier, ref=best_agent, save=out / f"check_{name}.json",
                   text_file=out / f"check_{name}.txt")


def compare(agent: str, sets: str, out: Path, load: list[str], ref: str = V8_REF, save: Path | None = None,
            text_file: Path | None = None) -> dict:
    cmd = [PY, "rl/compare.py", "--ref", ref, agent, "--sets", sets, "--procs", str(PROCS),
           "--save", str(save or out / f"rows_{sets}.json")]
    for f in load:
        cmd += ["--load", f]
    text = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    (text_file or out / f"compare_{sets}.txt").write_text(text, encoding="utf-8")
    line = next(l for l in text.splitlines() if l.startswith("JSON "))
    return json.loads(line[5:])[agent]


def final(best: dict, out: Path, log) -> None:
    agent = best["agent"]
    log(f"Final comparison with Agent v8: {agent} (fresh_select {best['J']:.4f})")
    res = {"fresh_select": compare(agent, "fresh_select", out, [V8_SELECT_ROWS]),
           "fresh_confirm2": compare(agent, "fresh_confirm2", out, []),
           "holdout2": compare(agent, "holdout2", out, [])}
    rule = {
        "1 fresh_select z <= -2": res["fresh_select"]["z"] <= -2,
        "2 fresh_confirm2 diff < 0": res["fresh_confirm2"]["diff"] < 0,
        "3 holdout2 not worse by > 0.02": res["holdout2"]["diff"] <= 0.02,
        "4 no errors, slowest decision < 500 ms": all(r["errors"] == 0 and r["max_act_ms"] < 500 for r in res.values()),
    }
    passed = all(rule.values())
    lines = [f"# Overnight chain report ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Best agent: `{agent}` (chosen on fresh_select)", "",
             "| maps | v8 J | new J | diff | z | flips worse | flips better | errors | slowest ms |",
             "|---|---|---|---|---|---|---|---|---|"]
    for sets, r in res.items():
        lines.append(f"| {sets} ({r['maps']}) | {r['ref_J']:.4f} | {r['mean_J']:.4f} | {r['diff']:+.4f} | "
                     f"{r['z']:+.2f} | {r['flips_worse']} | {r['flips_better']} | {r['errors']} | {r['max_act_ms']:.0f} |")
    lines += ["", "Upload rule:"] + [f"- {k}: {'yes' if v else 'NO'}" for k, v in rule.items()]
    lines += ["", f"**Verdict: {'the new agent passes: package it with rl/promote.py' if passed else 'v8 stays the upload'}**"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"best": best, "results": res, "rule": rule, "passed": passed},
                                                indent=2), encoding="utf-8")
    log("Report written: " + str(out / "report.md") + (" -> PASSES the upload rule" if passed else " -> v8 stays"))
    log("Chain done.")


if __name__ == "__main__":
    raise SystemExit(main())
