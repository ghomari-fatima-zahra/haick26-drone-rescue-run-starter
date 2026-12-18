"""Train our drone policy with PPO (reinforcement learning, Stable-Baselines3).

10-minute test:
    .venv/Scripts/python -u rl/train.py --minutes 10 --out runs/sb3_smoke
Long run, continuing from a saved model:
    .venv/Scripts/python -u rl/train.py --minutes 120 --out runs/v1 --resume runs/sb3_smoke

What it does:
  1. Runs --workers copies of the official training environment in parallel, with our extra
     "warmer / colder" reward (rl/env.py) and easy maps first (curriculum).
  2. Trains a neural network (2 layers of 256, Tanh) with PPO.
  3. Every --eval-minutes it exports the network to NumPy, builds a complete submission folder and
     scores it on the 30 validation maps with the official evaluate_one + scorer. The best one
     (lowest mean J) is kept in <out>/best_agent/ (ready to copy into submission/).
Everything is logged in <out>/ (config.json, progress.csv, eval.csv, train.log) as proof of learning.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import deque
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# One math thread per process: 16 workers x 20 BLAS threads would fight for the CPU and waste RAM.
# (The trainer itself still uses --torch-threads for PyTorch.) Set before NumPy is imported.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
# Heavy imports (torch, Stable-Baselines3) live inside main(): worker processes re-import this file.


def curriculum_mix(progress: float) -> tuple[float, float, float]:
    """Share of easy / medium / hard training maps, by fraction of the run already done."""
    if progress < 0.15:
        return (1.0, 0.0, 0.0)
    if progress < 0.35:
        return (0.6, 0.4, 0.0)
    if progress < 0.55:
        return (0.4, 0.4, 0.2)
    return (1 / 3, 1 / 3, 1 / 3)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="run folder, e.g. runs/v1")
    p.add_argument("--minutes", type=float, default=10.0, help="wall-clock training budget")
    p.add_argument("--max-steps", type=int, default=0, help="optional step budget (0 = time only)")
    p.add_argument("--workers", type=int, default=16, help="worker processes (they also score)")
    p.add_argument("--envs-per-worker", type=int, default=2, help="environments in each worker process")
    p.add_argument("--eval-minutes", type=float, default=8.0, help="score on val every N minutes")
    p.add_argument("--eval-sets", default="val,sample", help="public seed sets scored at every evaluation")
    p.add_argument("--resume", type=Path, default=None, help="run folder to continue from (uses last_model.zip)")
    p.add_argument("--no-curriculum", action="store_true", help="all difficulties from the start")
    p.add_argument("--seed", type=int, default=0)
    # PPO
    p.add_argument("--n-steps", type=int, default=256, help="steps per environment per update")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--torch-threads", type=int, default=8, help="PyTorch threads for network updates")
    # Training reward (see rl/env.py)
    p.add_argument("--reward-mode", choices=("jnow", "official"), default="jnow",
                   help="jnow = official J paid when earned (sums to 2 - J); official = the official reward")
    p.add_argument("--shaping-scale", type=float, default=1.0, help="0 = no warmer / colder hint")
    p.add_argument("--per-meter", type=float, default=0.004, help="per meter of shorter mandatory tour")
    p.add_argument("--optional-per-meter", type=float, default=0.001)
    p.add_argument("--optional-site-value", type=float, default=0.1)
    p.add_argument("--damage-weight", type=float, default=0.5)
    p.add_argument("--altitude-weight", type=float, default=0.3)
    p.add_argument("--reserve-weight", type=float, default=0.0, help="hint cost for spending the last 15%% of battery")
    p.add_argument("--margin-weight", type=float, default=0.0,
                   help="hint cost when battery left < battery needed to hover until the end + margin buffer")
    p.add_argument("--margin-buffer", type=float, default=0.08, help="survival margin below which the cost applies")
    p.add_argument("--full-route", action="store_true", help="route hint through all 6 sites (v5)")
    p.add_argument("--battery-weight", type=float, default=0.5, help="hint value per unit of battery left")
    p.add_argument("--name-bonus", type=float, default=0.1, help="bonus when the served site was the selected one")
    p.add_argument("--official-share", type=float, default=0.25,
                   help="share of flights on the 75 official training maps (the rest: generated maps)")
    return p.parse_args()


class Tee:
    """Print to the console and to <out>/train.log."""

    def __init__(self, path: Path) -> None:
        self.file = path.open("a", encoding="utf-8")

    def __call__(self, text: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def main() -> int:
    args = parse_args()
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from rl.env import make_env
    from rl.evaluate import eval_seeds, summarize
    from rl.export import build_agent_dir, max_export_error
    from rl.vec import LightSubprocVecEnv

    torch.set_num_threads(args.torch_threads)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    log = Tee(out / "train.log")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    shaping = dict(
        reward_mode=args.reward_mode,
        scale=args.shaping_scale,
        per_meter=args.per_meter,
        optional_per_meter=args.optional_per_meter,
        optional_site_value=args.optional_site_value,
        damage_weight=args.damage_weight,
        altitude_weight=args.altitude_weight,
        battery_weight=args.battery_weight,
        full_route=args.full_route,
        reserve_weight=args.reserve_weight,
        margin_weight=args.margin_weight,
        margin_buffer=args.margin_buffer,
        name_bonus=args.name_bonus,
    )
    first_mix = (1 / 3, 1 / 3, 1 / 3) if args.no_curriculum else curriculum_mix(0.0)
    n_envs = args.workers * args.envs_per_worker
    env_fns = [
        partial(make_env, "train", rank=i, seed=args.seed, difficulty_mix=first_mix,
                official_share=args.official_share, **shaping)
        for i in range(n_envs)
    ]
    log(f"Starting {args.workers} worker processes x {args.envs_per_worker} environments (training + scoring) ...")
    seeds = eval_seeds(args.eval_sets)
    log(f"Scoring on {len(seeds)} maps ({args.eval_sets}) at every evaluation")
    workers = LightSubprocVecEnv(env_fns, envs_per_worker=args.envs_per_worker)
    venv = VecMonitor(workers)

    if args.resume is not None:
        venv = VecNormalize.load(str(args.resume / "vecnormalize.pkl"), venv)
        venv.training = True
        venv.gamma = args.gamma  # reward scaling must follow the (possibly new) discount
        model = PPO.load(
            str(args.resume / "last_model.zip"),
            env=venv,
            device="cpu",
            custom_objects={"learning_rate": args.lr, "n_steps": args.n_steps, "batch_size": args.batch_size,
                            "n_epochs": args.n_epochs, "gamma": args.gamma, "ent_coef": args.ent_coef},
        )
        log(f"Resumed from {args.resume} at {model.num_timesteps:,} steps")
    else:
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=args.gamma, clip_reward=10.0)
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            learning_rate=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(
                net_arch=dict(pi=[args.hidden, args.hidden], vf=[args.hidden, args.hidden]),
                activation_fn=torch.nn.Tanh,
                log_std_init=args.log_std_init,
            ),
            seed=args.seed,
            device="cpu",
            verbose=0,
        )
    model.set_logger(configure(str(out), ["csv"]))
    error = max_export_error(model)
    log(f"NumPy export check: largest difference from SB3 = {error:.2e} ({'OK' if error < 1e-4 else 'MISMATCH!'})")
    if error >= 1e-4:
        raise SystemExit("NumPy export does not match the trained network")

    eval_csv = out / "eval.csv"
    best_file = out / "best.json"
    best_j = json.loads(best_file.read_text())["mean_J"] if best_file.exists() else float("inf")

    class Monitor(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.t0 = time.time()
            self.start_steps = 0
            self.recent: deque = deque(maxlen=300)
            self.mix = None
            self.next_eval = self.t0 + args.eval_minutes * 60
            self.next_print = self.t0 + 60
            self.best_j = best_j

        def _on_training_start(self) -> None:
            self.start_steps = self.num_timesteps

        def _on_rollout_start(self) -> None:
            torch.set_num_threads(1)  # tiny batches while collecting flights

        def _on_rollout_end(self) -> None:
            torch.set_num_threads(args.torch_threads)  # big batches while updating the network

        def progress(self) -> float:
            by_time = (time.time() - self.t0) / (args.minutes * 60)
            by_steps = (self.num_timesteps - self.start_steps) / args.max_steps if args.max_steps else 0.0
            return min(1.0, max(by_time, by_steps))

        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done and "training_score" in info:
                    self.recent.append((info["training_score"], info["feasible"], info.get("n_served", 0),
                                        info.get("difficulty", "?"), info.get("episode_status", "?"),
                                        info.get("n_named", 0), info.get("n_mandatory_served", 0),
                                        info.get("mean_speed", 0.0), info.get("mean_altitude", 0.0)))
            progress = self.progress()
            if not args.no_curriculum:
                mix = curriculum_mix(progress)
                if mix != self.mix:
                    self.training_env.env_method("set_difficulty_mix", mix)
                    self.mix = mix
                    log(f"Curriculum at {self.num_timesteps:,} steps: easy/medium/hard = "
                        + "/".join(f"{m:.0%}" for m in mix))
            now = time.time()
            if now >= self.next_print:
                self.print_status()
                self.next_print = now + 60
                if (out / "STOP").exists():  # graceful stop: create the file <out>/STOP
                    (out / "STOP").unlink()
                    log("STOP file found: saving and scoring now.")
                    return False
            if now >= self.next_eval:
                self.evaluate()
                self.next_eval = time.time() + args.eval_minutes * 60
            return progress < 1.0

        def print_status(self) -> None:
            elapsed = time.time() - self.t0
            rate = (self.num_timesteps - self.start_steps) / max(elapsed, 1e-9)
            if self.recent:
                rows = list(self.recent)
                j = np.mean([r[0] for r in rows])
                feasible = np.mean([r[1] for r in rows])
                served = np.mean([r[2] for r in rows])
                named = sum(r[5] for r in rows) / max(1, sum(r[2] for r in rows))
                mandatory = np.mean([r[6] for r in rows])
                speed = np.mean([r[7] for r in rows])
                altitude = np.mean([r[8] for r in rows])
                statuses: dict[str, int] = {}
                for r in rows[-100:]:
                    statuses[r[4]] = statuses.get(r[4], 0) + 1
                ends = ", ".join(f"{k} {v}" for k, v in sorted(statuses.items(), key=lambda kv: -kv[1]))
                text = (f"train J {j:.3f} | feasible {feasible:.0%} | mandatory {mandatory:.2f}/2 | "
                        f"sites {served:.2f}/6 (named {named:.0%}) | {speed:.1f} m/s at {altitude:.1f} m | "
                        f"last 100 ended: {ends}")
            else:
                text = "no finished flight yet"
            log(f"{self.num_timesteps:>11,} steps | {rate:,.0f} steps/s | {elapsed / 60:5.1f} min | {text}")
            if self.recent:
                self.logger.record("rescue/train_J", float(j))
                self.logger.record("rescue/train_feasible", float(feasible))
                self.logger.record("rescue/train_served", float(served))
            self.logger.record("rescue/steps_per_s", float(rate))

        def evaluate(self) -> None:
            tag = f"step_{self.num_timesteps:010d}"
            agent_dir = build_agent_dir(self.model, out / "agents" / tag)
            self.model.save(str(out / "last_model.zip"))
            self.training_env.save(str(out / "vecnormalize.pkl"))
            t_eval = time.time()
            rows = workers.evaluate(agent_dir, seeds)
            summary = summarize(rows)
            summary["seconds"] = round(time.time() - t_eval, 1)
            record = {"steps": self.num_timesteps, "minutes": round((time.time() - self.t0) / 60, 1), **summary}
            record["statuses"] = json.dumps(summary["statuses"])
            new_file = not eval_csv.exists()
            with eval_csv.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(record))
                if new_file:
                    writer.writeheader()
                writer.writerow(record)
            improved = summary["mean_J"] < self.best_j
            log(f"VAL {tag}: mean J {summary['mean_J']:.4f} | feasible {summary['feasible']:.0%} | "
                f"easy {summary.get('J_easy', 0):.3f} medium {summary.get('J_medium', 0):.3f} "
                f"hard {summary.get('J_hard', 0):.3f} | errors {summary['errors']} | "
                f"{summary['seconds']:.0f}s | {summary['statuses']}" + ("  <- NEW BEST" if improved else ""))
            if improved:
                self.best_j = summary["mean_J"]
                shutil.copytree(agent_dir, out / "best_agent", dirs_exist_ok=True)
                self.model.save(str(out / "best_model.zip"))
                best_file.write_text(json.dumps({"tag": tag, **record}, indent=2), encoding="utf-8")
                (out / "best_agent" / "val_rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
            for key, value in summary.items():
                if isinstance(value, (int, float)):
                    self.logger.record(f"val/{key}", float(value))

    callback = Monitor()
    log(f"Training for {args.minutes:g} minutes on {n_envs} environments "
        f"(rollout {args.n_steps * n_envs:,} steps per update) ...")
    try:
        model.learn(
            total_timesteps=10**12,
            callback=callback,
            log_interval=1,
            reset_num_timesteps=args.resume is None,
        )
    except KeyboardInterrupt:
        log("Interrupted: saving and scoring the current model.")
    callback.print_status()
    callback.evaluate()
    log(f"Done. Best mean val J = {callback.best_j:.4f}. Best agent folder: {out / 'best_agent'}")
    venv.close()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
