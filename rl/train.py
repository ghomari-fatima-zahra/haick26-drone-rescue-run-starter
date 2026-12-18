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
    p.add_argument("--resume", type=Path, default=None, help="run folder to continue from (default: last_model.zip)")
    p.add_argument("--resume-best", action="store_true", help="with --resume, use the lowest-J checkpoint")
    p.add_argument("--init-actor", type=Path, default=None,
                   help="SB3 model .zip: a NEW run whose actor (the part that flies) starts from this model's "
                        "actor; the critic and the reward statistics start fresh (use with a new reward)")
    p.add_argument("--critic-warmup", type=int, default=0,
                   help="first N updates train only the critic (actor frozen): a fresh critic must learn the "
                        "new reward before it can teach the actor")
    p.add_argument("--no-curriculum", action="store_true", help="all difficulties from the start")
    p.add_argument("--mix", default="1,1,1",
                   help="easy,medium,hard share of training maps with --no-curriculum (e.g. 0.25,0.35,0.40)")
    p.add_argument("--curriculum-steps", type=int, default=0,
                   help="reach the full easy/medium/hard mix after this many steps (0 = by --minutes)")
    p.add_argument("--seed", type=int, default=0)
    # PPO
    p.add_argument("--n-steps", type=int, default=256, help="steps per environment per update")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=None,
                   help="learning rate at the end of --minutes, falling in a straight line (default: constant)")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gamma-end", type=float, default=None,
                   help="progressive horizon: gamma rises in a straight line to this value over --ramp of the run")
    p.add_argument("--mix-end", default=None,
                   help="progressive difficulty: easy,medium,hard share moves from --mix to this over --ramp")
    p.add_argument("--ramp", type=float, default=0.6, help="fraction of the run used by the progressive ramps")
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--log-std-init", type=float, default=-0.5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--torch-threads", type=int, default=8, help="PyTorch threads for network updates")
    # Training reward (see rl/env.py)
    p.add_argument("--reward-mode", choices=("jnow", "official"), default="jnow",
                   help="jnow = official J paid when earned (sums to 2 - J); official = the official reward")
    p.add_argument("--shaping-scale", type=float, default=1.0, help="0 = no warmer / colder hint")
    p.add_argument("--hint-mode", choices=("invariant", "legacy"), default="invariant",
                   help="invariant (v10+, use with --gamma 1) = the hint guides but cannot change the best "
                        "feasible flight; legacy (v2-v9) = the end state of the hint counts as a prize")
    p.add_argument("--per-meter", type=float, default=0.004, help="per meter of shorter mandatory tour")
    p.add_argument("--optional-per-meter", type=float, default=0.001)
    p.add_argument("--optional-site-value", type=float, default=0.1)
    p.add_argument("--optional-cap", type=float, default=0.0,
                   help="smooth cap on optional distance penalty (0 = legacy, try 0.15 with site value 0.25)")
    p.add_argument("--damage-weight", type=float, default=0.5)
    p.add_argument("--altitude-weight", type=float, default=0.3)
    p.add_argument("--reserve-weight", type=float, default=0.0, help="hint cost for spending the last 15%% of battery")
    p.add_argument("--margin-weight", type=float, default=0.0,
                   help="hint cost when battery left < battery needed to hover until the end + margin buffer")
    p.add_argument("--margin-buffer", type=float, default=0.08, help="survival margin below which the cost applies")
    p.add_argument("--full-route", action="store_true", help="route hint through all 6 sites (v5)")
    p.add_argument("--geodesic", action="store_true",
                   help="route hint measures paths AROUND buildings >= 24 m (v11 full route; v13 mandatory tour + nearest optional)")
    p.add_argument("--battery-weight", type=float, default=0.5, help="hint value per unit of battery left")
    p.add_argument("--name-bonus", type=float, default=0.1, help="bonus when the served site was the selected one")
    p.add_argument("--name-penalty", type=float, default=0.0,
                   help="cost when a site is served while another one was selected (no extra value per site)")
    p.add_argument("--official-share", type=float, default=0.25,
                   help="share of flights on the 75 official training maps (the rest: generated maps)")
    args = p.parse_args()
    if args.resume_best and args.resume is None:
        p.error("--resume-best requires --resume RUN_FOLDER")
    if args.init_actor is not None and args.resume is not None:
        p.error("--init-actor starts a new run: do not combine it with --resume")
    try:
        mix = tuple(float(v) for v in args.mix.split(","))
    except ValueError:
        mix = ()
    if len(mix) != 3 or min(mix) < 0 or sum(mix) <= 0:
        p.error("--mix needs 3 non-negative numbers, e.g. 0.25,0.35,0.40")
    args.mix = tuple(v / sum(mix) for v in mix)
    return args


# Parameters of the actor (the part of the network that flies). The critic is "mlp_extractor.value_net"
# and "value_net"; with net_arch=dict(pi=..., vf=...) the two share no weights.
ACTOR_PREFIXES = ("mlp_extractor.policy_net.", "action_net.", "log_std")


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
    if sys.platform == "win32":
        # Stay awake while this process runs (Modern Standby froze run v10 from 08:29 to 11:20).
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED; Windows drops it when the process ends.
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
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
    # Copy of the exact training code next to the logs (proof of learning for the organizers).
    code_dir = out / "code"
    code_dir.mkdir(exist_ok=True)
    for source in ("rl/env.py", "rl/geodesic.py", "rl/train.py", "rl/check_env.py",
                   "rl/agent_template/policy_numpy.py", "rl/agent_template/agent.py"):
        shutil.copy2(ROOT / source, code_dir / Path(source).name)

    shaping = dict(
        reward_mode=args.reward_mode,
        scale=args.shaping_scale,
        per_meter=args.per_meter,
        optional_per_meter=args.optional_per_meter,
        optional_site_value=args.optional_site_value,
        optional_cap=args.optional_cap,
        damage_weight=args.damage_weight,
        altitude_weight=args.altitude_weight,
        battery_weight=args.battery_weight,
        full_route=args.full_route,
        geodesic=args.geodesic,
        reserve_weight=args.reserve_weight,
        margin_weight=args.margin_weight,
        margin_buffer=args.margin_buffer,
        name_bonus=args.name_bonus,
        name_penalty=args.name_penalty,
        invariant=args.hint_mode == "invariant",
        gamma=args.gamma,  # the invariant hint must use PPO's discount
    )
    if args.hint_mode == "invariant" and args.gamma < 1.0:
        log(f"WARNING: invariant hint with gamma {args.gamma}: every step alive pays (1 - gamma) x |Phi|, "
            "so hovering earns hint points. Use --gamma 1.")
    first_mix = args.mix if args.no_curriculum else curriculum_mix(0.0)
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
        model_path = args.resume / ("best_model.zip" if args.resume_best else "last_model.zip")
        norm_path = args.resume / ("best_vecnormalize.pkl" if args.resume_best else "vecnormalize.pkl")
        if args.resume_best and not norm_path.exists():
            norm_path = args.resume / "vecnormalize.pkl"
            log(f"WARNING: No best_vecnormalize.pkl in {args.resume}. Using the latest reward statistics "
                f"from {norm_path}, which may differ from the best checkpoint.")
        venv = VecNormalize.load(str(norm_path), venv)
        venv.training = True
        venv.gamma = args.gamma  # reward scaling must follow the (possibly new) discount
        model = PPO.load(
            str(model_path),
            env=venv,
            device="cpu",
            custom_objects={"learning_rate": args.lr, "n_steps": args.n_steps, "batch_size": args.batch_size,
                            "n_epochs": args.n_epochs, "gamma": args.gamma, "ent_coef": args.ent_coef,
                            "gae_lambda": args.gae_lambda, "seed": args.seed},
        )
        log(f"Resumed from {model_path} at {model.num_timesteps:,} steps")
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
        if args.init_actor is not None:
            # Only the actor is copied: the old critic predicted the OLD reward (and the old discount),
            # which is what broke the resumed runs v8 and v9.
            source = PPO.load(str(args.init_actor), device="cpu",
                              custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
            own = model.policy.state_dict()
            actor = {k: v for k, v in source.policy.state_dict().items() if k.startswith(ACTOR_PREFIXES)}
            wrong = [k for k, v in actor.items() if k not in own or own[k].shape != v.shape]
            if wrong or not actor:
                raise SystemExit(f"--init-actor {args.init_actor}: actor does not fit this network: {wrong}")
            model.policy.load_state_dict(actor, strict=False)
            std = float(torch.exp(model.policy.log_std.detach()).mean())
            log(f"Actor copied from {args.init_actor} ({len(actor)} tensors, exploration std {std:.3f}); "
                "critic and reward statistics start fresh")
            del source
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
            self.updates = 0
            self.actor_frozen = False
            if args.critic_warmup > 0:
                self.freeze_actor(True)

        def freeze_actor(self, frozen: bool) -> None:
            """Frozen: the actor gets no gradient, so PPO updates only the critic (Adam skips it)."""
            for name, param in self.model.policy.named_parameters():
                if name.startswith(ACTOR_PREFIXES):
                    param.requires_grad_(not frozen)
            self.actor_frozen = frozen
            if frozen:
                log(f"Actor FROZEN for the first {args.critic_warmup} updates: PPO trains only the critic")
            else:
                log(f"Actor unfrozen at {self.num_timesteps:,} steps: PPO now trains actor and critic")

        def _on_rollout_start(self) -> None:
            torch.set_num_threads(1)  # tiny batches while collecting flights

        def _on_rollout_end(self) -> None:
            torch.set_num_threads(args.torch_threads)  # big batches while updating the network
            self.updates += 1  # the update SB3 runs right after this call
            if self.actor_frozen and self.updates > args.critic_warmup:
                self.freeze_actor(False)
            ramp = min(1.0, self.progress() / max(args.ramp, 1e-9))
            if args.gamma_end is not None:  # used by the NEXT rollout's advantages (SB3 computes them before this call)
                gamma = args.gamma + (args.gamma_end - args.gamma) * ramp
                self.model.gamma = gamma
                self.model.rollout_buffer.gamma = gamma
                self.training_env.gamma = gamma  # VecNormalize reward statistics follow the discount
            if args.mix_end is not None and args.no_curriculum:
                end = [float(v) for v in args.mix_end.split(",")]
                end = [v / sum(end) for v in end]
                mix = tuple(round(a + (b - a) * ramp, 3) for a, b in zip(args.mix, end))
                if mix != getattr(self, "pmix", None):
                    self.training_env.env_method("set_difficulty_mix", mix)
                    if getattr(self, "pmix", None) is None or self.updates % 25 == 0:
                        log(f"Progressive: gamma {self.model.gamma:.5f}, easy/medium/hard {mix}")
                    self.pmix = mix
            if args.lr_end is not None:  # read by SB3 just before this update
                lr = args.lr + (args.lr_end - args.lr) * self.progress()
                self.model.lr_schedule = lambda _, lr=lr: lr

        def progress(self) -> float:
            by_time = (time.time() - self.t0) / (args.minutes * 60)
            by_steps = (self.num_timesteps - self.start_steps) / args.max_steps if args.max_steps else 0.0
            return min(1.0, max(by_time, by_steps))

        def curriculum_progress(self) -> float:
            if args.curriculum_steps:
                return min(1.0, (self.num_timesteps - self.start_steps) / args.curriculum_steps)
            return self.progress()

        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done and "training_score" in info:
                    self.recent.append((info["training_score"], info["feasible"], info.get("n_served", 0),
                                        info.get("difficulty", "?"), info.get("episode_status", "?"),
                                        info.get("n_named", 0), info.get("n_mandatory_served", 0),
                                        info.get("mean_speed", 0.0), info.get("mean_altitude", 0.0)))
            progress = self.progress()
            if not args.no_curriculum:
                mix = curriculum_mix(self.curriculum_progress())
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
                self.training_env.save(str(out / "best_vecnormalize.pkl"))
                best = {"tag": tag, "eval_sets": args.eval_sets, "maps": len(seeds), **record}
                best_file.write_text(json.dumps(best, indent=2), encoding="utf-8")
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
