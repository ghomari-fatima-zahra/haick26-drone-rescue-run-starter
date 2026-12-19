"""Recurrent PPO for the rl2 actor-critic (our own PyTorch implementation, training only).

    .venv/Scripts/python -u rl2/ppo.py --out C:/Users/DELL/rr_runs/rl2_smoke --minutes 5

What one update does:
  1. Rollout: every environment runs --n-steps steps with the current policy. The memory (GRU hidden
     state) is carried from step to step and set to zero when an episode ends. The memory at the start
     of every --seq-len chunk is stored.
  2. GAE advantages (--gamma, --lam). Every episode end is terminal (the 120 s limit is part of the
     task and time left is an input). Rollout ends bootstrap with the critic.
  3. --epochs passes over the rollout in minibatches of whole chunks (ordered sequences). Each chunk
     replays the network from its stored memory, resetting it at episode starts inside the chunk
     (truncated backpropagation through time). PPO clipped loss on the JOINT log-probability
     log p(task) + log p(controls | task). Separate entropy weights for the task choice and the controls.
     Actor and critic gradients are clipped separately. An update stops early when KL > 1.5 x --target-kl.
  4. Every --eval-minutes: export to NumPy, score on the selection maps with the official evaluation
     path, keep the lowest mean J in <out>/best_agent, save a resumable checkpoint.

Logs (proof of learning): config.json, progress.csv (every update), eval.csv, eval_rows/*.json,
train.log, code/ (a copy of the exact code).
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch-threads", type=int, default=6)
    # reward and maps
    p.add_argument("--reward", choices=("jnow", "official"), default="jnow")
    p.add_argument("--hint", choices=("none", "v13", "low"), default="none",
                   help="training guidance in the reward (rl2/env.py HINT_PRESETS); the submission stays pure")
    p.add_argument("--official-share", type=float, default=0.25)
    p.add_argument("--curriculum-steps", type=float, default=6e6,
                   help="easy only for the first 25%%, then more medium/hard, final --mix after this many steps")
    p.add_argument("--mix", default="0.25,0.35,0.40", help="final easy,medium,hard share")
    # network
    p.add_argument("--rnn", choices=("gru", "none"), default="gru")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--task-dim", type=int, default=64)
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--lidar", choices=("conv", "mlp"), default="conv")
    p.add_argument("--no-cond-control", action="store_true")
    # PPO
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--minibatch-seqs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=None)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--ent-task", type=float, default=0.003)
    p.add_argument("--ent-ctrl", type=float, default=0.001, help="entropy weight of the 3 Beta controls")
    p.add_argument("--adv-floor", type=float, default=0.0,
                   help="divide advantages by max(std, floor): with a floor, pure critic noise is not "
                        "blown up to unit size when no real reward was seen")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    # evaluation
    p.add_argument("--eval-minutes", type=float, default=12.0)
    p.add_argument("--eval-sets", default="val,sample,holdout")
    p.add_argument("--resume", type=Path, default=None, help="checkpoint .pt (same reward and network only)")
    args = p.parse_args()
    mix = tuple(float(v) for v in args.mix.split(","))
    args.mix = tuple(v / sum(mix) for v in mix)
    if args.n_steps % args.seq_len:
        p.error("--n-steps must be a multiple of --seq-len")
    return args


def curriculum(steps: float, total: float, final: tuple[float, float, float]) -> tuple[float, float, float]:
    """Difficulty mix only (no actions, no routes): easy -> + medium -> + hard -> final mix."""
    if total <= 0:
        return final
    x = steps / total
    if x < 0.25:
        return (1.0, 0.0, 0.0)
    if x < 0.5:
        return (0.6, 0.4, 0.0)
    if x < 1.0:
        return (0.4, 0.4, 0.2)
    return final


class Tee:
    def __init__(self, path: Path) -> None:
        self.file = path.open("a", encoding="utf-8")

    def __call__(self, text: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def append_csv(path: Path, record: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if new:
            writer.writeheader()
        writer.writerow(record)


def main() -> int:
    args = parse_args()
    reward_key = args.reward if args.hint == "none" else f"{args.reward}+hint:{args.hint}"   # resume safety
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # stay awake while training
    import numpy as np
    import torch

    from rl2.evaluate import seed_sets, summarize
    from rl2.export import build_agent_dir, check_export
    from rl2.model import ActorCritic, NetConfig, env_actions
    from rl2.vec import VecEnv

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_rows").mkdir(exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    log = Tee(out / "train.log")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    code_dir = out / "code"
    code_dir.mkdir(exist_ok=True)
    for source in ("rl2/env.py", "rl2/model.py", "rl2/ppo.py", "rl2/vec.py", "rl2/evaluate.py", "rl2/export.py",
                   "rl2/tests.py", "rl2/agent_template/agent.py", "rl2/agent_template/rnn_policy.py"):
        if (ROOT / source).exists():
            shutil.copy2(ROOT / source, code_dir / Path(source).name)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    net = NetConfig(rnn=args.rnn, hidden=args.hidden, task_dim=args.task_dim, attention=not args.no_attention,
                    lidar=args.lidar, cond_control=not args.no_cond_control)
    model = ActorCritic(net)
    critic_params = model.critic_parameters()
    critic_ids = {id(p) for p in critic_params}
    actor_params = [p for p in model.parameters() if id(p) not in critic_ids]
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    steps = 0
    best_j = float("inf")
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt["net"] != net.to_dict():
            raise SystemExit(f"--resume: network differs: {ckpt['net']} vs {net.to_dict()}")
        if ckpt["reward"] != reward_key:
            raise SystemExit("--resume with a different reward would break the critic: start a new run")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        steps = int(ckpt["steps"])
        torch.set_rng_state(ckpt["torch_rng"])
        log(f"Resumed {args.resume} at {steps:,} steps (gamma was {ckpt.get('gamma')}, now {args.gamma})")
    n_params = sum(p.numel() for p in model.parameters())
    n_actor = sum(v.numel() for v in model.actor_state_dict().values())
    log(f"Network {net.to_dict()} | {n_params:,} parameters ({n_actor:,} in the submitted actor)")
    check = check_export(model)
    log(f"NumPy export check: control diff {check['control']:.2e}, hidden diff {check['hidden']:.2e}, "
        f"choice mismatches {check['choice_mismatch']}")
    if check["control"] > 1e-4 or check["hidden"] > 1e-4 or check["choice_mismatch"]:
        raise SystemExit("NumPy export does not match PyTorch")

    seeds = seed_sets(args.eval_sets)
    E = args.workers * args.envs_per_worker
    T, L = args.n_steps, args.seq_len
    C = T // L
    mix = curriculum(steps, args.curriculum_steps, args.mix)
    log(f"Starting {args.workers} workers x {args.envs_per_worker} envs, reward {args.reward}, mix {mix}; "
        f"selection maps: {len(seeds)} ({args.eval_sets})")
    from rl2.env import HINT_PRESETS
    hint = HINT_PRESETS.get(args.hint)
    log(f"Training guidance: {args.hint} {hint or ''}")
    venv = VecEnv(args.workers, args.envs_per_worker, args.seed + steps, args.reward, mix, args.official_share,
                  hint=hint)
    obs = venv.reset()
    starts = np.ones(E, dtype=np.float32)
    ha, hc = model.zero_state(E), model.zero_state(E)

    b_obs = np.zeros((T, E, 115), dtype=np.float32)
    b_k = np.zeros((T, E), dtype=np.int64)
    b_u = np.zeros((T, E, 3), dtype=np.float32)
    b_logp = np.zeros((T, E), dtype=np.float32)
    b_val = np.zeros((T, E), dtype=np.float32)
    b_rew = np.zeros((T, E), dtype=np.float32)
    b_done = np.zeros((T, E), dtype=np.float32)
    b_start = np.zeros((T, E), dtype=np.float32)
    b_ha0 = np.zeros((C, E, args.hidden), dtype=np.float32)
    b_hc0 = np.zeros((C, E, args.hidden), dtype=np.float32)

    recent: deque = deque(maxlen=400)
    t0 = time.time()
    start_steps = steps
    next_eval = t0 + args.eval_minutes * 60
    update = 0

    def progress() -> float:
        by_time = (time.time() - t0) / (args.minutes * 60)
        by_steps = (steps - start_steps) / args.max_steps if args.max_steps else 0.0
        return min(1.0, max(by_time, by_steps))

    def save_checkpoint(path: Path) -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "steps": steps,
                    "net": net.to_dict(), "reward": reward_key, "gamma": args.gamma, "args": config,
                    "torch_rng": torch.get_rng_state(), "best_j": best_j}, path)

    def evaluate() -> None:
        nonlocal best_j
        tag = f"step_{steps:010d}"
        agent_dir = build_agent_dir(model, out / "agents" / tag)
        save_checkpoint(out / "checkpoints" / f"{tag}.pt")
        save_checkpoint(out / "last.pt")
        te = time.time()
        rows = venv.evaluate(agent_dir, seeds)
        s = summarize(rows)
        (out / "eval_rows" / f"{tag}.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
        record = {"steps": steps, "minutes": round((time.time() - t0) / 60, 1),
                  **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items() if k != "statuses"},
                  "statuses": json.dumps(s["statuses"]), "eval_seconds": round(time.time() - te, 1)}
        append_csv(out / "eval.csv", record)
        improved = s["mean_J"] < best_j
        log(f"EVAL {tag} ({s['maps']} maps): mean J {s['mean_J']:.4f} | median {s['median_J']:.3f} | "
            f"feasible {s['feasible']:.1%} | coverage {s['coverage']:.1%} | sites {s['deliveries']:.2f}/6 | "
            f"full {s['full']:.0%} | easy {s.get('J_easy', 0):.3f} med {s.get('J_medium', 0):.3f} "
            f"hard {s.get('J_hard', 0):.3f} | battery {s['battery_used']:.0%} | switches {s['switches']:.0f} | "
            f"errors {s['errors']} | {record['eval_seconds']:.0f}s | {s['statuses']}"
            + ("  <- NEW BEST" if improved else ""))
        if improved:
            best_j = s["mean_J"]
            if (out / "best_agent").exists():
                shutil.rmtree(out / "best_agent")
            shutil.copytree(agent_dir, out / "best_agent")
            save_checkpoint(out / "best.pt")
            (out / "best.json").write_text(json.dumps({"tag": tag, **record}, indent=2), encoding="utf-8")

    log(f"Training {args.minutes:g} min: {E} envs x {T} steps = {E * T:,} samples per update, "
        f"{C * E} sequences of {L}, minibatch {args.minibatch_seqs} sequences, {args.epochs} epochs")
    stop_reason = "time"
    try:
        while progress() < 1.0:
            # ---------------- rollout ----------------
            torch.set_num_threads(1)
            tr = time.time()
            for t in range(T):
                if t % L == 0:
                    b_ha0[t // L] = ha.numpy()
                b_obs[t] = obs
                b_start[t] = starts
                keep = torch.from_numpy(1.0 - starts)[:, None]
                k, x, logp, ha = model.act(torch.from_numpy(obs), ha * keep)
                obs, rew, done, infos = venv.step(env_actions(k.numpy(), x.numpy()))
                b_k[t], b_u[t], b_logp[t] = k.numpy(), x.numpy(), logp.numpy()
                b_rew[t] = rew
                b_done[t] = done
                starts = done.astype(np.float32)
                for info in infos:
                    if info:
                        recent.append(info)
            # critic values for the whole rollout in one pass (same result as step by step: rl2/tests.py)
            values, hc_last, saved = model.critic_rollout(
                torch.from_numpy(np.ascontiguousarray(np.swapaxes(b_obs, 0, 1))), hc,
                torch.from_numpy(np.ascontiguousarray(b_start.T)), L)
            b_val[:] = values.numpy().T
            b_hc0[:] = saved.numpy().transpose(1, 0, 2)
            hc = hc_last
            keep = torch.from_numpy(1.0 - starts)[:, None]
            last_value = model.value(torch.from_numpy(obs), hc * keep).numpy()
            steps += T * E
            rollout_seconds = time.time() - tr

            # ---------------- GAE ----------------
            adv = np.zeros((T, E), dtype=np.float32)
            gae = np.zeros(E, dtype=np.float32)
            for t in reversed(range(T)):
                next_value = last_value if t == T - 1 else b_val[t + 1]
                nonterminal = 1.0 - b_done[t]
                delta = b_rew[t] + args.gamma * next_value * nonterminal - b_val[t]
                gae = delta + args.gamma * args.lam * nonterminal * gae
                adv[t] = gae
            ret = adv + b_val

            # ---------------- update ----------------
            torch.set_num_threads(args.torch_threads)
            tu = time.time()
            frac = progress()
            lr = args.lr if args.lr_end is None else args.lr + (args.lr_end - args.lr) * frac
            for group in optimizer.param_groups:
                group["lr"] = lr

            def chunks(x):  # (T, E, ...) -> (C*E, L, ...), chunk index = c * E + e
                x = x.reshape(C, L, E, *x.shape[2:])
                x = np.swapaxes(x, 1, 2)
                return torch.from_numpy(np.ascontiguousarray(x.reshape(C * E, L, *x.shape[3:])))

            d_obs, d_k, d_u = chunks(b_obs), chunks(b_k), chunks(b_u)
            d_logp, d_adv, d_ret, d_start, d_val = (chunks(b_logp), chunks(adv), chunks(ret), chunks(b_start),
                                                    chunks(b_val))
            d_ha0 = torch.from_numpy(b_ha0.reshape(C * E, -1))
            d_hc0 = torch.from_numpy(b_hc0.reshape(C * E, -1))
            n_seq = C * E
            stats = {"pg": [], "vf": [], "ent_task": [], "ent_ctrl": [], "kl": [], "clipfrac": []}
            epochs_done = 0
            stop = False
            for epoch in range(args.epochs):
                perm = torch.randperm(n_seq)
                for i in range(0, n_seq, args.minibatch_seqs):
                    idx = perm[i:i + args.minibatch_seqs]
                    logp, ent_task, ent_ctrl, value = model.evaluate(
                        d_obs[idx], d_ha0[idx], d_hc0[idx], d_start[idx], d_k[idx].reshape(-1),
                        d_u[idx].reshape(-1, 3))
                    old_logp = d_logp[idx].reshape(-1)
                    a = d_adv[idx].reshape(-1)
                    a = (a - a.mean()) / max(float(a.std()), args.adv_floor, 1e-8)
                    log_ratio = logp - old_logp
                    ratio = log_ratio.exp()
                    pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                    vf = 0.5 * (value - d_ret[idx].reshape(-1)).pow(2).mean()
                    loss = (pg + args.vf_coef * vf - args.ent_task * ent_task.mean()
                            - args.ent_ctrl * ent_ctrl.mean())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                    optimizer.step()
                    with torch.no_grad():
                        kl = ((ratio - 1) - log_ratio).mean().item()
                        stats["pg"].append(pg.item())
                        stats["vf"].append(vf.item())
                        stats["ent_task"].append(ent_task.mean().item())
                        stats["ent_ctrl"].append(ent_ctrl.mean().item())
                        stats["kl"].append(kl)
                        stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
                    if args.target_kl and kl > 1.5 * args.target_kl:
                        stop = True
                        break
                epochs_done = epoch + 1
                if stop:
                    break
            update_seconds = time.time() - tu
            update += 1
            ev = 1.0 - float(np.var(ret - b_val)) / max(float(np.var(ret)), 1e-8)

            # ---------------- curriculum & logs ----------------
            new_mix = curriculum(steps, args.curriculum_steps, args.mix)
            if new_mix != mix:
                mix = new_mix
                venv.set_mix(mix)
                log(f"Curriculum at {steps:,} steps: easy/medium/hard = " + "/".join(f"{m:.0%}" for m in mix))
            elapsed = time.time() - t0
            rate = (steps - start_steps) / max(elapsed, 1e-9)
            rows = list(recent)
            record = {"update": update, "steps": steps, "minutes": round(elapsed / 60, 2), "sps": round(rate),
                      "rollout_s": round(rollout_seconds, 2), "update_s": round(update_seconds, 2), "lr": lr,
                      "epochs": epochs_done, **{k: float(np.mean(v)) for k, v in stats.items()},
                      "kl_last": stats["kl"][-1], "adv_std": float(adv.std()), "explained_var": ev,
                      "mean_reward": float(b_rew.mean())}
            if rows:
                def mean(key):
                    return float(np.mean([r[key] for r in rows]))
                record.update({
                    "train_J": mean("J"), "train_feasible": mean("feasible"), "train_return": mean("return"),
                    "train_hint": mean("hint"),
                    "served": mean("served"), "mandatory": mean("mandatory"), "coverage": mean("coverage"),
                    "named": sum(r["named"] for r in rows) / max(1, sum(r["served"] for r in rows)),
                    "switches": mean("switches"), "still": mean("still"), "speed": mean("speed"),
                    "altitude": mean("altitude"), "battery_used": mean("battery_used"), "distance": mean("distance"),
                    "t_end": mean("t_end"), "after_last": mean("after_last"),
                    "battery_fail": float(np.mean([r["status"] == "BATTERY_DEPLETED" for r in rows])),
                    "out_of_bounds": float(np.mean([r["status"] == "OUT_OF_BOUNDS" for r in rows])),
                    "destroyed": float(np.mean([r["status"] in ("COLLISION", "DRONE_DESTROYED") for r in rows])),
                    "success": float(np.mean([r["status"] == "SUCCESS" for r in rows])),
                })
            append_csv(out / "progress.csv", record)
            if update % 5 == 1 or update < 4:
                text = (f"train J {record.get('train_J', 2):.3f} feas {record.get('train_feasible', 0):.0%} "
                        f"mand {record.get('mandatory', 0):.2f} sites {record.get('served', 0):.2f} "
                        f"{record.get('speed', 0):.1f} m/s alt {record.get('altitude', 0):.1f} "
                        f"sw {record.get('switches', 0):.0f} still {record.get('still', 0):.0%} "
                        f"bat {record.get('battery_fail', 0):.0%} oob {record.get('out_of_bounds', 0):.0%} "
                        f"succ {record.get('success', 0):.0%} hint {record.get('train_hint', 0):+.2f}")
                log(f"{steps:>11,} st | {rate:,.0f} st/s | {elapsed / 60:5.1f} min | roll {rollout_seconds:.1f}s "
                    f"upd {update_seconds:.1f}s ep {epochs_done} | kl {record['kl']:.4f} clip {record['clipfrac']:.2f} "
                    f"ent {record['ent_task']:.2f}/{record['ent_ctrl']:.2f} adv {record['adv_std']:.3f} EV {ev:.2f} | {text}")
            if (out / "STOP").exists():
                (out / "STOP").unlink()
                stop_reason = "STOP file"
                break
            if time.time() >= next_eval:
                evaluate()
                next_eval = time.time() + args.eval_minutes * 60
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    log(f"Stopping ({stop_reason}) at {steps:,} steps: final evaluation")
    evaluate()
    log(f"Done. Best mean J {best_j:.4f} -> {out / 'best_agent'}")
    venv.close()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
