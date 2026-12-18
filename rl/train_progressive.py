"""Progressive training of a progressive neural network (rl/progressive.py): Agent v8 is never forgotten.

    .venv/Scripts/python -u rl/train_progressive.py --out C:/Users/DELL/rr_runs/pnn_c --minutes 120

Stages (all reinforcement learning, our own recurrent PPO):
  0. Identity: column 2 starts at exactly zero, so the policy IS Agent v8. Before any update the exported
     agent is scored next to v8's own submission code with its protected weights (rr_runs/agent_v8_frozen)
     on the selection maps: every map's J, ending and number of decisions must be identical.
  1. Critic warm-up: a fresh critic learns the pure reward while the whole actor is frozen
     (--critic-warmup updates, longer if its explained variance is still below --warmup-ev).
  2. Column 2 learns (v8 frozen). Its learning rate ramps up gently over --lr-warmup updates.
  3. Optional (--lr-base > 0): after --unfreeze-after updates v8 itself is fine-tuned with a tiny rate.
Progressive schedules: map mix --mix -> --mix-end and gamma --gamma -> --gamma-end over --ramp of the run.

Reward: the pure "J now" reward (rl/env.py with every hint weight 0): after each step the official scorer
says what J would be if the flight ended now; the reward is its improvement, so a flight's rewards sum to
exactly 2 - J. No hints, no bonuses, no map knowledge, no demonstrations.

PPO: rollouts of --n-steps per environment; the GRU memory is carried and reset at episode ends; memory
stored at every --seq-len chunk start; GAE; --epochs passes over minibatches of whole chunks (truncated
backpropagation through time); clipped loss; KL early stop; separate gradient clipping for actor / critic.
The checkpoint used for submission is chosen ONLY by official J on the selection maps; best_agent is
written only when a score beats every earlier score, including Agent v8's step-0 score.

Logs (proof of learning): config.json, progress.csv (every update), eval.csv, eval_rows/*.json,
train.log, code/ (exact code copy), checkpoints/*.pt.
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
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

RR_RUNS = os.environ.get("RR_RUNS", "C:/Users/DELL/rr_runs").replace("\\", "/")   # run folder (other PC: set RR_RUNS)
V8_ZIP = f"{RR_RUNS}/v7/best_model.zip"   # Agent v8 = run v7 step 14,245,024 (verified)
V8_NPZ = f"{RR_RUNS}/agent_v8_frozen/policy.npz"   # protected copy of v8's submitted weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--base", default=V8_ZIP, help="SB3 .zip of column 1 (Agent v8)")
    p.add_argument("--init", type=Path, default=None,
                   help="start from a progressive checkpoint .pt (a verified descendant of v8); new optimizer")
    p.add_argument("--fresh-critic", action="store_true", help="with --init: do not keep its critic")
    p.add_argument("--resume", type=Path, default=None, help="continue a run (same reward and network)")
    # column 2
    p.add_argument("--rnn", choices=("gru", "none"), default="gru")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--task-dim", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--lidar", choices=("conv", "mlp"), default="conv")
    p.add_argument("--lateral", type=int, default=64)
    p.add_argument("--critic-rnn", choices=("gru", "none"), default="gru")
    # PPO
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--minibatch-seqs", type=int, default=48)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr-col", type=float, default=3e-5)
    p.add_argument("--lr-critic", type=float, default=1e-4)
    p.add_argument("--lr-base", type=float, default=0.0, help="> 0: stage 3, fine-tune v8 itself")
    p.add_argument("--unfreeze-after", type=int, default=0, help="updates after the critic warm-up")
    p.add_argument("--lr-std", type=float, default=0.0, help="> 0: the exploration std also learns")
    p.add_argument("--lr-warmup", type=int, default=10, help="updates to ramp the actor rates from 0")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gamma-end", type=float, default=None)
    p.add_argument("--lam", type=float, default=0.98)
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--target-kl", type=float, default=0.008)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--kl-v8-coef", type=float, default=0.0,
                   help="optional trust region: penalty on the KL between the policy and v8's own policy")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--critic-warmup", type=int, default=20)
    p.add_argument("--warmup-ev", type=float, default=0.5)
    # maps
    p.add_argument("--mix", default="0.30,0.35,0.35")
    p.add_argument("--mix-end", default=None)
    p.add_argument("--ramp", type=float, default=0.6, help="fraction of the run for the progressive ramps")
    p.add_argument("--official-share", type=float, default=0.25)
    p.add_argument("--replay-share", type=float, default=0.0,
                   help="share of training resets that replay a recently FAILED training map (map choice only)")
    p.add_argument("--replay-size", type=int, default=400, help="how many recent failed maps to keep")
    # evaluation
    p.add_argument("--eval-minutes", type=float, default=10.0)
    p.add_argument("--eval-sets", default="val,sample,holdout")
    p.add_argument("--no-identity-check", action="store_true")
    args = p.parse_args()

    def norm(text):
        v = [float(x) for x in text.split(",")]
        return tuple(x / sum(v) for x in v)

    args.mix = norm(args.mix)
    args.mix_end = norm(args.mix_end) if args.mix_end else args.mix
    if args.n_steps % args.seq_len:
        p.error("--n-steps must be a multiple of --seq-len")
    if args.resume and args.init:
        p.error("--resume continues a run; --init starts a new one")
    return args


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
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # keep Windows awake while training
    import numpy as np
    import torch

    from rl.env import EVAL_SEED_RANGE, make_env
    from rl.evaluate import eval_seeds, summarize_detailed
    from rl.progressive import ColumnConfig, ProgressiveActorCritic, build_agent_dir, check_export
    from rl.vec import LightSubprocVecEnv

    out: Path = args.out
    for sub in ("eval_rows", "checkpoints", "code"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    log = Tee(out / "train.log")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for source in ("rl/train_progressive.py", "rl/progressive.py", "rl/env.py", "rl/vec.py", "rl/worker.py",
                   "rl/evaluate.py", "rl/progressive_template/agent.py",
                   "rl/progressive_template/progressive_policy.py", "rl/agent_template/policy_numpy.py"):
        shutil.copy2(ROOT / source, out / "code" / Path(source).name)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    net = ColumnConfig(rnn=args.rnn, hidden=args.hidden, task_dim=args.task_dim, heads=args.heads,
                       attention=not args.no_attention, lidar=args.lidar, lateral=args.lateral,
                       critic_rnn=args.critic_rnn)
    model = ProgressiveActorCritic(net)
    model.load_base(args.base)
    steps = 0
    update = 0
    best_j = float("inf")
    ckpt = None
    source_ckpt = args.resume or args.init
    if source_ckpt is not None:
        ckpt = torch.load(source_ckpt, map_location="cpu", weights_only=False)
        if ckpt["net"] != net.to_dict():
            raise SystemExit(f"network differs from {source_ckpt}: {ckpt['net']} vs {net.to_dict()}")
        state = ckpt["model"]
        if args.init is not None and args.fresh_critic:
            state = {k: v for k, v in state.items() if not k.startswith(("critic.", "v1.", "v2."))}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or (missing and not args.fresh_critic):
            raise SystemExit(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
        if args.resume is not None:
            steps, update, best_j = int(ckpt["steps"]), int(ckpt["update"]), float(ckpt["best_j"])
        log(f"Loaded {source_ckpt} ({'resume' if args.resume else 'init'}; trained {ckpt['steps']:,} steps)")

    model.set_base_trainable(False)
    model.log_std.requires_grad_(args.lr_std > 0)
    col_params = model.column_parameters()
    critic_params = model.critic_parameters()
    groups = [{"params": col_params, "lr": 0.0, "name": "col"},
              {"params": critic_params, "lr": args.lr_critic, "name": "critic"}]
    if args.lr_base > 0:
        groups.append({"params": list(model.base.parameters()), "lr": 0.0, "name": "base"})
    if args.lr_std > 0:
        groups.append({"params": [model.log_std], "lr": 0.0, "name": "std"})
    optimizer = torch.optim.Adam(groups, eps=1e-5)
    if args.resume is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    actor_params = col_params + list(model.base.parameters()) + [model.log_std]

    n_col = sum(p.numel() for p in col_params)
    log(f"Progressive network: column 1 = {args.base} (frozen), column 2 {net.to_dict()} "
        f"({n_col:,} new actor parameters), critic {sum(p.numel() for p in critic_params):,}")
    log(f"Exploration std (v8's): {np.round(model.log_std.exp().detach().numpy(), 3).tolist()}")
    check = check_export(model)
    log(f"NumPy export check: action diff {check['action']:.2e}, memory diff {check['hidden']:.2e}")
    if check["action"] > 1e-4 or check["hidden"] > 1e-4:
        raise SystemExit("NumPy export does not match PyTorch")

    E = args.workers * args.envs_per_worker
    T, L = args.n_steps, args.seq_len
    C = T // L
    env_fns = [partial(make_env, "train", rank=i, seed=args.seed + 7919 * (steps // 100_000 + 1),
                       difficulty_mix=args.mix, official_share=args.official_share,
                       reward_mode="jnow", scale=0.0, name_bonus=0.0, name_penalty=0.0)
               for i in range(E)]
    venv = LightSubprocVecEnv(env_fns, envs_per_worker=args.envs_per_worker)
    seeds = eval_seeds(args.eval_sets)
    log(f"{args.workers} workers x {args.envs_per_worker} envs; pure J-now reward; selection maps: "
        f"{len(seeds)} ({args.eval_sets})")

    t0 = time.time()
    start_steps = steps

    def progress() -> float:
        by_time = (time.time() - t0) / (args.minutes * 60)
        by_steps = (steps - start_steps) / args.max_steps if args.max_steps else 0.0
        return min(1.0, max(by_time, by_steps))

    def ramp(a, b):
        x = min(1.0, progress() / max(args.ramp, 1e-9))
        return a + (b - a) * x

    def save_checkpoint(path: Path) -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "steps": steps,
                    "update": update, "net": net.to_dict(), "best_j": best_j, "args": config}, path)

    def evaluate(tag: str, compare_v8: bool = False) -> dict:
        nonlocal best_j
        agent_dir = build_agent_dir(model, out / "agents" / tag)
        save_checkpoint(out / "checkpoints" / f"{tag}.pt")
        save_checkpoint(out / "last.pt")
        te = time.time()
        rows = venv.evaluate(agent_dir, seeds, detailed=True)
        s = summarize_detailed(rows)
        (out / "eval_rows" / f"{tag}.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")
        record = {"tag": tag, "steps": steps, "update": update, "minutes": round((time.time() - t0) / 60, 1),
                  **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items() if k != "statuses"},
                  "statuses": json.dumps(s["statuses"]), "eval_seconds": round(time.time() - te, 1)}
        append_csv(out / "eval.csv", record)
        improved = s["mean_J"] < best_j
        log(f"EVAL {tag} ({s['maps']} maps): mean J {s['mean_J']:.4f} | feasible {s['feasible']:.1%} | "
            f"coverage {s['coverage']:.1%} | sites {s['deliveries']:.2f}/6 | full {s['full']} | "
            f"easy {s.get('J_easy', 0):.3f} med {s.get('J_medium', 0):.3f} hard {s.get('J_hard', 0):.3f} "
            f"(hard feasible {s.get('feasible_hard', 0):.0%}) | battery fails {s['battery_fail']} | "
            f"still {s['still']:.0%} | switches {s['switches']:.1f} | dist {s['distance']:.0f} m | "
            f"end {s['t_end']:.0f} s | act {s['max_act_ms']:.1f} ms | errors {s['errors']} | "
            f"{record['eval_seconds']:.0f}s | {s['statuses']}" + ("  <- NEW BEST" if improved else ""))
        if compare_v8:
            reference = out / "agent_v8_reference"         # v8's own submission code + its protected weights
            (reference / "best_weights").mkdir(parents=True, exist_ok=True)
            for name in ("agent.py", "policy_numpy.py"):
                shutil.copy2(ROOT / "rl" / "agent_template" / name, reference / name)
            shutil.copy2(V8_NPZ, reference / "best_weights" / "policy.npz")
            v8_rows = venv.evaluate(reference, seeds, detailed=True)
            (out / "eval_rows" / "agent_v8_reference.json").write_text(json.dumps(v8_rows, indent=0),
                                                                       encoding="utf-8")
            v8 = summarize_detailed(v8_rows)
            same = sum(a["J"] == b["J"] and a["status"] == b["status"] and a["decisions"] == b["decisions"]
                       for a, b in zip(rows, v8_rows))
            log(f"STAGE 0 identity: Agent v8 submission mean J {v8['mean_J']:.4f}; identical maps "
                f"(J, status, number of decisions): {same}/{len(rows)}")
            if same != len(rows) and not args.no_identity_check:
                raise SystemExit("Stage 0 failed: the progressive network does not reproduce Agent v8")
        if improved:
            best_j = s["mean_J"]
            if (out / "best_agent").exists():
                shutil.rmtree(out / "best_agent")
            shutil.copytree(agent_dir, out / "best_agent")
            save_checkpoint(out / "best.pt")
            (out / "best.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return s

    if args.resume is None:
        log("STAGE 0: score the untrained progressive network (column 2 = 0) next to Agent v8 ...")
        evaluate(f"step_{steps:010d}", compare_v8=args.init is None)

    venv.env_method("set_difficulty_mix", args.mix)
    obs = venv.reset()
    starts = np.ones(E, dtype=np.float32)
    ha, hc = model.zero_state(E), model.zero_state(E)
    b_obs = np.zeros((T, E, 115), dtype=np.float32)
    b_u = np.zeros((T, E, 10), dtype=np.float32)
    b_logp = np.zeros((T, E), dtype=np.float32)
    b_val = np.zeros((T, E), dtype=np.float32)
    b_rew = np.zeros((T, E), dtype=np.float32)
    b_done = np.zeros((T, E), dtype=np.float32)
    b_start = np.zeros((T, E), dtype=np.float32)
    b_ha0 = np.zeros((C, E, args.hidden), dtype=np.float32)
    b_hc0 = np.zeros((C, E, args.hidden), dtype=np.float32)
    recent: deque = deque(maxlen=200)
    failed: deque = deque(maxlen=max(args.replay_size, 1))   # (map_seed, difficulty) of failed training flights
    warm = args.resume is None and (args.init is None or args.fresh_critic)
    warm_updates = 0
    actor_updates = 0
    base_unfrozen = False
    next_eval = time.time() + args.eval_minutes * 60
    mix = args.mix
    if warm:
        log(f"STAGE 1: critic warm-up, actor frozen (at least {args.critic_warmup} updates, EV >= {args.warmup_ev})")
    log(f"Training {args.minutes:g} min: {E} envs x {T} steps = {E * T:,} samples per update, "
        f"{C * E} chunks of {L}, minibatch {args.minibatch_seqs} chunks, {args.epochs} epochs")
    stop_reason = "time"
    try:
        while progress() < 1.0:
            gamma = ramp(args.gamma, args.gamma_end if args.gamma_end is not None else args.gamma)
            new_mix = tuple(ramp(a, b) for a, b in zip(args.mix, args.mix_end))
            if max(abs(a - b) for a, b in zip(new_mix, mix)) > 0.01:
                mix = new_mix
                venv.env_method("set_difficulty_mix", mix)
            # ---------------- rollout ----------------
            torch.set_num_threads(1)
            tr = time.time()
            delta_abs = np.zeros(10)
            kl_v8 = 0.0
            for t in range(T):
                if t % L == 0:
                    b_ha0[t // L] = ha.numpy()
                b_obs[t] = obs
                b_start[t] = starts
                keep = torch.from_numpy(1.0 - starts)[:, None]
                u, logp, ha, delta = model.act(torch.from_numpy(obs), ha * keep)
                obs, rew, done, infos = venv.step(np.clip(u.numpy(), -1.0, 1.0))
                b_u[t], b_logp[t], b_rew[t], b_done[t] = u.numpy(), logp.numpy(), rew, done
                starts = done.astype(np.float32)
                d = delta.numpy()
                delta_abs += np.abs(d).mean(axis=0)
                kl_v8 += float((0.5 * (d / model.log_std.exp().numpy()) ** 2).sum(axis=1).mean())
                for i in np.flatnonzero(done):
                    recent.append(infos[i])
                    if not infos[i].get("feasible", True) and "map_seed" in infos[i]:
                        failed.append((int(infos[i]["map_seed"]), str(infos[i]["difficulty"])))
            values, hc_last, saved = model.critic_rollout(
                torch.from_numpy(np.ascontiguousarray(np.swapaxes(b_obs, 0, 1))), hc,
                torch.from_numpy(np.ascontiguousarray(b_start.T)), L)
            b_val[:] = values.numpy().T
            b_hc0[:] = saved.numpy().transpose(1, 0, 2)
            hc = hc_last
            last_value = model.value(torch.from_numpy(obs), hc * torch.from_numpy(1.0 - starts)[:, None]).numpy()
            steps += T * E
            rollout_seconds = time.time() - tr

            if args.replay_share > 0 and failed:
                pairs = sorted(set(failed))
                assert not any(EVAL_SEED_RANGE[0] <= s < EVAL_SEED_RANGE[1] for s, _ in pairs), "eval seed leak"
                venv.env_method("set_replay", pairs, args.replay_share)

            # ---------------- GAE ----------------
            adv = np.zeros((T, E), dtype=np.float32)
            gae = np.zeros(E, dtype=np.float32)
            for t in reversed(range(T)):
                next_value = last_value if t == T - 1 else b_val[t + 1]
                nonterminal = 1.0 - b_done[t]
                delta_t = b_rew[t] + gamma * next_value * nonterminal - b_val[t]
                gae = delta_t + gamma * args.lam * nonterminal * gae
                adv[t] = gae
            ret = adv + b_val
            ev = 1.0 - float(np.var(ret - b_val)) / max(float(np.var(ret)), 1e-8)

            # ---------------- stage and learning rates ----------------
            if warm and warm_updates >= args.critic_warmup and (ev >= args.warmup_ev
                                                                 or warm_updates >= 3 * args.critic_warmup):
                warm = False
                log(f"STAGE 2: critic ready (EV {ev:.2f} after {warm_updates} updates): column 2 starts learning")
            if (not warm and args.lr_base > 0 and not base_unfrozen and actor_updates >= args.unfreeze_after):
                base_unfrozen = True
                model.set_base_trainable(True)
                log(f"STAGE 3: Agent v8 (column 1) unfrozen with lr {args.lr_base:g}")
            scale = 0.0 if warm else min(1.0, (actor_updates + 1) / max(args.lr_warmup, 1))
            for g in optimizer.param_groups:
                g["lr"] = {"col": args.lr_col * scale, "critic": args.lr_critic,
                           "base": args.lr_base * scale if base_unfrozen else 0.0,
                           "std": args.lr_std * scale}[g["name"]]

            # ---------------- update ----------------
            torch.set_num_threads(args.torch_threads)
            tu = time.time()

            def chunks(x):  # (T, E, ...) -> (C*E, L, ...)
                x = np.swapaxes(x.reshape(C, L, E, *x.shape[2:]), 1, 2)
                return torch.from_numpy(np.ascontiguousarray(x.reshape(C * E, L, *x.shape[3:])))

            d_obs, d_u, d_logp, d_adv, d_ret, d_start = (chunks(b_obs), chunks(b_u), chunks(b_logp), chunks(adv),
                                                         chunks(ret), chunks(b_start))
            d_ha0 = torch.from_numpy(b_ha0.reshape(C * E, -1))
            d_hc0 = torch.from_numpy(b_hc0.reshape(C * E, -1))
            n_seq = C * E
            stats = {k: [] for k in ("pg", "vf", "ent", "kl", "clipfrac", "grad_actor", "grad_critic")}
            epochs_done = 0
            stop = False
            for epoch in range(args.epochs):
                perm = torch.randperm(n_seq)
                for i in range(0, n_seq, args.minibatch_seqs):
                    idx = perm[i:i + args.minibatch_seqs]
                    logp, ent, value, delta = model.evaluate(d_obs[idx], d_ha0[idx], d_hc0[idx], d_start[idx],
                                                             d_u[idx].reshape(-1, 10))
                    old = d_logp[idx].reshape(-1)
                    a = d_adv[idx].reshape(-1)
                    a = (a - a.mean()) / (a.std() + 1e-8)
                    log_ratio = logp - old
                    ratio = log_ratio.exp()
                    pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                    vf = 0.5 * (value - d_ret[idx].reshape(-1)).pow(2).mean()
                    loss = args.vf_coef * vf
                    if not warm:
                        loss = loss + pg - args.ent_coef * ent.mean()
                        if args.kl_v8_coef > 0:
                            loss = loss + args.kl_v8_coef * (0.5 * (delta / model.log_std.exp()) ** 2).sum(1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    ga = torch.nn.utils.clip_grad_norm_([p for p in actor_params if p.grad is not None],
                                                        args.max_grad_norm) if not warm else torch.tensor(0.0)
                    gc = torch.nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                    optimizer.step()
                    with torch.no_grad():
                        kl = ((ratio - 1) - log_ratio).mean().item()
                        for k, v in (("pg", pg.item()), ("vf", vf.item()), ("ent", ent.mean().item()), ("kl", kl),
                                     ("clipfrac", ((ratio - 1).abs() > args.clip).float().mean().item()),
                                     ("grad_actor", float(ga)), ("grad_critic", float(gc))):
                            stats[k].append(v)
                    if not warm and args.target_kl and kl > 1.5 * args.target_kl:
                        stop = True
                        break
                epochs_done = epoch + 1
                if stop:
                    break
            update += 1
            if warm:
                warm_updates += 1
            else:
                actor_updates += 1
            update_seconds = time.time() - tu

            # ---------------- logs ----------------
            elapsed = time.time() - t0
            rate = (steps - start_steps) / max(elapsed, 1e-9)
            record = {"update": update, "steps": steps, "minutes": round(elapsed / 60, 2), "sps": round(rate),
                      "stage": 1 if warm else (3 if base_unfrozen else 2), "gamma": gamma,
                      "mix": "/".join(f"{m:.2f}" for m in mix), "lr_col": args.lr_col * scale,
                      "rollout_s": round(rollout_seconds, 1), "update_s": round(update_seconds, 1),
                      "epochs": epochs_done, **{k: float(np.mean(v)) for k, v in stats.items()},
                      "explained_var": ev, "adv_std": float(adv.std()), "mean_reward": float(b_rew.mean()),
                      "delta_abs": float(delta_abs.mean() / T), "delta_abs_max_dim": float(delta_abs.max() / T),
                      "kl_to_v8": kl_v8 / T, "std": float(model.log_std.exp().mean()),
                      "replay": len(set(failed)) if args.replay_share > 0 else 0}
            rows = list(recent)
            if rows:
                record.update({
                    "train_J": float(np.mean([r["training_score"] for r in rows])),
                    "train_feasible": float(np.mean([r["feasible"] for r in rows])),
                    "served": float(np.mean([r["n_served"] for r in rows])),
                    "full": float(np.mean([r["n_served"] == 6 for r in rows])),
                    "battery_fail": float(np.mean([r["episode_status"] == "BATTERY_DEPLETED" for r in rows])),
                    "speed": float(np.mean([r["mean_speed"] for r in rows])),
                })
            append_csv(out / "progress.csv", record)
            if update % 3 == 1 or update < 4:
                log(f"{steps:>11,} st | {rate:,.0f} st/s | {elapsed / 60:5.1f} min | stage {record['stage']} | "
                    f"roll {rollout_seconds:.0f}s upd {update_seconds:.0f}s ep {epochs_done} | "
                    f"kl {record['kl']:.4f} clip {record['clipfrac']:.3f} EV {ev:.2f} | "
                    f"|col2| {record['delta_abs']:.4f} KL(v8) {record['kl_to_v8']:.4f} | "
                    f"grad {record['grad_actor']:.2f}/{record['grad_critic']:.2f} | gamma {gamma:.4f} "
                    f"mix {record['mix']} | train J {record.get('train_J', 2):.3f} "
                    f"feas {record.get('train_feasible', 0):.0%} sites {record.get('served', 0):.2f} "
                    f"full {record.get('full', 0):.0%} bat {record.get('battery_fail', 0):.0%}"
                    + (f" | replay {record['replay']}" if args.replay_share > 0 else ""))
            if (out / "STOP").exists():
                (out / "STOP").unlink()
                stop_reason = "STOP file"
                break
            if time.time() >= next_eval:
                evaluate(f"step_{steps:010d}")
                next_eval = time.time() + args.eval_minutes * 60
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    log(f"Stopping ({stop_reason}) at {steps:,} steps: final evaluation")
    evaluate(f"step_{steps:010d}")
    log(f"Done. Best mean J {best_j:.4f} -> {out / 'best_agent'}")
    venv.close()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
