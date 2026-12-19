"""Correctness checks for rl2 (run before any expensive training).

    .venv/Scripts/python rl2/tests.py

1. Reward: on random-action flights, the "jnow" reward sums to exactly 2 - J and the "official"
   reward sums to exactly -J (J = the official training score of that flight).
2. Masking: the network never chooses a task that is not pending.
3. Recurrent PPO replay: the log-probabilities and values recomputed from stored chunks + stored memory
   (with episode resets inside chunks) equal the ones computed step by step during the rollout.
4. NumPy export == PyTorch (controls, memory, task choice) over sequences with resets.
5. The exported agent folder scored with rl2.evaluate.run_job gives the same J as the official
   evaluate_local.evaluate_one on the same maps.
Random actions are used only as test inputs; nothing here flies the drone by a rule.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch


def test_reward_sums(episodes: int = 4) -> None:
    from rl2.env import make_env

    rng = np.random.default_rng(1)
    for mode, offset in (("jnow", 2.0), ("official", 0.0)):
        for ep in range(episodes):
            env = make_env(rank=ep, seed=7, reward_mode=mode, difficulty_mix=(1, 1, 1))
            env.reset()
            total, done, info = 0.0, False, {}
            # biased random actions so that some flights serve sites and some crash or leave the map
            bias = rng.uniform(-0.3, 0.9)
            while not done:
                action = rng.uniform(-1, 1, size=10).astype(np.float32)
                action[7] = np.clip(bias + 0.3 * rng.normal(), -1, 1)
                _, r, done, info = env.step(action)
                total += r
            expected = offset - info["J"]
            assert abs(total - expected) < 1e-6, (mode, total, expected, info)
            print(f"  {mode:8s} flight {ep}: return {total:+.6f} = {offset:.0f} - J ({info['J']:.4f}) "
                  f"| {info['status']}, sites {info['served']}")
    # Flights that serve sites and end feasible: flown by the version 8 network (an earlier LEARNED
    # policy, used here only as a test input), with its deterministic actions.
    sys.path.insert(0, str(ROOT / "rl" / "agent_template"))
    import policy_numpy

    params = policy_numpy.load_params(Path(os.environ.get("RR_RUNS", "C:/Users/DELL/rr_runs")) / "agent_v8_ref" / "best_weights" / "policy.npz")
    for mode, offset in (("jnow", 2.0), ("official", 0.0)):
        for ep, (seed, difficulty) in enumerate(((1000, "easy"), (2003, "medium"), (3007, "hard"))):
            env = make_env(rank=ep, seed=7, reward_mode=mode)
            obs, _ = env.reset(options={"map_seed": seed, "difficulty": difficulty})
            total, done, info, rewards = 0.0, False, {}, []
            while not done:
                obs, r, done, info = env.step(policy_numpy.policy_action(params, obs))
                total += r
                rewards.append(r)
            expected = offset - info["J"]
            assert abs(total - expected) < 1e-6, (mode, total, expected, info)
            big = sorted(rewards)[-3:]
            print(f"  {mode:8s} v8 flight {seed}: return {total:+.6f} = {offset:.0f} - J ({info['J']:.4f}) "
                  f"| {info['status']}, sites {info['served']}, feasible {info['feasible']} | "
                  f"largest step rewards {[round(x, 3) for x in big]}")
    print("1. reward sums OK")


def test_masking_and_replay() -> None:
    from rl2.model import ActorCritic, NetConfig, choice_mask

    torch.manual_seed(0)
    for net in (NetConfig(), NetConfig(rnn="none", attention=False, lidar="mlp", cond_control=False)):
        model = ActorCritic(net)
        E, T, L = 3, 24, 8
        rng = np.random.default_rng(0)
        obs = rng.uniform(-1, 1, size=(T, E, 115)).astype(np.float32)
        obs[:, :, 43 + 6:43 + 66:11] = (rng.random((T, E, 6)) < 0.5).astype(np.float32)
        starts = np.zeros((T, E), dtype=np.float32)
        starts[0] = 1
        starts[5, 0] = starts[13, 1] = starts[16, 2] = starts[17, 2] = 1  # resets inside chunks
        ha = model.zero_state(E)
        ks, us, logps, vals, ha0, hc0 = [], [], [], [], [], []
        hc = model.zero_state(E)
        for t in range(T):
            if t % L == 0:
                ha0.append(ha.clone())
                hc0.append(hc.clone())
            keep = torch.from_numpy(1 - starts[t])[:, None]
            k, u, logp, ha = model.act(torch.from_numpy(obs[t]), ha * keep)
            # step-by-step critic (reference for the batched critic pass used by the trainer)
            with torch.no_grad():
                hc, _ = model.critic.step(torch.from_numpy(obs[t]), hc * keep)
            vals.append(model.value_head(hc).detach())
            mask = choice_mask(torch.from_numpy(obs[t]))
            assert bool(mask[torch.arange(E), k].all()), "chose an unavailable task"
            assert bool(((u > 0) & (u < 1)).all()), "control sample outside (0, 1)"
            ks.append(k), us.append(u), logps.append(logp)
        # the trainer's batched critic pass must give the same values and chunk-start memories
        v_batch, _, saved = model.critic_rollout(torch.from_numpy(np.swapaxes(obs, 0, 1).copy()),
                                                 model.zero_state(E), torch.from_numpy(starts.T.copy()), L)
        d0 = float((v_batch.T - torch.stack(vals)).abs().max())
        # (the feedforward variant has no memory to compare)
        d0h = float((saved.transpose(0, 1) - torch.stack(hc0)).abs().max()) if net.rnn == "gru" else 0.0
        assert d0 < 1e-4 and d0h < 1e-4, (d0, d0h)
        C = T // L

        def chunks(x):
            x = x.reshape(C, L, E, *x.shape[2:])
            x = np.swapaxes(x, 1, 2)
            return torch.from_numpy(np.ascontiguousarray(x.reshape(C * E, L, *x.shape[3:])))

        k_arr = torch.stack(ks).numpy()
        u_arr = torch.stack(us).numpy()
        logp_arr = torch.stack(logps).numpy()
        val_arr = torch.stack(vals).numpy()
        with torch.no_grad():
            logp2, _, _, val2 = model.evaluate(chunks(obs), torch.cat(ha0), torch.cat(hc0), chunks(starts),
                                               chunks(k_arr).reshape(-1), chunks(u_arr).reshape(-1, 3))
        d1 = float((logp2 - chunks(logp_arr).reshape(-1)).abs().max())
        d2 = float((val2 - chunks(val_arr).reshape(-1)).abs().max())
        assert d1 < 1e-4 and d2 < 1e-4, (d1, d2)
        print(f"  {net.rnn}/{'attn' if net.attention else 'no-attn'}: replay log-prob diff {d1:.1e}, "
              f"value diff {d2:.1e}")
    print("2-3. masking and recurrent replay OK")


def test_export_and_official_eval() -> None:
    import evaluate_local as ev
    from rl2.evaluate import run_job
    from rl2.export import build_agent_dir, check_export
    from rl2.model import ActorCritic, NetConfig

    torch.manual_seed(3)
    model = ActorCritic(NetConfig())
    # make the untrained network fly somewhere (bias the speed output) so the test flights differ
    with torch.no_grad():
        model.c2.bias[0] = 2.0
    result = check_export(model)
    assert result["control"] < 1e-4 and result["hidden"] < 1e-4 and result["choice_mismatch"] == 0, result
    print(f"4. NumPy export OK: {result}")
    with tempfile.TemporaryDirectory() as tmp:
        agent_dir = build_agent_dir(model, Path(tmp) / "agent")
        raw, mission = ev.read_config()
        agent_class = ev.load_agent(agent_dir / "agent.py")
        for seed, difficulty in ((9000, "easy"), (9205, "hard")):
            ok, j_official, status = ev.evaluate_one(agent_class, raw, mission, seed, difficulty)
            row = run_job(str(agent_dir / "agent.py"), seed, difficulty)
            assert abs(row["J"] - j_official) < 1e-12 and row["status"] == status, (row, j_official, status)
            print(f"  map {seed}: official J {j_official:.4f} ({status}) == rl2 J {row['J']:.4f}; "
                  f"max act {row['max_act_ms']} ms")
    print("5. evaluation path OK")


def test_hint_sums(preset: str = "v13") -> None:
    """With the v13 guidance, a flight's reward sums to exactly (2 - J) + Phi(end) - Phi(start) + name bonuses
    (legacy potential hint, distances around tall buildings), on official maps flown by v8 (a learned policy,
    test input only) and on random-action flights."""
    from rl2.env import HINT_PRESETS, make_env
    from rl.env import potential

    sys.path.insert(0, str(ROOT / "rl" / "agent_template"))
    import policy_numpy

    v8 = Path(os.environ.get("RR_RUNS", "C:/Users/DELL/rr_runs")) / "agent_v8_ref" / "best_weights" / "policy.npz"
    params = policy_numpy.load_params(v8)   # Agent v8 (the old upload), kept outside submission/
    rng = np.random.default_rng(5)
    for ep, (seed, difficulty, pilot) in enumerate(((1000, "easy", "v8"), (3007, "hard", "v8"), (2003, "medium", "random"))):
        env = make_env(rank=ep, seed=7, hint=HINT_PRESETS[preset])
        obs, _ = env.reset(options={"map_seed": seed, "difficulty": difficulty})
        assert env._geo is not None, "geodesic map missing"
        phi_start = env._phi
        assert abs(phi_start - potential(env._raw(), env.shaping, env._geo)) < 1e-12
        total, done, info = 0.0, False, {}
        while not done:
            action = (policy_numpy.policy_action(params, obs) if pilot == "v8"
                      else rng.uniform(-1, 1, size=10).astype(np.float32))
            obs, r, done, info = env.step(action)
            total += r
        expected = 2.0 - info["J"] + (env._phi - phi_start) + env.shaping.name_bonus * info["named"]
        assert abs(total - expected) < 1e-6, (total, expected, info)
        assert abs(info["hint"] - (total - (2.0 - info["J"]))) < 1e-6
        print(f"  hint {pilot} flight {seed}: return {total:+.4f} = (2 - J {info['J']:.4f}) + hint {info['hint']:+.4f} "
              f"| {info['status']}, sites {info['served']}, named {info['named']}")
    print(f"6. guided reward sums OK ({preset})")


if __name__ == "__main__":
    import tools.fast_sim  # noqa: F401

    test_masking_and_replay()
    test_export_and_official_eval()
    test_reward_sums()
    test_hint_sums()
    test_hint_sums("low")
    print("ALL CHECKS PASSED")
