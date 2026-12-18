"""Checks for the progressive network (run before any training; cheap: about 1 CPU core for ~1 minute).

    .venv/Scripts/python rl/test_progressive.py

1. Column 1 holds Agent v8's PPO weights exactly (== submission/best_weights/policy.npz, bit for bit).
2. With column 2 at zero, the NumPy policy outputs v8's actions bit for bit, on random inputs and along
   real flights on official maps (the actions of the two agents are compared at every decision).
3. NumPy export == PyTorch when column 2 is NOT zero (random weights), with episode resets.
4. Recurrent PPO replay: log-probabilities and values recomputed from stored chunks + stored memory (with
   episode starts inside chunks) equal the ones computed step by step.
5. Pure reward: with every hint weight 0, the J-now reward of a flight sums to exactly 2 - J.
Nothing here flies the drone by a rule: flights are flown by the learned networks.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from rl.progressive import ColumnConfig, ProgressiveActorCritic, build_agent_dir, check_export, numpy_module, numpy_params
from rl.train_progressive import V8_NPZ as _V8_NPZ, V8_ZIP

sys.path.insert(0, str(ROOT / "rl" / "agent_template"))
import policy_numpy  # noqa: E402  (Agent v8's own NumPy forward)

V8_NPZ = Path(_V8_NPZ)   # protected copy of the uploaded v8 weights (survives rl/promote.py)


def make(cfg: ColumnConfig) -> ProgressiveActorCritic:
    torch.manual_seed(0)
    m = ProgressiveActorCritic(cfg)
    m.load_base(V8_ZIP)
    return m


def test_weights(model) -> None:
    v8 = policy_numpy.load_params(V8_NPZ)
    mine = numpy_params(model)
    for k in ("W0", "b0", "W1", "b1", "Wa", "ba"):
        assert np.array_equal(v8[k], mine[k]), k
    print("1. column 1 == Agent v8 weights (bit for bit)")


def test_zero_identity(model) -> None:
    module = numpy_module()
    params = numpy_params(model)
    import json
    cfg = json.loads(str(params.pop("__config__")))
    v8 = policy_numpy.load_params(V8_NPZ)
    rng = np.random.default_rng(3)
    h = np.zeros((1, cfg["hidden"]), dtype=np.float32)
    for _ in range(2000):
        obs = rng.uniform(-1, 1, size=(1, 115)).astype(np.float32)
        a, delta, h = module.actor_step(params, cfg, obs, h)
        assert np.all(delta == 0.0)
        assert np.array_equal(a[0], policy_numpy.policy_action(v8, obs[0])), "differs from v8"
    print("2a. column 2 = 0: 2,000 random inputs give v8's action bit for bit")


def test_flights(model) -> None:
    """Fly official maps with the progressive agent (column 2 = 0) and with v8's submission side by side:
    both get the same observation at every step and must return the identical action."""
    import evaluate_local as ev
    from rescue_run.common.config import DroneConfig, LidarConfig, SimulationConfig
    from rescue_run.env.control_env import ControlEnvironment, PassthroughController
    from rescue_run.env.environment import Environment

    raw, mission_config = ev.read_config()
    with tempfile.TemporaryDirectory() as tmp:
        prog_class = ev.load_agent(build_agent_dir(model, Path(tmp) / "prog") / "agent.py")
        v8_class = ev.load_agent(ROOT / "submission" / "agent.py")
        for seed, difficulty in ((1000, "easy"), (2003, "medium"), (3007, "hard")):
            sim = dict(raw["simulation"])
            drone, lidar = DroneConfig(**sim.pop("drone")), LidarConfig(**sim.pop("lidar"))
            sim.update(difficulty=difficulty, drone=drone, lidar=lidar)
            env = ControlEnvironment(Environment(config=SimulationConfig(**sim), mission_config=mission_config),
                                     PassthroughController(hold_altitude=False))
            obs, _ = env.reset(seed=seed)
            agents = [c(ev.make_participant_config(raw, difficulty)) for c in (prog_class, v8_class)]
            for a in agents:
                a.reset()
            done, n = False, 0
            while not done:
                a1, a2 = agents[0].act(obs), agents[1].act(obs)
                assert a1 == a2, (seed, n, a1, a2)
                obs, _, term, trunc, _ = env.step(a1)
                done = term or trunc
                n += 1
            print(f"2b. map {seed} ({difficulty}): {n} decisions, every action identical to Agent v8")


def perturb(model, seed=1) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.r2.weight.copy_(0.05 * torch.randn(model.r2.weight.shape, generator=g))
        model.r2.bias.copy_(0.05 * torch.randn(model.r2.bias.shape, generator=g))


def test_export(cfg) -> None:
    model = make(cfg)
    perturb(model)
    r = check_export(model)
    assert r["action"] < 1e-5 and r["hidden"] < 1e-5, r
    print(f"3. export with column 2 != 0 ({cfg.rnn}, attention {cfg.attention}, lidar {cfg.lidar}): "
          f"action diff {r['action']:.1e}, memory diff {r['hidden']:.1e}")


def test_replay(cfg) -> None:
    model = make(cfg)
    perturb(model)
    E, T, L = 3, 40, 10
    rng = np.random.default_rng(5)
    obs = torch.from_numpy(rng.uniform(-1, 1, size=(T, E, 115)).astype(np.float32))
    starts = np.zeros((T, E), dtype=np.float32)
    starts[0] = 1
    starts[13, 0] = starts[27, 1] = starts[20, 2] = 1          # episode starts inside chunks
    ha, hc = model.zero_state(E), model.zero_state(E)
    us, logps, vals, ha0 = [], [], [], []
    for t in range(T):
        if t % L == 0:
            ha0.append(ha.clone())
        keep = torch.from_numpy(1 - starts[t])[:, None]
        hc = model.critic.step(obs[t], model.base(obs[t])[1], hc * keep).detach()
        vals.append(model.value_head(hc).detach())
        u, logp, ha, _ = model.act(obs[t], ha * keep)
        us.append(u)
        logps.append(logp)
    C = T // L
    o = obs.reshape(C, L, E, 115).transpose(1, 2).reshape(C * E, L, 115)
    s = torch.from_numpy(starts).reshape(C, L, E).transpose(1, 2).reshape(C * E, L)
    u = torch.stack(us).reshape(C, L, E, 10).transpose(1, 2).reshape(-1, 10)
    lp_ref = torch.stack(logps).reshape(C, L, E).transpose(1, 2).reshape(-1)
    v_ref = torch.stack(vals).reshape(C, L, E).transpose(1, 2).reshape(-1)
    _, _, saved = model.critic_rollout(obs.transpose(0, 1).contiguous(), model.zero_state(E),
                                       torch.from_numpy(starts.T.copy()), L)
    hc0 = saved.transpose(0, 1).reshape(C * E, -1)
    with torch.no_grad():
        lp, _, v, _ = model.evaluate(o, torch.stack(ha0).reshape(C * E, -1), hc0, s, u)
    assert torch.allclose(lp, lp_ref, atol=1e-4), (lp - lp_ref).abs().max()
    assert torch.allclose(v, v_ref, atol=1e-5), (v - v_ref).abs().max()
    print(f"4. recurrent replay ({cfg.rnn}): log-prob diff {(lp - lp_ref).abs().max():.1e}, "
          f"value diff {(v - v_ref).abs().max():.1e}")


def test_reward(model) -> None:
    from rl.env import make_env

    for ep, (seed, difficulty) in enumerate(((1000, "easy"), (3007, "hard"))):
        env = make_env("train", rank=ep, seed=3, reward_mode="jnow", scale=0.0, name_bonus=0.0, name_penalty=0.0)
        obs, _ = env.reset(options={"map_seed": seed, "difficulty": difficulty})
        rng = np.random.default_rng(ep)
        h = model.zero_state(1)
        total, done, info = 0.0, False, {}
        while not done:
            u, _, h, _ = model.act(torch.from_numpy(obs[None]), h)   # sampled: noisy flights
            obs, r, term, trunc, info = env.step(np.clip(u.numpy()[0], -1, 1))
            total += r
            done = term or trunc
            assert info["shaping_reward"] == 0.0
        assert abs(total - (2.0 - info["training_score"])) < 1e-6, (total, info)
        print(f"5. pure reward, map {seed}: return {total:.6f} = 2 - J ({info['training_score']:.4f}), "
              f"{info['episode_status']}")
    del rng


def test_replay_draw() -> None:
    """Failed-map replay only changes WHICH training map is drawn: share 1 draws only replay maps, share 0
    leaves the draw exactly as before, and seeds of the evaluation ranges (9000-99999) are refused."""
    from rl.env import make_env

    def draws(env, n):
        out = []
        for _ in range(n):
            env.reset()
            out.append(tuple(env.unwrapped._map))
        return out

    kw = dict(reward_mode="jnow", scale=0.0, name_bonus=0.0, name_penalty=0.0, difficulty_mix=(1, 1, 1))
    plain = draws(make_env("train", rank=0, seed=11, **kw), 4)
    env0 = make_env("train", rank=0, seed=11, **kw)
    env0.set_replay([(1003, "easy"), (123456, "hard")], 0.0)
    assert draws(env0, 4) == plain, "share 0 must not change the map draw"
    replay = [(1003, "easy"), (2010, "medium"), (3007, "hard")]
    env1 = make_env("train", rank=0, seed=11, **kw)
    env1.set_replay(replay, 1.0)
    got = draws(env1, 6)
    assert all(m in replay for m in got), got
    for bad in ((20005, "easy"), (40001, "easy"), (52099, "hard"), (9205, "hard")):
        try:
            env1.set_replay([bad], 0.5)
        except ValueError:
            continue
        raise AssertionError(f"evaluation seed {bad} was accepted for replay")
    print(f"6. replay: share 0 draw unchanged {plain}; share 1 draws only replay maps {got}; eval seeds refused")


def main() -> None:
    torch.set_num_threads(1)
    test_replay_draw()
    full = ColumnConfig()
    model = make(full)
    test_weights(model)
    test_zero_identity(model)
    test_flights(model)
    for cfg in (full, ColumnConfig(rnn="none", attention=False, lidar="mlp"),
                ColumnConfig(attention=False, lidar="mlp")):
        test_export(cfg)
        test_replay(cfg)
    test_reward(model)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
