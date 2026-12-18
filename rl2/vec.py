"""Parallel environments for rl2: light worker processes (no torch), several environments each.

Workers both train (step / reset) and score agent folders with the official evaluate_one ("evaluate").
"""

from __future__ import annotations

import multiprocessing as mp
from functools import partial
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _worker(remote, parent_remote, settings: list[dict]) -> None:
    parent_remote.close()
    from rl2.env import make_env

    envs = [make_env(**s) for s in settings]
    while True:
        try:
            cmd, data = remote.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd == "step":
            obs, rewards, dones, infos = [], [], [], []
            for env, action in zip(envs, data):
                o, r, d, info = env.step(action)
                if d:
                    o, _ = env.reset()
                obs.append(o)
                rewards.append(r)
                dones.append(d)
                infos.append(info if d else None)
            remote.send((np.stack(obs), np.asarray(rewards, dtype=np.float32), np.asarray(dones), infos))
        elif cmd == "reset":
            remote.send(np.stack([env.reset()[0] for env in envs]))
        elif cmd == "mix":
            for env in envs:
                env.set_difficulty_mix(data)
            remote.send(None)
        elif cmd == "evaluate":
            from rl2.evaluate import run_job

            remote.send(run_job(*data))
        elif cmd == "close":
            remote.close()
            break


class VecEnv:
    def __init__(self, workers: int, envs_per_worker: int, seed: int, reward_mode: str,
                 difficulty_mix: Sequence[float], official_share: float, hint: dict | None = None) -> None:
        self.k = envs_per_worker
        self.num_envs = workers * envs_per_worker
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(workers)])
        self.processes = []
        for w, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            settings = [dict(rank=w * envs_per_worker + i, seed=seed, reward_mode=reward_mode,
                             difficulty_mix=tuple(difficulty_mix), official_share=official_share, hint=hint)
                        for i in range(envs_per_worker)]
            p = ctx.Process(target=_worker, args=(work_remote, remote, settings), daemon=True)
            p.start()
            self.processes.append(p)
            work_remote.close()

    def reset(self) -> np.ndarray:
        for remote in self.remotes:
            remote.send(("reset", None))
        return np.concatenate([remote.recv() for remote in self.remotes])

    def step(self, actions: np.ndarray):
        for w, remote in enumerate(self.remotes):
            remote.send(("step", actions[w * self.k:(w + 1) * self.k]))
        obs, rewards, dones, infos = [], [], [], []
        for remote in self.remotes:
            o, r, d, i = remote.recv()
            obs.append(o)
            rewards.append(r)
            dones.append(d)
            infos.extend(i)
        return np.concatenate(obs), np.concatenate(rewards), np.concatenate(dones), infos

    def set_mix(self, mix: Sequence[float]) -> None:
        for remote in self.remotes:
            remote.send(("mix", tuple(mix)))
        for remote in self.remotes:
            remote.recv()

    def evaluate(self, agent_dir: Path, seeds: list[tuple[int, str]]) -> list[dict]:
        agent_file = str((Path(agent_dir) / "agent.py").resolve())
        results: dict[int, dict] = {}
        busy: dict[Any, int] = {}
        next_job = 0
        for remote in self.remotes:
            if next_job >= len(seeds):
                break
            remote.send(("evaluate", (agent_file, int(seeds[next_job][0]), str(seeds[next_job][1]))))
            busy[remote] = next_job
            next_job += 1
        while busy:
            for remote in wait(list(busy)):
                results[busy.pop(remote)] = remote.recv()
                if next_job < len(seeds):
                    remote.send(("evaluate", (agent_file, int(seeds[next_job][0]), str(seeds[next_job][1]))))
                    busy[remote] = next_job
                    next_job += 1
        return [results[i] for i in range(len(seeds))]

    def close(self) -> None:
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.processes:
            p.join(timeout=10)
