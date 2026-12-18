"""Parallel environments for SB3 with light workers (rl/worker.py: no torch, several envs each).

One message per worker per step carries envs_per_worker steps, because messages between processes
are slow on Windows. The workers can also score submission folders on validation maps.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from rl.worker import env_worker


class LightSubprocVecEnv(VecEnv):
    def __init__(self, env_fns: list[Callable[[], Any]], envs_per_worker: int = 1) -> None:
        k = int(envs_per_worker)
        if k < 1 or len(env_fns) % k:
            raise ValueError("the number of environments must be a multiple of envs_per_worker")
        self.k = k
        self.waiting = False
        self.closed = False
        ctx = mp.get_context("spawn")
        groups = [env_fns[i:i + k] for i in range(0, len(env_fns), k)]
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in groups], strict=True)
        self.processes = []
        for work_remote, remote, group in zip(self.work_remotes, self.remotes, groups, strict=True):
            # Each env_fn is a functools.partial of a module-level function: plain pickle is enough.
            process = ctx.Process(target=env_worker, args=(work_remote, remote, group), daemon=True)
            process.start()
            self.processes.append(process)
            work_remote.close()
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super().__init__(len(env_fns), observation_space, action_space)

    # ---- stepping -------------------------------------------------------------------------
    def step_async(self, actions: np.ndarray) -> None:
        for w, remote in enumerate(self.remotes):
            remote.send(("step", actions[w * self.k:(w + 1) * self.k]))
        self.waiting = True

    def step_wait(self):
        results = []
        for remote in self.remotes:
            results.extend(remote.recv())
        self.waiting = False
        observations, rewards, dones, infos, self.reset_infos = zip(*results)
        return np.stack(observations), np.stack(rewards), np.stack(dones), list(infos)

    def reset(self):
        for w, remote in enumerate(self.remotes):
            remote.send(("reset", [(self._seeds[i], self._options[i])
                                   for i in range(w * self.k, (w + 1) * self.k)]))
        results = []
        for remote in self.remotes:
            results.extend(remote.recv())
        observations, self.reset_infos = zip(*results)
        self.reset_infos = list(self.reset_infos)
        self._reset_seeds()
        self._reset_options()
        return np.stack(observations)

    def close(self) -> None:
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for process in self.processes:
            process.join()
        self.closed = True

    # ---- attributes and methods of the environments ------------------------------------------
    def _targets(self, indices) -> dict[int, list[int]]:
        if indices is None:
            indices = range(self.num_envs)
        elif isinstance(indices, int):
            indices = [indices]
        by_worker: dict[int, list[int]] = {}
        for i in indices:
            by_worker.setdefault(i // self.k, []).append(i % self.k)
        return by_worker

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        targets = self._targets(indices)
        for w, local in targets.items():
            self.remotes[w].send(("get_attr", (attr_name, local)))
        values: list[Any] = []
        for w in targets:
            status, payload = self.remotes[w].recv()
            if status == "error":
                raise payload
            values.extend(payload)
        return values

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        targets = self._targets(indices)
        for w, local in targets.items():
            self.remotes[w].send(("set_attr", (attr_name, value, local)))
        for w in targets:
            self.remotes[w].recv()

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> list[Any]:
        targets = self._targets(indices)
        for w, local in targets.items():
            self.remotes[w].send(("env_method", (method_name, method_args, method_kwargs, local)))
        values: list[Any] = []
        for w in targets:
            values.extend(self.remotes[w].recv())
        return values

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False for _ in range(len(list(self._targets_flat(indices))))]

    def _targets_flat(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else indices

    def get_images(self) -> Sequence[np.ndarray | None]:
        return [None for _ in range(self.num_envs)]

    # ---- scoring ---------------------------------------------------------------------------
    def evaluate(self, agent_dir: Path, seeds: list[tuple[int, str]], detailed: bool = False) -> list[dict]:
        """Score agent_dir on each (seed, difficulty), spreading the maps over all workers."""
        if self.waiting:
            raise RuntimeError("cannot evaluate while a step is running")
        agent_file = str((Path(agent_dir) / "agent.py").resolve())
        jobs = list(seeds)
        results: dict[int, dict] = {}
        busy: dict[Any, int] = {}
        next_job = 0
        for remote in self.remotes:
            if next_job >= len(jobs):
                break
            seed, difficulty = jobs[next_job]
            remote.send(("evaluate", (agent_file, int(seed), str(difficulty)) + ((True,) if detailed else ())))
            busy[remote] = next_job
            next_job += 1
        while busy:
            for remote in wait(list(busy)):
                results[busy.pop(remote)] = remote.recv()
                if next_job < len(jobs):
                    seed, difficulty = jobs[next_job]
                    remote.send(("evaluate", (agent_file, int(seed), str(difficulty)) + ((True,) if detailed else ())))
                    busy[remote] = next_job
                    next_job += 1
        return [results[i] for i in range(len(jobs))]
