"""Worker process for our parallel training environments. It never imports torch or Stable-Baselines3.

Each worker runs SEVERAL environments, so one message carries several steps (messages between
processes are slow on Windows). It also answers one extra command, "evaluate": score a submission
folder on one validation map with the official evaluator. So the same processes train and score.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence


def env_worker(remote: Any, parent_remote: Any, env_fns: Sequence[Callable[[], Any]]) -> None:
    parent_remote.close()
    envs = [fn() for fn in env_fns]
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                results = []
                for env, action in zip(envs, data):
                    observation, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    info["TimeLimit.truncated"] = truncated and not terminated
                    reset_info: dict = {}
                    if done:
                        info["terminal_observation"] = observation
                        observation, reset_info = env.reset()
                    results.append((observation, reward, done, info, reset_info))
                remote.send(results)
            elif cmd == "reset":
                results = []
                for env, (seed, options) in zip(envs, data):
                    maybe_options = {"options": options} if options else {}
                    results.append(env.reset(seed=seed, **maybe_options))
                remote.send(results)
            elif cmd == "evaluate":
                from rl.evaluate import run_job

                remote.send(run_job(*data))
            elif cmd == "get_spaces":
                remote.send((envs[0].observation_space, envs[0].action_space))
            elif cmd == "env_method":
                name, args, kwargs, local = data
                remote.send([envs[i].get_wrapper_attr(name)(*args, **kwargs) for i in local])
            elif cmd == "get_attr":
                name, local = data
                try:
                    remote.send(("ok", [envs[i].get_wrapper_attr(name) for i in local]))
                except AttributeError as exc:
                    remote.send(("error", exc))
            elif cmd == "set_attr":
                name, value, local = data
                for i in local:
                    setattr(envs[i], name, value)
                remote.send(None)
            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break
            else:
                raise NotImplementedError(f"`{cmd}` is not implemented in the worker")
        except (EOFError, KeyboardInterrupt):
            break
