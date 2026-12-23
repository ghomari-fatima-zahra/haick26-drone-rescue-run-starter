"""Make a submission from a trained agent folder: copy it into submission/, build the ZIP, check it.

    .venv/Scripts/python rl/promote.py runs/v1/best_agent --name v1

1. Replaces the contents of submission/ with agent.py, policy_numpy.py and best_weights/policy.npz.
2. Builds dist/rescue_run_<name>.zip from those files only (agent.py at the ZIP root), and copies it to
   dist/submission.zip: the file to upload to the team's Kaggle dataset (official submission guide).
3. Checks the ZIP against the rules: agent.py at the root, <= 20 MB uncompressed, <= 200 files,
   nothing from rl/, tools/, .venv/, .git/ or __pycache__.
4. Extracts it to dist/rescue_run_<name>/ and flies 1 sample map with the OFFICIAL simulator
   (no fast LiDAR): slowest act() call, nothing printed to stdout by the agent, peak memory.
Then run the full official check on the extracted folder (printed at the end).

The agent folder may be <run>/best_agent or a fixed checkpoint <run>/agents/step_N (safer while training
runs, because best_agent is replaced at each new best).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILES = ("agent.py", "policy_numpy.py", "best_weights/policy.npz")
PROGRESSIVE_FILES = ("agent.py", "progressive_policy.py", "weights/policy.npz")   # rl/train_progressive.py


RNN_FILES = ("agent.py", "rnn_policy.py", "weights/policy.npz")   # rl2/ppo.py (recurrent agent from zero)


def files_of(source: Path) -> tuple[str, ...]:
    if (source / "progressive_policy.py").is_file():
        return PROGRESSIVE_FILES
    return RNN_FILES if (source / "rnn_policy.py").is_file() else FILES
NOTES = "TRAINING.md"
MAX_BYTES = 20 * 1024 * 1024
MAX_FILES = 200


def find_run_dir(source: Path) -> Path | None:
    """The training run folder (the one holding config.json) of <run>/best_agent or <run>/agents/step_N."""
    for folder in (source.parent, source.parent.parent):
        if (folder / "config.json").exists():
            return folder
    return None


def checkpoint_info(source: Path, run_dir: Path) -> dict:
    """Validation scores of this exact checkpoint: its eval.csv row for agents/step_N, else best.json."""
    if source.name.startswith("step_") and (run_dir / "eval.csv").exists():
        steps = int(source.name.split("_")[1])
        with open(run_dir / "eval.csv", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if int(row["steps"]) == steps:
                    return {"tag": source.name, "steps": steps, "mean_J": float(row["mean_J"]),
                            "feasible": float(row["feasible"])}
    best_file = run_dir / "best.json"
    return json.loads(best_file.read_text(encoding="utf-8")) if best_file.exists() else {}


def progressive_notes(source: Path, run_dir: Path) -> str:
    """Compliance note for a progressive network (rl/train_progressive.py), read from the run's logs."""
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = checkpoint_info(source, run_dir)
    with np.load(source / "weights" / "policy.npz") as weights:
        net = json.loads(str(weights["__config__"]))
    parts = [("a GRU memory" if net["rnn"] == "gru" else "a feed-forward layer"),
             ("self-attention between the 6 task blocks" if net["attention"] else "a shared task encoder"),
             ("a circular 1D convolution over the 32 LiDAR rays" if net["lidar"] == "conv" else "a LiDAR layer")]
    lines = [
        "# How this policy was made",
        "",
        "The policy is a progressive neural network (Rusu et al. 2016) trained only by reinforcement learning (PPO).",
        "- Column 1: our earlier PPO policy (Stable-Baselines3 2.9.2, MLP 115 -> 256 -> 256 -> 10, Tanh), frozen.",
        f"- Column 2: a new network trained by our own recurrent PPO: {', '.join(parts)}, lateral connections",
        "  from column 1's two hidden layers; its output is added to column 1's output (it started at exactly 0).",
        "At every decision the network alone outputs the 6 task preferences + HOLD (the official",
        "TrainingV2ActionAdapter picks the pending task with the highest one) and speed, turn and climb.",
        "The memory starts at zero in every episode. There is no hand-written navigation, task-selection,",
        "battery or safety rule in this submission. Inference is pure NumPy (`progressive_policy.py`).",
        "- Inputs: the official 112-value V2 observation + the drone's own altitude, x and y from the same",
        "  participant observation, scaled to [-1, 1] (`extra_features`).",
        "- Environment: the official `DroneRescueTrainingV2Env`, on the 75 public training maps and on maps",
        "  built by the official generator from random seeds (100,000 and up). Evaluation seeds never trained on.",
        "- Reward (column 2 training): the official J only, paid when it changes (rewards sum to exactly 2 - J).",
        "  No hints, no bonuses, no demonstrations.",
        f"- PPO: gamma {config.get('gamma')}, GAE lambda {config.get('lam')}, clip {config.get('clip')}, "
        f"learning rate {config.get('lr_col')}, {config.get('epochs')} epochs, sequences of {config.get('seq_len')} steps.",
        f"- Chosen by official mean J on {best.get('maps', '?')} maps (`{config.get('eval_sets')}`).",
    ]
    if best:
        lines.append(f"- This checkpoint: {best.get('tag')} after {best.get('steps'):,} training steps of column 2; "
                     f"mean J {best.get('mean_J'):.4f}, feasible {best.get('feasible'):.0%}.")
    lines += ["", "Training code and full logs (config, progress, evaluations) are kept by the team and can be",
              "shared with the organizers on request."]
    return "\n".join(lines) + "\n"


def rnn_notes(source: Path, run_dir: Path) -> str:
    """Compliance note for a recurrent agent trained from zero by rl2/ppo.py, read from the run's logs."""
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = checkpoint_info(source, run_dir)
    hint = config.get("hint") or "none"
    lines = [
        "# How this policy was made",
        "",
        "The policy is a recurrent neural network trained from zero only by reinforcement learning (our own PPO",
        "for recurrent networks, PyTorch; inference here is its pure NumPy copy, `rnn_policy.py`).",
        "At every decision the network alone outputs the task choice (the official TrainingV2ActionAdapter",
        "receives it) and speed, turn and climb. There is no hand-written navigation, task-selection or safety",
        "rule in this submission, and no imitation of any scripted pilot.",
        "",
        f"- Network: circular 1D convolution over the 32 LiDAR rays, self-attention between the 6 task blocks,",
        f"  a {config.get('rnn', 'gru').upper()} memory of {config.get('hidden')} units, then a task head and Beta speed/turn/climb heads.",
        "- Inputs: the official 112-value V2 observation (built by the official adapter) + the drone's own",
        "  altitude, x and y from the same participant observation, scaled to [-1, 1]. The map is never an input.",
        "- Environment: the official `DroneRescueTrainingV2Env`, on the public training maps and on maps built",
        "  by the official generator from random seeds (100,000 and up). Evaluation seeds were never trained on.",
        "- Reward (training only): the official J, paid when it changes (rewards sum to exactly 2 - J).",
    ]
    if hint != "none":
        lines += [
            "  Plus potential-based hints that only exist during training and sum to Phi(end) - Phi(start):",
            "  shorter remaining route (around tall buildings) through the unserved mandatory sites, then the",
            "  nearest optional site, a value per optional site, battery use, damage and altitude up to 25 m;",
            "  and a small bonus when the served site was the one the network had selected.",
        ]
    lines += [
        f"- PPO: gamma {config.get('gamma')}, GAE lambda {config.get('lam')}, clip {config.get('clip')}, "
        f"learning rate {config.get('lr')} -> {config.get('lr_end')}, {config.get('epochs')} epochs, "
        f"sequences of {config.get('seq_len')} steps.",
        f"- Checkpoints were scored on 300 fresh maps (`{config.get('eval_sets')}`) with the official",
        "  evaluate_one and scorer.",
    ]
    if best:
        lines.append(f"- This checkpoint: {best.get('tag')} after {best.get('steps'):,} training steps; "
                     f"mean J {best.get('mean_J'):.4f}, feasible {best.get('feasible'):.0%}.")
    lines += ["", "Training code and full logs (config, progress, evaluations) are kept by the team and can be",
              "shared with the organizers on request."]
    return "\n".join(lines) + "\n"


def training_notes(source: Path, run_dir: Path) -> str:
    """A short, factual note for the organizers' compliance review, read from the run's logs."""
    if (source / "progressive_policy.py").is_file():
        return progressive_notes(source, run_dir)
    if (source / "rnn_policy.py").is_file():
        return rnn_notes(source, run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = checkpoint_info(source, run_dir)
    eval_sets = best.get("eval_sets") or config.get("eval_sets") or "val"
    map_count = best.get("maps")
    if map_count is None:  # Older runs and individual steps only logged the seed sets.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from rl.evaluate import eval_seeds

        map_count = len(eval_seeds(eval_sets))
    with np.load(source / "best_weights" / "policy.npz") as weights:
        sizes = [weights["W0"].shape[0]] + [weights[f"W{i}"].shape[1] for i in range(len(weights.files)) if f"W{i}" in weights]
        sizes.append(weights["Wa"].shape[1])
    inputs = sizes[0]
    lines = [
        "# How this policy was made",
        "",
        "The policy is a neural network trained only by reinforcement learning (PPO, Stable-Baselines3 2.9.2).",
        "At every decision the network alone outputs the 6 task preferences + HOLD (the official",
        "TrainingV2ActionAdapter picks the pending task with the highest one) and speed, turn and climb.",
        "There is no hand-written navigation, task-selection or safety rule in this submission.",
        "",
        f"- Network: MLP {' -> '.join(str(s) for s in sizes)}, Tanh (the PPO actor); inference here is its NumPy copy",
        "  (`policy_numpy.py`, checked against the PyTorch actor when training starts: difference about 1e-8).",
    ]
    if inputs > 112:
        lines += [
            "- Inputs: the official 112-value V2 observation (built by the official adapter) + the drone's own",
            "  altitude, x and y from the same participant observation, scaled to [-1, 1] (`extra_features`).",
        ]
    if config.get("reward_mode") == "jnow":
        lines += [
            "- Environment: the official `DroneRescueTrainingV2Env`, on the 75 public training maps and on more",
            "  maps built by the official generator from random seeds (100,000 and up). Validation and sample",
            "  seeds were never trained on.",
            "- Reward (training only): the official J, paid when it changes. After each step the official",
            "  scorer gives J as if the flight ended now; the reward is its improvement, so a flight's rewards",
            "  sum to exactly 2 - J. Plus potential-based hints (cannot be farmed: they sum to Phi(end) -",
            "  Phi(start)): shorter remaining route through the unserved mandatory sites, then the nearest",
            "  optional site, a value per optional site, a damage cost, and altitude up to the 25 m ceiling;",
            "  and a small bonus when the served site was the one the network had selected.",
        ]
    else:
        lines += [
            "- Environment: the official `DroneRescueTrainingV2Env` on the public train split only.",
            "- Reward: the official training reward (sums to -J) plus potential-based shaping used only during",
            "  training: progress toward the nearest unserved site (mandatory sites first), a value per unserved",
            "  site and a damage cost. Being a difference of potentials, it cannot be farmed.",
        ]
    lines += [
        f"- PPO settings: gamma {config.get('gamma')}, GAE lambda {config.get('gae_lambda')}, "
        f"learning rate {config.get('lr')}, {config.get('n_epochs')} epochs, batch {config.get('batch_size')}.",
        f"- We evaluated mean J on {map_count} maps (`{eval_sets}`) with the official evaluate_one and scorer.",
    ]
    if best:
        lines.append(f"- This checkpoint: {best.get('tag')} after {best.get('steps'):,} training steps; "
                     f"validation mean J {best.get('mean_J'):.4f}, feasible {best.get('feasible'):.0%}.")
    lines += ["", "Training code and full logs (config, progress, evaluations) are kept by the team and can be",
              "shared with the organizers on request."]
    return "\n".join(lines) + "\n"


def copy_into_submission(source: Path) -> Path:
    target = ROOT / "submission"
    files = files_of(source)
    for name in files:
        if not (source / name).is_file():
            raise SystemExit(f"Missing {name} in {source}")
    if target.exists():
        shutil.rmtree(target)
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target / name)
    run_dir = find_run_dir(source)
    if run_dir is not None:
        (target / NOTES).write_text(training_notes(source, run_dir), encoding="utf-8")
    return target


def build_zip(folder: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files_of(folder) + ((NOTES,) if (folder / NOTES).exists() else ()):
            archive.write(folder / name, arcname=name)


def check_zip(zip_path: Path) -> list[str]:
    problems = []
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        uncompressed = sum(info.file_size for info in archive.infolist())
    if "agent.py" not in names:
        problems.append("agent.py is not at the ZIP root")
    if len(names) > MAX_FILES:
        problems.append(f"{len(names)} files (limit {MAX_FILES})")
    if uncompressed > MAX_BYTES:
        problems.append(f"{uncompressed} bytes uncompressed (limit {MAX_BYTES})")
    for name in names:
        if (name.startswith(("rl/", "tools/", "rescue_run/", ".venv/", ".git/"))
                or "fast_sim" in name or "__pycache__" in name):
            problems.append(f"must not ship {name}")
    return problems


def peak_memory_mb() -> float:
    """Peak memory of this whole process (simulator + agent), in MB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        if not get_info(get_process(), ctypes.byref(counters), counters.cb):
            return float("nan")
        return counters.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def fly_one_map(folder: Path, seed: int = 4000, difficulty: str = "easy") -> None:
    """Official simulator, official evaluate_one. The agent's own calls are wrapped only to time them
    and to catch anything they print to stdout (reserved for the evaluator's JSON Lines protocol)."""
    sys.path.insert(0, str(ROOT))
    import evaluate_local as ev

    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        agent_class = ev.load_agent(folder / "agent.py")
    slowest = [0.0]
    original_init, original_reset, original_act = agent_class.__init__, agent_class.reset, agent_class.act

    def quiet_init(self, config):
        with contextlib.redirect_stdout(printed):
            original_init(self, config)

    def quiet_reset(self):
        with contextlib.redirect_stdout(printed):
            return original_reset(self)

    def timed_act(self, observation):
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(printed):
            action = original_act(self, observation)
        slowest[0] = max(slowest[0], time.perf_counter() - t0)
        return action

    agent_class.__init__, agent_class.reset, agent_class.act = quiet_init, quiet_reset, timed_act
    raw, mission = ev.read_config()
    t0 = time.time()
    ok, score, status = ev.evaluate_one(agent_class, raw, mission, seed, difficulty)
    print(f"  Official flight on sample map {seed} ({difficulty}): status {status}, feasible {ok}, "
          f"J {score:.4f}, {time.time() - t0:.0f}s wall, slowest act() {1000 * slowest[0]:.1f} ms (limit 2000 ms)")
    stdout_text = printed.getvalue()
    print(f"  Agent output on stdout: {'NONE (good)' if not stdout_text else repr(stdout_text[:200]) + '  <- MUST FIX'}")
    print(f"  Peak memory of the whole process (simulator + agent): {peak_memory_mb():.0f} MB (limit 1024 MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent_dir", type=Path, help="e.g. runs/v1/best_agent")
    parser.add_argument("--name", required=True, help="version name, e.g. v1")
    args = parser.parse_args()
    if (ROOT / "dist" / f"rescue_run_{args.name}.zip").exists():
        raise SystemExit(f"dist/rescue_run_{args.name}.zip already exists: choose a new --name (never overwrite)")

    submission = copy_into_submission(args.agent_dir)
    print(f"1. Copied {args.agent_dir} into {submission}")
    zip_path = ROOT / "dist" / f"rescue_run_{args.name}.zip"
    build_zip(submission, zip_path)
    print(f"2. Built {zip_path} ({zip_path.stat().st_size / 1024:.0f} KB)")
    problems = check_zip(zip_path)
    if problems:
        print("3. ZIP check FAILED: " + "; ".join(problems))
        return 1
    with zipfile.ZipFile(zip_path) as archive:
        print(f"3. ZIP check passed: {archive.namelist()}")
    upload = ROOT / "dist" / "submission.zip"
    shutil.copy2(zip_path, upload)
    print(f"   Copied to {upload}: the file to upload as a new version of the team's Kaggle dataset")
    extracted = ROOT / "dist" / f"rescue_run_{args.name}"
    if extracted.exists():
        shutil.rmtree(extracted)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extracted)
    print(f"4. Extracted to {extracted}; test flight with the official simulator:")
    fly_one_map(extracted)
    print("\nFull official check (about 15-20 minutes):")
    print(f"  .venv/Scripts/python -u evaluate_local.py --agent-file {extracted.relative_to(ROOT).as_posix()}/agent.py"
          " --seed-set sample")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
