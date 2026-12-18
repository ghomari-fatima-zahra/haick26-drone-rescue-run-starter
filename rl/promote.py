"""Make a submission from a trained agent folder: copy it into submission/, build the ZIP, check it.

    .venv/Scripts/python rl/promote.py runs/v1/best_agent --name v1

1. Replaces the contents of submission/ with agent.py, policy_numpy.py and best_weights/policy.npz.
2. Builds dist/rescue_run_<name>.zip from those 3 files only (agent.py at the ZIP root).
3. Checks the ZIP against the rules: agent.py at the root, <= 20 MB, <= 200 files, nothing from rl/ or tools/.
4. Extracts it to dist/rescue_run_<name>/ and flies 1 sample map with the OFFICIAL simulator
   (no fast LiDAR), measuring the slowest act() call.
Then run the full official check on the extracted folder (printed at the end).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ("agent.py", "policy_numpy.py", "best_weights/policy.npz")
NOTES = "TRAINING.md"
MAX_BYTES = 20 * 1024 * 1024
MAX_FILES = 200


def training_notes(run_dir: Path) -> str:
    """A short, factual note for the organizers' compliance review, read from the run's logs."""
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = json.loads((run_dir / "best.json").read_text(encoding="utf-8")) if (run_dir / "best.json").exists() else {}
    lines = [
        "# How this policy was made",
        "",
        "The policy is a neural network trained only by reinforcement learning (PPO, Stable-Baselines3 2.9.2).",
        "At every decision the network alone outputs the 6 task preferences + HOLD (the official",
        "TrainingV2ActionAdapter picks the pending task with the highest one) and speed, turn and climb.",
        "There is no hand-written navigation, task-selection or safety rule in this submission.",
        "",
        "- Network: MLP 112 -> 256 -> 256 -> 10, Tanh (the PPO actor); inference here is its NumPy copy",
        "  (`policy_numpy.py`, checked against the PyTorch actor when training starts: difference about 1e-8).",
        "- Environment: the official `DroneRescueTrainingV2Env` on the public train split only.",
        "- Reward: the official training reward (sums to -J) plus potential-based shaping used only during",
        "  training: progress toward the nearest unserved site (mandatory sites first), a value per unserved",
        "  site and a damage cost. Being a difference of potentials, it cannot be farmed.",
        f"- PPO settings: gamma {config.get('gamma')}, GAE lambda {config.get('gae_lambda')}, "
        f"learning rate {config.get('lr')}, {config.get('n_epochs')} epochs, batch {config.get('batch_size')}.",
        "- Checkpoint chosen by the lowest mean J on the 30 public validation maps (official evaluate_one + scorer).",
    ]
    if best:
        lines.append(f"- This checkpoint: {best.get('tag')} after {best.get('steps'):,} training steps; "
                     f"validation mean J {best.get('mean_J'):.4f}, feasible {best.get('feasible'):.0%}.")
    lines += ["", "Training code and full logs (config, progress, evaluations) are kept by the team and can be",
              "shared with the organizers on request."]
    return "\n".join(lines) + "\n"


def copy_into_submission(source: Path) -> Path:
    target = ROOT / "submission"
    for name in FILES:
        if not (source / name).is_file():
            raise SystemExit(f"Missing {name} in {source}")
    if target.exists():
        shutil.rmtree(target)
    (target / "best_weights").mkdir(parents=True)
    for name in FILES:
        shutil.copy2(source / name, target / name)
    if (source.parent / "config.json").exists():
        (target / NOTES).write_text(training_notes(source.parent), encoding="utf-8")
    return target


def build_zip(folder: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES + ((NOTES,) if (folder / NOTES).exists() else ()):
            archive.write(folder / name, arcname=name)


def check_zip(zip_path: Path) -> list[str]:
    problems = []
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    if "agent.py" not in names:
        problems.append("agent.py is not at the ZIP root")
    if len(names) > MAX_FILES:
        problems.append(f"{len(names)} files (limit {MAX_FILES})")
    if zip_path.stat().st_size > MAX_BYTES:
        problems.append(f"{zip_path.stat().st_size} bytes (limit {MAX_BYTES})")
    for name in names:
        if name.startswith(("rl/", "tools/", "rescue_run/")) or "fast_sim" in name or "__pycache__" in name:
            problems.append(f"must not ship {name}")
    return problems


def fly_one_map(folder: Path, seed: int = 4000, difficulty: str = "easy") -> None:
    """Official simulator, official evaluate_one (only act() is wrapped to time it)."""
    sys.path.insert(0, str(ROOT))
    import evaluate_local as ev

    agent_class = ev.load_agent(folder / "agent.py")
    slowest = [0.0]
    original_act = agent_class.act

    def timed_act(self, observation):
        t0 = time.perf_counter()
        action = original_act(self, observation)
        slowest[0] = max(slowest[0], time.perf_counter() - t0)
        return action

    agent_class.act = timed_act
    raw, mission = ev.read_config()
    t0 = time.time()
    ok, score, status = ev.evaluate_one(agent_class, raw, mission, seed, difficulty)
    print(f"  Official flight on sample map {seed} ({difficulty}): status {status}, feasible {ok}, "
          f"J {score:.4f}, {time.time() - t0:.0f}s wall, slowest act() {1000 * slowest[0]:.1f} ms (limit 2000 ms)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("agent_dir", type=Path, help="e.g. runs/v1/best_agent")
    parser.add_argument("--name", required=True, help="version name, e.g. v1")
    args = parser.parse_args()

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
