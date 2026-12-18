# HAICK26 Rescue Run: project memory

## Goal
Lowest mean J on the hidden maps (lower is better), while obeying every rule.
Priority: no rule violation > both mandatory sites served (feasible) > no destruction or leaving the map > serve all 6 sites > serve early > less battery and distance.

## Verified rules (details and sources: RULES.md)
- **The policy must be learned (RL or another learning method).** Hand-coded heuristics and hybrid policies are forbidden. The network must choose the task and output speed/turn/climb. (README.md:3-5, :96-97)
- The agent sees 112 numbers: 32 LiDAR rays, own state, time left, 6 task blocks of 11 values, and the previous command. **It never sees the map.** (rescue_run/env/gym_training_v2.py:159-263)
- The action is 10 numbers: 6 task preferences, HOLD, then speed (-1 = stop, +1 = 12 m/s), turn (+1 = left, 90°/s) and climb (±3 m/s). The task choice does not move the drone.
- 10 decisions/s, at most 120 s per mission. A delivery counts as soon as the path enters a 5 m circle, at any speed and altitude. All 6 served means SUCCESS and an early end.
- J (feasible) = 0.40(1 - coverage) + 0.25 T_mand/120 + 0.15 battery used + 0.10 distance/1440 + 0.10 urgency. J (infeasible) is between 1.25 and 2.0. A crashed agent scores 2.0.
- Evaluation image: Python 3.11, numpy 2.2.6, torch 2.14.1 (CPU), gymnasium 1.4.0, SB3 2.9.2. 1 core, 1 GB, 2 s per action, 50 s per episode, ZIP ≤ 20 MB / 200 files. `agent.py` goes at the ZIP root.
- The final ranking uses 24 private seeds, run on the selected public-best ZIP.
- **How to submit (official guide, RULES.md 7b):** upload `submission.zip` as a new version of the team's **private Kaggle dataset** `teamlead-account/teamname`, shared with the organizer account(s) as "Can view". The daemon pulls the latest version every 5 min. No stdout output from the agent (JSON Lines protocol). `agent.py` at the ZIP root or one folder deep.
- The organizers **deleted the `train/` PPO kit** from the official repo (commit `73418a0`, 2026-12-17 23:40). Nothing else changed. Our local `train/` is a fallback only until they confirm it may be used. (RULES.md section 12)

## Working agreements
- Never edit the official files: `rescue_run/**`, `evaluate_local.py`, `configs/**`, `agent.py` (template), `scripts/**`.
- Our own code lives in `rl/` (our training code, written by us), `tools/` and `submission/`. Do not build on `train/` (deleted upstream) unless the organizers allow it.
- Pure RL only: no scripted pilot, no hand-written rule in the submission, no imitation of a scripted expert (not even in checks). Rules may appear only in the training reward.
- Before starting work each day, check for official updates: `git fetch origin && git log HEAD..origin/main`.
- `tools/fast_sim.py` is a bit-identical, vectorized LiDAR **for training and local scoring only**. Never put it in the submission ZIP.
- After every change, score on val: `.venv/Scripts/python tools/eval_parallel.py --agent-file submission/agent.py --seed-set val --tag <name>`. Report the table.
- Choose checkpoints by mean J on **val**, never by training reward. Only 75 training maps exist, so overfitting is a real risk.
- Before submitting, run the **official** `evaluate_local.py` once on `sample` with the exact ZIP contents.
- Keep training logs and code as proof that the policy is learned (organizer compliance review).
- Commit each working version as "vN: <change> | val J X".
- Explain every change in simple English in 3 lines: the user is a beginner, and English is not their first language.

## Our RL code (`rl/`)
- `rl/env.py`: official V2 env + potential-based reward shaping (distance to the nearest unserved site, mandatory first and optional +30 m, independent of the selection; value of unserved sites; damage; optional name bonus) + difficulty mix. Official reward still sums to -J; shaping sums to Phi(end) - Phi(start), so it cannot be farmed. Training only.
- `rl/check_env.py`: Step 3 check (hand-made situations + random flights). No scripted pilot anywhere.
- `rl/train.py`: SB3 PPO (MlpPolicy 256x256 Tanh, gamma 0.995, VecNormalize reward only). Curriculum easy -> all. Scores on the 30 val maps every `--eval-minutes` with the official evaluate_one; keeps `<out>/best_agent/`. Logs: config.json, progress.csv, eval.csv, train.log (compliance proof).
- `rl/worker.py` + `rl/vec.py`: light worker processes (no torch, 1 BLAS thread) that both train and score. Free RAM is only ~2 GB on this laptop.
- `rl/agent_template/`: the submission code (`agent.py` + `policy_numpy.py`, pure NumPy forward of the actor, then the official adapter). `rl/export.py` checks NumPy == SB3 (about 1e-8).
- `rl/promote.py`: agent folder (`<run>/best_agent` or a fixed `<run>/agents/step_N`) -> `submission/` -> `dist/rescue_run_<name>.zip` + copy `dist/submission.zip` (the file to upload) -> ZIP checks -> 1 official-simulator flight with stdout and memory checks.

## Commands (Windows, Git Bash)
- Environment: `.venv/Scripts/python` (Python 3.11, numpy 2.2.6, gymnasium 1.4.0, PyYAML 6.0.2, torch 2.14.1+cpu, SB3 2.9.2).
- Check the reward: `.venv/Scripts/python rl/check_env.py`
- Train: `.venv/Scripts/python -u rl/train.py --minutes 120 --workers 16 --eval-minutes 8 --out runs/<name>` (add `--resume runs/<old>` to continue).
- Score any agent: `.venv/Scripts/python tools/eval_parallel.py --agent-file <folder>/agent.py --seed-set val`
- Package: `.venv/Scripts/python rl/promote.py runs/<name>/best_agent --name vN`, then the printed official `evaluate_local.py` check on the extracted folder.

## Status
- Ready to upload: `dist/submission.zip` = runs/v2 step 2,203,856, val J 1.855, 0% feasible (a "safety" entry; placeholder is 2.0). Not confirmed uploaded yet.
- Known problem (v1, 860 k steps): the policy is too careful: 1-3 m/s, about 0.5 m altitude, 1 site served, all TIME_LIMIT. Cause: immediate crash penalties vs the end-of-flight infeasibility penalty hidden by gamma 0.995.
- v2 running since 02:46 (resumed from v1): gamma 0.998, per-meter 0.003, name bonus 0.1, all difficulties, 16 workers x 2 envs = about 2,000 steps/s.
- Speed lessons: one BLAS thread per process (OMP/OPENBLAS_NUM_THREADS=1) gave 4x; 2 envs per worker gave 2.6x (Windows pipes are slow); the collision pre-filter is exact (identical flights).
- Next step: promote the best checkpoint to the v1 ZIP as soon as val J is clearly below 2 with some feasible maps; keep training.
- Open questions for organizers: deadline and time zone, submissions per day, whether the 50 s limit includes simulator time, whether imitation of a scripted expert counts as "learned", whether the deleted `train/` kit may still be used.
