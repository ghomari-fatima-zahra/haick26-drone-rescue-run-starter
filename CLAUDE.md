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
- `rl/env.py` (v3): official V2 env + **"J now" reward** (official J if the flight ended now; reward = its improvement each step; sums to exactly 2 - J) + potential hint (shortest tour through unserved mandatory sites 0.004/m, then nearest optional 0.001/m, 0.1 per optional site, damage 0.5, altitude 0.3 up to 25 m) + name bonus 0.1 + **generated maps** (random seeds 100,000+, 25% official train maps) + 3 extra inputs (own altitude, x, y; `rl/agent_template/policy_numpy.extra_features`, shared with the submission). `rl/check_env.py` checks all of it, including that the submission builds the identical input. `rl/diagnose.py <agent_dir>` prints what a policy does per flight (speed, altitude, sites, bumps).
- `rl/check_env.py`: hand-made situations + random flights (J-now sum = 2 - J, hint sum = Phi(end) - Phi(start), submission input identical). No scripted pilot anywhere.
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

## Status (2026-12-18 08:00)
- Board: score = 100 - 50 x J (user confirmed: J 0.55 -> 72). Top teams 91-92 (J ~0.16).
- Upload now: `dist/submission.zip` = **version 8** = rr_runs/v7 step 14,245,024 (commit 5534274): 115-map J 0.549, holdout2 0.547 (87%), official sample 0.552 (88%; 6002/6003 battery, 6004 mandatory missed). All 175 maps: 0.548 (~72.6 board).
- Previous upload v7 = step 13,283,680: 115-map 0.587, holdout2 0.573, official sample 0.466; all 175 maps 0.582 (~70.9). Better on the 25 sample maps only.
- Training-time scores equal the official evaluate_local J exactly (checked on all 25 sample maps).
- Run v8 (from v7 best, --reserve-weight 0.5): best 115-map 0.566 but holdout2 0.647 (hard maps 50% feasible): rejected. Run v9 (from v8 best, + --margin-weight 0.5): one score 0.610, then stopped at ~07:45 (not by Claude).
- Energy is the largest J part on feasible maps (v7, sample): energy 0.132, coverage 0.099, time 0.064, distance 0.053, urgency 0.020. Hovering alone costs 0.0031/s (37% of the battery in 120 s); climbing 5 -> 24 m costs ~0.19; a flight only ends early when all 6 sites are served.
- Someone else edited rl/env.py, rl/train.py, rl/promote.py, rl/check_env.py and added rl/flight_maps.py at 07:40-07:42 (optional_cap, --resume-best, best_vecnormalize.pkl). Not committed by Claude.
- Run folders are OUTSIDE OneDrive (`C:/Users/DELL/rr_runs/` on the laptop): cloud sync slowed training 3x.
- What worked: J-now reward; altitude hint (flies at ~24 m); battery hint (stopped battery waste); lr 1e-4, n_steps 512, batch 2048 (steady); v7 optional-site reward (optional_per_meter 0.004, optional_site_value 0.25, battery 0.25): 4.0-4.2/6 sites served, 6.5 m/s.
- What failed: full-route hint (v5 run): chased optional sites, mandatory fell; acting with sampled noise: no real gain.
- Problem now: after step 14.2M, v7 runs out of battery on 12-15 of 115 maps (each one is infeasible, J >= 1.25), so its 115-map score went back up to 0.67.
- Next run: resume from version 8's network (rr_runs/v8_best_resume holds v8-run weights; version 8 itself = rr_runs/v7_best_resume). The battery warnings (--reserve-weight, --margin-weight) have not helped yet on holdout2.
- Gap to the top: feasibility 85-92% (need ~100%), ~4/6 sites served (coverage = 40% of J), slow (~6.5 m/s).
- Selection: choose on 115 maps (val, sample, holdout = seeds 20000-22019); confirm on holdout2 (30000-32019) only before packaging: `rl/score.py <agent_dirs> --sets holdout2`. A new version must beat version 8: 115 maps 0.549 and holdout2 0.547.
- Open questions for organizers: deadline and time zone, submissions per day, whether the deleted `train/` kit may still be used.
