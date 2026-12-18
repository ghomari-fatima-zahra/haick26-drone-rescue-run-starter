# Rescue Run: verified rules

Every fact below was read in the official starter code. It was last checked against commit `73418a0` (2026-12-17 23:40, the latest; see section 12).
The source is given as `file:line`. **UNKNOWN** means the files do not say: ask the organizers.

## 1. What is allowed

| Rule | Source |
| --- | --- |
| **The policy must be learned.** Hand-coded heuristics and hybrid policies are forbidden. The learned policy must choose the task and steer. | `README.md:3-5`, `README.md:96-97` |
| No automatic check can prove a policy is learned, so organizers review compliance by hand. Keep training logs and code as proof. | `README.md:117-119` |
| Any algorithm, framework and model format is allowed. | `README.md:5-7`, `agent.py:1-6` |
| Evaluation image: Python 3.11, CPU-only PyTorch 2.14.1, NumPy 2.2.6, Gymnasium 1.4.0, PyYAML 6.0.2, Stable-Baselines3 2.9.2. Nothing else can be installed, and there is no network. | `README.md:20-23`, `README.md:100-102` |
| Limits: 1 CPU core, 1 GB RAM, 2 s per action, 60 s to start, 50 s wall time per episode, ZIP at most 20 MB and 200 files. | `configs/public_eval.yaml:58-70` |
| A crash, timeout or invalid action scores **J = 2.0** for that map (the worst possible). | `configs/public_eval.yaml:72-74` |

## 2. What the program sees (observation: 112 numbers, all in [-1, 1])

Built by `encode_training_v2_observation`, `rescue_run/env/gym_training_v2.py:159-263`.

| Index | Content |
| --- | --- |
| 0-31 | LiDAR: 32 rays, distance / 30 m. Ray 0 points straight ahead, and the rays go counter-clockwise every 11.25°. Only buildings **taller than the drone's current altitude** are seen. (`rescue_run/world/sensing.py:122-133`, `:189-194`) |
| 32-41 | Own state: forward speed, sideways speed, vertical speed, (altitude - 5 m)/5, battery, health, damage front, side, rear and body. |
| 42 | Time left / 120 s. |
| 43-108 | 6 task blocks of 11 values each, always in the same task-ID order: direction cos and sin (relative to the drone's heading), distance/250, distance/30 (capped), priority/5, mandatory, pending, selected, tension, time until activation, escalation rate. |
| 109-111 | The previous command (speed, turn, climb). |

**The program never sees the map.** Obstacle geometry is hidden, and only the LiDAR shows buildings. (`rescue_run/env/environment.py:338`)

## 3. What the program sends (action: 10 numbers)

`rescue_run/env/gym_training_v2.py:128-156`

| Index | Meaning |
| --- | --- |
| 0-5 | Preference for each of the 6 tasks. The highest pending one is selected. |
| 6 | Preference for HOLD (no task). Always allowed. |
| 7 | Speed command: **-1 means stop (0 m/s)** and **+1 means 12 m/s**. 0 means 6 m/s. (`rescue_run/drone/dynamics.py:199`) |
| 8 | Turn rate: +1 is full left at 90°/s, -1 is full right. (`dynamics.py:91-93`, `:200`) |
| 9 | Climb: +1 is 3 m/s up, -1 is 3 m/s down. (`dynamics.py:201`) |

- The task choice **does not move the drone**. In direct-control mode only speed, turn and climb move it. The choice only changes the "selected" flag in the observation. (`rescue_run/env/control_env.py:44-53`, `environment.py:899-912`)
- Speed changes by at most 4 m/s². Turn and climb rates follow the command with a 0.3 s lag. (`dynamics.py:65`, `:206-218`)

## 4. The world and the mission

| Fact | Source |
| --- | --- |
| Map 240 × 180 m. Physics step 0.05 s. **One decision every 0.1 s (10 Hz).** Each mission lasts at most **120 s** (1,200 decisions). | `configs/public_eval.yaml:5-9` |
| The start is always on the left edge: x ≈ 18 m, y ≈ 90 m, altitude 5 m, heading 0 (facing east, toward the sites). | `rescue_run/world/generator.py:307-313`, `environment.py:211-213` |
| There are always **6 sites** on a 3×2 grid spread across the map. Each has a **5 m radius**. **2 of them are mandatory**, chosen at random, and each has priority 1-5. | `generator.py:315-342`, `generator.py:35`, `configs/public_eval.yaml:33-40` |
| **A delivery counts the moment the drone's path enters a site's circle**, at any speed and any altitude, whether or not that task was selected. There is no need to slow down or stop. | `environment.py:1367-1421`, `rescue_run/eval/checks.py:545-580` |
| The mission ends with **SUCCESS** as soon as **all 6** sites are served. Otherwise it runs to 120 s (TIME_LIMIT). | `environment.py:1425-1445`, `:1242-1245` |
| Measured buildings per map: easy ≈ 54, medium ≈ 86, hard ≈ 120. Tallest 29.5 m. Taller than 25 m (the ceiling): 15% easy, 26% medium, 41% hard. | measured on the 75 train maps |
| Altitude is limited to 0-25 m, and the physics clamps it, so this can't be broken. | `dynamics.py:232-238`, `checks.py:89-109` |

## 5. Battery, crashes and failures

- Battery drain per second = (0.0031 + 0.008 × (speed/12)² + 0.01 × climb speed) × (1 + 1.5 × body damage). (`rescue_run/drone/battery.py:20-25`)
  - Hovering: 0.31%/s. Full speed: 1.11%/s, which empties the battery in ~90 s. Climbing at 3 m/s adds 3%/s.
- An **ordinary collision does not end the mission**. The drone stops, takes damage and continues. Front hits also shorten the LiDAR range. (`environment.py:1551-1594`, `README.md:42-44`)
- The mission **fails** (hard failure) if the drone is **destroyed** (body damage ≥ 1.0 or mean damage ≥ 0.85), **leaves the map** or **empties the battery**. (`environment.py:1589-1594`, `:1336-1353`, `configs/public_eval.yaml:30-31`)

## 6. The score J (lower is better)

`rescue_run/eval/scoring.py:1-21`, `:202-209`, weights in `configs/public_eval.yaml:51-53`

- **Feasible** (both mandatory sites served, no hard failure):
  `J = 0.40 × (1 - coverage) + 0.25 × T/120 + 0.15 × battery used + 0.10 × distance/1440 + 0.10 × urgency`
  - coverage = priority-weighted share of all 6 sites served.
  - T = priority-weighted mean time (s) at which the **mandatory** sites were served.
  - distance = 3D path flown, in m (1440 = 12 m/s × 120 s).
  - urgency = waiting cost summed over tasks, normalized (usually small).
  - Feasible J is always between 0 and 1.
- **Infeasible:** `J = 1.25 + 0.75 × (1 - mandatory progress)`, which is between 1.25 and 2.0.
- Final score = **mean J** over maps. Ties go to higher feasibility, then more completed runs. (`README.md:108-112`)
- The leaderboard uses hidden public seeds. **The final ranking uses 24 private seeds**, run on the team's selected best ZIP. (`README.md:106-116`)
- The training reward in `configs/training_reward_v2.yaml` uses the same five terms and the same weights. Its sum over an episode equals **-J**. (`gym_training_v2.py:612-618`)

### What this means for strategy

1. **Both mandatory sites, with no destruction and no leaving the map, matter most.** One failed map (J ≥ 1.25) costs more than ten small improvements.
2. **Serve all 6 sites.** Each missing site costs up to 0.40 × its priority share, and serving all 6 also **ends the mission early**, which saves battery (0.15) and distance (0.10).
3. **Serve the mandatory sites early** (0.25 × T/120).
4. **Fly through sites without slowing down.** Only entering the circle matters.
5. Climbing over buildings costs battery. Use it only when it shortens the route a lot.

## 7. Submission

| Fact | Source |
| --- | --- |
| A ZIP with `agent.py` at the root (no wrapping folder), plus weights and helpers. Load files relative to `Path(__file__).resolve().parent`. | `README.md:76-92` |
| `Agent(config)`, then `reset()`, then `act(observation_dict)`, which returns `{"type": "control", "task_id": int or None, "command": [speed, turn, climb]}`. Values must be finite and in [-1, 1]. | `agent.py`, `evaluate_local.py:107-117` |
| Upload the ZIP as a new version of a Kaggle dataset (from the training kit notes). | `README_TRAINING.md:9` |
| Local check: `python evaluate_local.py --agent-file submission/agent.py --seed-set val` (30 maps: 10 easy, 10 medium, 10 hard). | `README.md:66-73`, `configs/splits.yaml` |

### 7b. Official submission guide (Kaggle page, pasted by the user on 2026-12-18)

| Fact | What we do |
| --- | --- |
| The **team leader** creates a Kaggle **Dataset** (not a competition upload), visibility **Private**, slug exactly `teamlead-account/teamname`. Kaggle makes the slug from the title, so the title must be the team name. | The user (or the team leader) does this once. |
| Add every teammate as a collaborator, and the **organizer/evaluator account(s)** with **Can view**. Without viewer access the evaluation server cannot download the ZIP, so there is no score. | The account names are not in the guide: get them from the organizers. |
| Upload one ZIP named `submission.zip`. `agent.py` (exact lowercase name, top-level class `Agent`) at the ZIP root or inside **at most one** top-level folder. Rejected: loose `.py`/`.ipynb`, `Agent.py`, `a/b/agent.py`, symlinks, > 20 MB **uncompressed**, > 200 files, `.venv/`, `__pycache__/`, `.git/`. | `rl/promote.py` builds `dist/submission.zip` and checks all of this. |
| **To update:** open the same dataset, **New Version**, upload the new `submission.zip`, keep the same slug. The evaluation daemon pulls the latest version **every 5 minutes** and updates the live leaderboard. There is no separate "Submit" button. | Each improvement = one new dataset version. |
| The learned policy must choose both the pending `task_id` (or `None` for HOLD) and `[speed, turn, climb]`. The wrapper may load the model and convert between the training and submission APIs; it must not add a hand-coded target selector or flight controller. `TrainingV2ActionAdapter` is allowed: it only converts. | Our `agent.py` is the network + the official adapter, nothing else. |
| **Never print to stdout**: it is reserved for the evaluator's JSON Lines protocol. Diagnostics go to stderr. | `promote.py` checks that the agent prints nothing (redirects stdout around `__init__`, `reset`, `act`). |
| CPU only: 1 core, 1024 MB RAM, offline, Python 3.11, no installs at runtime. Image: NumPy 2.2.6, torch 2.14.1 CPU, Gymnasium 1.4.0, SB3 2.9.2, PyYAML 6.0.2, the trusted `rescue_run` API. | Our agent uses NumPy + `rescue_run` only. Measured: slowest `act()` 3.4 ms, whole process (simulator + agent) 62 MB peak. |
| Official starter repo: `SchoolofAI-Algiers/haick26-drone-rescue-run-starter`. Local check: `python evaluate_local.py --seed-set sample` (or `val`). Organizer ingestion and Docker evaluation are authoritative. | Its `main` is still `73418a0` on 2026-12-18 03:10: nothing new since section 12. |

## 8. Seeds

| Set | Seeds | Use |
| --- | --- | --- |
| train | 1000-1024 easy, 2000-2024 medium, 3000-3024 hard | training |
| val | 9000-9009 easy, 9100-9109 medium, 9200-9209 hard | choosing checkpoints |
| sample | 4000-4008, 5000-5008, 6000-6006 | extra check (25 maps) |
| live / private | hidden | leaderboard / final |

**Only 75 training maps exist**, so a policy can memorize them. Always judge a checkpoint on **val**, never on train.

## 9. Measured on this laptop (Intel i7-13700H, 20 threads)

- Official simulator: **27 steps/s**, so a full 120 s mission takes ~45 s, mostly in LiDAR code.
- `tools/fast_sim.py` (our patch, training only, never submitted) gives **244 steps/s**. Its readings are bit-identical on 4,800 test poses.
- `tools/eval_parallel.py` runs the official `evaluate_one` and scorer on many maps at once: 30 val maps in ~40 s. On all 25 sample maps it matched the official `evaluate_local.py` (16 min 53 s) map by map.
- `train/ppo.py` (our local copy of a kit the organizers later **removed**; see section 12) originally used `fork`, which does not exist on Windows. It is fixed to use `spawn` there and loads the fast LiDAR in each worker. With 16 workers: ~680 training steps/s including updates and evaluation, which is ~2.5 M steps/hour.

## 10. UNKNOWN: ask the organizers

1. **The competition deadline and time zone** (the Kaggle page is private and needs sign-in).
2. How many submissions per day are allowed?
3. Does the 50 s episode wall time include the simulator's own time? The official simulator alone needs ~45 s on a fast laptop.
4. Is `submission/` (NumPy MLP inference + placeholder `policy.npz`, still in the repo) an official template that everyone may use?
5. Does "hybrid" forbid observation preprocessing, action clipping or smoothing inside `agent.py`?
6. **The `train/` PPO kit was deleted from the official repo (section 12). May teams still use it, or must training code be their own?**
7. **Which organizer/evaluator Kaggle account(s) must be added to the dataset with "Can view"?** (Not named in the submission guide.)

## 11. Baselines measured locally

| Policy | Seed set | Mean J | Feasible | Notes |
| --- | --- | --- | --- | --- |
| Included `submission/best_weights/policy.npz` | sample (25) | 2.0000 | 0% | Official `evaluate_local.py`. The weights are almost the untrained starting network. |
| Included `submission/best_weights/policy.npz` | val (30) | 1.9917 | 0% | `tools/eval_parallel.py` |
| `train/ppo.py`, 4 min (164 k steps) | val (9) | 2.0000 | 0% | The pipeline works. Too short to learn anything. |

**Target for the first real model:** feasible on most easy val maps, which means mean J well below 1.25 on easy.

## 12. Changes to the official starter

Check for new changes with `git fetch origin && git log HEAD..origin/main`. The ZIP downloaded on 2026-12-18 matched `origin/main` file by file.

| When | Commit | Change | Effect on us |
| --- | --- | --- | --- |
| 2026-12-17 23:40 | `73418a0` "fix structure" (Faycal214) | **Deleted `train/`**: `ppo.py`, `nnpolicy.py`, `package.sh`, `run_30m_submit.sh`. Nothing else changed: README, configs, simulator, scorer and `submission/` are byte-identical. `README_TRAINING.md` still describes the deleted kit. | The training kit is no longer part of the official starter. Our scores and tools stay valid. Until the organizers say it may be used, we train with our own code (Stable-Baselines3 PPO, which is in the judges' image). Our local copy of `train/` stays as a fallback only. |
| 2026-12-17 19:47 | `669a30c` | Added `train/` and `submission/` | The version we first read. |
