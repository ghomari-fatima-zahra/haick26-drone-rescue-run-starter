# Run the training on a second PC (same time as the laptop)

The second PC runs a DIFFERENT experiment than the laptop, so the two never repeat each other:
- Laptop: `rl/chain.py` default stages (s1_bold128 -> s2_gru256 -> ...).
- Second PC: stages `p2_...` (bigger memory 256 + gamma 0.999 from Agent v8, then continue / unfreeze / polish).
Pure RL, pure J-now reward, same rules. Every stage is kept only if it beats the best so far on fresh_select
AND on fresh_check (rl/chain.py). The second PC does NOT run the final check (`--no-final`): fresh_confirm2
stays unused until both PCs are compared on the laptop.

About the GPU: this training is limited by the drone simulator, which runs on the CPU (about 60% of the time).
The network is small (about 400,000 numbers), so the code trains on the CPU. What makes the second PC useful is
its CPU threads: it doubles the number of experiments.

## 1. Install (once)
1. Install **Python 3.11** (python.org, 64-bit). Other versions are not the evaluation version.
2. Unzip the package to a folder **outside OneDrive** (cloud sync made training 3x slower), for example `C:\haick`.
   You get `C:\haick\project` (the code, with its git history) and `C:\haick\rr_runs` (Agent v8 + best start agent).
3. In a terminal (PowerShell) inside `C:\haick\project`:
   ```
   py -3.11 -m venv .venv
   .venv\Scripts\python -m pip install numpy==2.2.6 gymnasium==1.4.0 PyYAML==6.0.2 cloudpickle==3.1.3
   .venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install stable-baselines3==2.9.2
   ```
   Linux: `python3.11 -m venv .venv` and `.venv/bin/python` instead of `.venv\Scripts\python`.
4. Tell the code where `rr_runs` is (every new terminal):
   - PowerShell: `$env:RR_RUNS = "C:\haick\rr_runs"`
   - Git Bash / Linux: `export RR_RUNS=C:/haick/rr_runs` (Linux: the real path)
5. Check: `.venv\Scripts\python rl\test_progressive.py` must end with `ALL CHECKS PASSED`.

## 2. Start
Number of workers = logical CPU threads - 2 (PowerShell: `(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors`).
Each worker needs about 0.15 GB of RAM, plus about 1.5 GB for the trainer.
```
.venv\Scripts\python -u rl\chain.py --out C:\haick\rr_runs\chain_pc2 --start-run C:\haick\rr_runs\pnn_h1 --stages p2_gru256_g999,p2_cont,p2_unfreeze,p2_polish --workers N --seed-base 5031 --no-final
```
(replace N). About 10 hours. Keep the PC plugged in, Windows power mode "Best performance", lid open.
Progress: `C:\haick\rr_runs\chain_pc2\chain.log` and `<stage>.console.log` (EVAL lines = 300-map scores, lower is better;
start agent = 0.5545, Agent v8 = 0.588).
Stop safely: close the terminal (or kill the python processes). Do NOT create `chain_pc2\STOP` unless you want it to
stop after the current stage. Start again with the same command: finished stages are kept (state.json).

## 3. Bring the result back to the laptop
Copy the whole folder `C:\haick\rr_runs\chain_pc2` (logs = proof that the policy is learned) to the laptop as
`C:\Users\DELL\rr_runs\chain_pc2`. Then ask Claude on the laptop: "compare the best agents of chain and chain_pc2 on
fresh_check, then run the final check of the winner against v8".
