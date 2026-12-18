# How this policy was made

The policy is a neural network trained only by reinforcement learning (PPO, Stable-Baselines3 2.9.2).
At every decision the network alone outputs the 6 task preferences + HOLD (the official
TrainingV2ActionAdapter picks the pending task with the highest one) and speed, turn and climb.
There is no hand-written navigation, task-selection or safety rule in this submission.

- Network: MLP 115 -> 256 -> 256 -> 10, Tanh (the PPO actor); inference here is its NumPy copy
  (`policy_numpy.py`, checked against the PyTorch actor when training starts: difference about 1e-8).
- Inputs: the official 112-value V2 observation (built by the official adapter) + the drone's own
  altitude, x and y from the same participant observation, scaled to [-1, 1] (`extra_features`).
- Environment: the official `DroneRescueTrainingV2Env`, on the 75 public training maps and on more
  maps built by the official generator from random seeds (100,000 and up). Validation and sample
  seeds were never trained on.
- Reward (training only): the official J, paid when it changes. After each step the official
  scorer gives J as if the flight ended now; the reward is its improvement, so a flight's rewards
  sum to exactly 2 - J. Plus potential-based hints (cannot be farmed: they sum to Phi(end) -
  Phi(start)): shorter remaining route through the unserved mandatory sites, then the nearest
  optional site, a value per optional site, a damage cost, and altitude up to the 25 m ceiling;
  and a small bonus when the served site was the one the network had selected.
- PPO settings: gamma 0.995, GAE lambda 0.95, learning rate 0.0001, 10 epochs, batch 2048.
- Checkpoint chosen by the lowest mean J on the 30 public validation maps (official evaluate_one + scorer).
- This checkpoint: step_0011401056 after 11,401,056 training steps; validation mean J 0.5946, feasible 85%.

Training code and full logs (config, progress, evaluations) are kept by the team and can be
shared with the organizers on request.
