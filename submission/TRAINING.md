# How this policy was made

The policy is a neural network trained only by reinforcement learning (PPO, Stable-Baselines3 2.9.2).
At every decision the network alone outputs the 6 task preferences + HOLD (the official
TrainingV2ActionAdapter picks the pending task with the highest one) and speed, turn and climb.
There is no hand-written navigation, task-selection or safety rule in this submission.

- Network: MLP 112 -> 256 -> 256 -> 10, Tanh (the PPO actor); inference here is its NumPy copy
  (`policy_numpy.py`, checked against the PyTorch actor when training starts: difference about 1e-8).
- Environment: the official `DroneRescueTrainingV2Env` on the public train split only.
- Reward: the official training reward (sums to -J) plus potential-based shaping used only during
  training: progress toward the nearest unserved site (mandatory sites first), a value per unserved
  site and a damage cost. Being a difference of potentials, it cannot be farmed.
- PPO settings: gamma 0.995, GAE lambda 0.95, learning rate 0.0003, 10 epochs, batch 1024.
- Checkpoint chosen by the lowest mean J on the 30 public validation maps (official evaluate_one + scorer).
- This checkpoint: step_0001441824 after 1,441,824 training steps; validation mean J 1.6259, feasible 13%.

Training code and full logs (config, progress, evaluations) are kept by the team and can be
shared with the organizers on request.
