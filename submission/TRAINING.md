# How this policy was made

The policy is a recurrent neural network trained from zero only by reinforcement learning (our own PPO
for recurrent networks, PyTorch; inference here is its pure NumPy copy, `rnn_policy.py`).
At every decision the network alone outputs the task choice (the official TrainingV2ActionAdapter
receives it) and speed, turn and climb. There is no hand-written navigation, task-selection or safety
rule in this submission, and no imitation of any scripted pilot.

- Network: circular 1D convolution over the 32 LiDAR rays, self-attention between the 6 task blocks,
  a GRU memory of 256 units, then a task head and Beta speed/turn/climb heads.
- Inputs: the official 112-value V2 observation (built by the official adapter) + the drone's own
  altitude, x and y from the same participant observation, scaled to [-1, 1]. The map is never an input.
- Environment: the official `DroneRescueTrainingV2Env`, on the public training maps and on maps built
  by the official generator from random seeds (100,000 and up). Evaluation seeds were never trained on.
- Reward (training only): the official J, paid when it changes (rewards sum to exactly 2 - J).
  Plus potential-based hints that only exist during training and sum to Phi(end) - Phi(start):
  shorter remaining route (around tall buildings) through the unserved mandatory sites, then the
  nearest optional site, a value per optional site, battery use, damage and altitude up to 25 m;
  and a small bonus when the served site was the one the network had selected.
- PPO: gamma 0.995, GAE lambda 0.95, clip 0.2, learning rate 0.0003 -> 5e-05, 4 epochs, sequences of 32 steps.
- Checkpoints were scored on 300 fresh maps (`fresh_select`) with the official
  evaluate_one and scorer.
- This checkpoint: step_0017482752 after 17,482,752 training steps; mean J 0.1655, feasible 100%.

Training code and full logs (config, progress, evaluations) are kept by the team and can be
shared with the organizers on request.
