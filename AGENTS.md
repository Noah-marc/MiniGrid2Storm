# Minigrid2Storm

The current priority is behavior-preserving Python refactoring, especially in `core/`. Minigrid2Storm wraps MiniGrid with stochastic action execution, extracts an explicit Markov decision process (MDP) with Stormvogel, and uses Storm model checking to build a shield for Stable-Baselines3 PPO training.

## What to preserve in core refactors

- **Action semantics.** [ProbabilisticEnvWrapper](core/probabilistic_minigrids.py) uses a probability row keyed by the intended action. Each entry gives the probability of executing the corresponding action in the configured `used_actions` order. At runtime the shield validates or replaces the intended action before the wrapper samples the executed action. Keep that ordering consistent with the transitions in the extracted MDP. [The loader](envs/loader.py) supplies action names and probabilities from YAML, and [the conversion helpers](utils/action_utils.py) use MiniGrid's `Actions` enum at the boundary between Gymnasium, Bird, and Stormvogel.
- **Model and environment alignment.** Bird explores from the current MiniGrid state by stepping copies for each possible executed action. The extracted model labels states by cell type and treats lava and goal as absorbing. The wrapper uses environment hashes to look up runtime Stormvogel state IDs. Check that extraction leaves the live environment intact and that the lookup still identifies the matching model state. The shielded notebook and training scripts use a fixed reset seed and configure lava before extraction so the same model can be reused across episodes.
- **Shield behavior.** [DeltaShield](core/shield.py) uses the minimum probability of eventually reaching lava, as in `Pmin=? [F "lava"]`. An action's value is the probability-weighted sum of its successors' minimum risks. The shield allows it when `delta * action_value <= minimum_state_risk`. A blocked action is replaced with the model checker's safest action unless the configured ignore probability bypasses the block. Higher delta is stricter. Preserve the wrapper and shield interfaces used by Gymnasium callers and [training callbacks](experiments/callbacks.py), including shield attachment, removal, and updates during training.

## Validation

For routine refactors, choose a focused check that exercises the affected boundary. Useful checks include registering and resetting a configured Gymnasium environment, comparing a small model's transition branches with its probability rows, and checking the shield's allow and replacement paths. Use `uv run experiments/tests/smoke_test.py` from the repository root when a change warrants a short integration check through the training scripts. Reserve full experiment reruns for requests about reproduction or changes that require training evidence.

## References by task

- **Setup and entry points.** Use the [root README](README.md) for dependency setup and current experiment commands.
- **Gymnasium and PPO integration.** Use the [training notebook](docs/training_RL_policies.ipynb) for registration, image observations, fixed resets, shield attachment through `env.get_wrapper_attr("set_shield")`, and the PPO workflow. Use `env.unwrapped` for the underlying MiniGrid environment.
- **Model or shield semantics.** Use [A Framework for Shielding Gridworld Environments](docs/Thesis_Project_safe_RL.pdf), §§3–6, for the pipeline, faulty actions, MDP extraction, and the delta-shield definition. Read §7 when changing experiment protocols or interpreting the training results.
