# Reinforcement-learning interpretability synthesis

This suite turns the model-120 recurrent PPO policy into a layered evidence
chain. The order matters: representation evidence comes before causal reliance,
and simulation explanations are separated from robot-side execution authority.

## Evidence status

| Priority | Study | Status | What it can establish |
| ---: | --- | --- | --- |
| 1 | LSTM linear probes | completed on 256 full episodes | information linearly represented in recurrent state |
| 2 | LSTM memory intervention | implemented; model-120 GPU run pending | causal reliance on memory at contact/engagement |
| 3 | phase-conditioned feature intervention | implemented; model-120 GPU run pending | when position, velocity, force, action history, or orientation matters |
| 4 | deployment authority audit | completed on a 300-step robot log | which runtime stage owned realized motion |
| 5 | reward trajectory and goal alignment | implemented; model-120 GPU run pending | what reward terms dominate and whether return tracks success |
| 6 | phase machine and local rules | implemented; model-120 trace run pending | fidelity of a readable policy surrogate |

## Findings already supported

The recurrent probe supports a belief-state interpretation. On held-out episodes,
root-XY R2 rises from 0.526 with the current observation to 0.805 with LSTM
hidden state; socket-Z observation-error R2 rises from 0.089 to 0.579; and
contact-force classification AUROC rises from 0.940 to 0.985. The socket-Z
result has an episode-bootstrap 95% interval of 0.518–0.621. These are
representation results, not causal-use results.

The deployment audit shows that simulator-policy intent and realized robot motion
must be explained separately. In the trial-3 log, the final guarded command kept
only 1.88% of the EMA Z absolute-motion budget. ActionLimits and the contact guard
reduced a signed -150.0 mm effective Z request to -19.6 mm guarded motion; the API
pose moved -15.20 mm. The policy continuously requested descent, but the runtime
safety stack owned the realized vertical trajectory.

Together, the current defensible statement is:

> The recurrent policy encodes history-integrated geometry, contact, and
> observation disturbance, while the deployed robot trajectory is strongly
> mediated by deterministic action limits and contact recovery.

## Claims that remain gated

Do not yet claim that the LSTM memory causes success, that force is the dominant
input at contact, that the reward is goal-aligned, or that a shallow rule set is
the policy's true algorithm. Those claims require the pending model-120 runs and
their built-in controls:

- memory intervention: identical pre-trigger actions, inert self-swap, and a
  measurable post-trigger action or outcome effect;
- feature intervention: inert identity condition and one changed input block;
- reward audit: exact component sum, terminal alignment, and high-return failure
  counterexamples;
- distillation: held-out predicted-phase fidelity high enough to justify reading
  the surrogate rules.

## Reproducible artifact map

- recurrent trace and probes: `collect_mjlab_lstm_probe.py`,
  `fit_mjlab_lstm_probe.py`;
- causal memory: `eval_mjlab_lstm_memory_interventions.py`;
- causal observation features: `eval_mjlab_phase_feature_interventions.py`;
- robot-side authority: `analyze_deployment_authority.py`;
- reward trajectory: `collect_mjlab_reward_trace.py`,
  `analyze_mjlab_reward_trace.py`;
- readable surrogate: `distill_mjlab_phase_rules.py`.

The fixed cloud experiment is checkpoint `model_120.pt`, SHA-256
`f3f23fd4ffcf5ff2d2a7b886116bda7241b90f7fccd2152af06c8a81af276437`, at
training commit `1170db52348dc374a7c63fa5574abd5207cf18af`. Existing probe evidence is
retained under:

```text
/vepfs-danny1/insertjoco/logs/interpretability/model120_lstm_probe_v1/
```

The pending scripts should be synchronized to the exact-commit analysis worktree
and run in priority order once cloud authorization is available. No real-robot
motion is required for any pending item.
