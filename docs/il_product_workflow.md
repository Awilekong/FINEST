# Collection, policy training, and serving

FINEST's public pipeline is **expert rollout → raw episodes → policy-specific conversion → training → packaged checkpoint → policy service → common evaluator**.

The five release adapters are ACT, DP, RDP, ViTacFormer, and visual-only π0.5. All five task families are engineering targets. The [validation ledger](validation.md) distinguishes runnable evidence from this intended coverage.

## Shared boundaries

Collection owns time-aligned raw observations, demonstration actions, episode metadata, and stable-success handling. Adapters consume the raw dataset and create their own processed representation without modifying the source episodes. Runtime roots place datasets and training outputs outside the checkout.

```bash
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /absolute/path/to/compatible/expert.zip
bash policy/ACT/process_data.sh regular_insert sb3/default 300
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0
```

Use the policy's required environment through `CONDA_ENV` and read its component README for model dependencies. A dataset count is a requested pipeline identity, not an instruction to fabricate missing episodes.

## Deployment

Package the native model weights and required preprocessing artifacts with a manifest. The service verifies observation, action, task, mode, profile, and artifact identity before rollout. Keep model-specific chunking, ensembling, and reactive execution in the service. The evaluator receives a single decided action for each control step.

```bash
bash policy/ACT/serve_policy.sh \
  --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
# In another terminal, with matching evaluation configuration:
bash eval_policy.sh regular_insert sb3/default 200000
```

The service and evaluator must use matching current FINEST protocol versions. The third positional argument to `eval_policy.sh` is the starting evaluation seed, not a training-step count or a performance result.

## Modes and observations

The released IL adapters and datasets use seven actions in both modes: six Cartesian pose increments plus absolute gripper width in metres. Native insertion RL experts use six pose increments; collection explicitly adds the recorded gripper width. Do not pad, truncate, or silently reinterpret an action to make it pass validation.

ViTacFormer uses dual RGB, Cartesian proprioception, and processed wrist force/torque by default. The force branch treats the wrist wrench as a proxy, not a tactile image sensor; disabling `model.use_force` removes that branch while retaining proprioception. π0.5 uses dual RGB and a task prompt without state or wrench input, and requires user-supplied compatible base weights for fine-tuning in its own model environment.
