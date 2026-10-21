# Policies

InsertJoco includes five imitation-learning baseline packages. Each owns its
processed data, model configuration, optimization, checkpoint packaging,
inference adapter, and policy server.

| Baseline | Directory | Public policy name |
| --- | --- | --- |
| Action Chunking with Transformers | `policy/ACT/` | `act` |
| Diffusion Policy | `policy/DP/` | `dp` |
| Reactive Diffusion Policy | `policy/RDP/` | `rdp` |
| ViTacFormer | `policy/ViTacFormer/` | `vitacformer` |
| π0.5 | `policy/pi05/` | `pi05` |

This list describes integrations present in the repository, not published
cross-task performance. Consult each package README for its model dependencies,
private training-time evaluation, and supported experiment configurations.

## Shared workflow

The baseline wrappers use the same identity arguments. ACT is the maintained
reference example:

```bash
# Convert raw v3 episodes into ACT's private format.
CONDA_ENV=insertjoco-act bash policy/ACT/process_data.sh \
  regular_insert sb3/default 300

# Train and package a deployable checkpoint.
CONDA_ENV=insertjoco-act bash policy/ACT/train.sh \
  regular_insert sb3/default 300 42 0
```

The corresponding artifact layout is:

```text
policy/<baseline>/processed_data/<task>/<backend>/<profile>/<episodes>/
policy/<baseline>/checkpoints/<task>/<backend>/<profile>/<episodes>/<seed>/run/
```

π0.5 uses its processed directory as a LeRobot home and stores the actual
dataset in a repository-ID subdirectory. Model-specific formats are not part of
the benchmark contract.

## Deployment boundary

Training must ultimately produce an immutable checkpoint directory with
`policy_manifest.json`. Start that checkpoint's server, then use the shared
evaluator:

```bash
CONDA_ENV=insertjoco-act bash policy/ACT/serve_policy.sh \
  --checkpoint /path/to/checkpoint_directory \
  --gpu-id 0

CONDA_ENV=insertjoco bash eval_policy.sh \
  regular_insert sb3/default 200000
```

The policy server owns preprocessing, normalization, model inference, action
denormalization, and execution strategies such as receding horizon, temporal
ensemble, or reactive state. The evaluator receives one finite 7D action per
control step and does not reproduce those model-specific decisions.

To integrate another model family, follow [Custom Policy](custom_policy.md) and
the versioned [Contracts](../reference/contracts.md).
