# Imitation learning

Train a policy from expert demonstrations, then evaluate it through the same interface as the other baselines:

**Collect → Convert → Train → Serve → Evaluate**

ACT, DP, RDP, ViTacFormer and π0.5 share task/profile identity and evaluation, while keeping their own data representations and model code. The walkthrough below uses ACT on `regular_insert` with `sb3/default`.

## Before you start

Have these ready:

- The CPU/SB3 environment and a compatible, trained RL expert checkpoint.
- The [ACT environment](installation.md#policy-environments).
- External [data and output directories](runtime.md), exported in each terminal.
- A working renderer for front and wrist camera observations.

Use the same task, backend and profile throughout the workflow. An expert checkpoint, raw dataset and packaged IL checkpoint are different artifacts; their manifests record the identity needed at each step.

## 1. Collect demonstrations

Choose the demonstration regime before training the expert. FINEST generates exploration by perturbing the expert's **target-pose observations**, allowing its learned force-aware response to produce probing and recovery. The collector retains complete successful episodes, including those corrections. It does not add search motions to an otherwise direct expert.

For direct-versus-exploratory comparisons, use experts trained under the intended uncertainty regimes, separate their datasets, and match the other experimental settings. Episode-fixed bias and per-step noise are different controls; the generic profile below is an interface walkthrough, not a paper ablation preset. See [exploratory demonstrations](research_design.md#exploratory-demonstrations) for the mechanism and existing noise-profile examples.

```bash
bash collect_data.sh regular_insert sb3/default 0 \
  --checkpoint /absolute/path/to/compatible/expert.zip
```

The third positional argument is the GPU/render-device selection. The launcher reads the expert manifest to select the CPU or MJLab environment. Override `CPU_CONDA_ENV` or `GPU_CONDA_ENV` if your environments have different names.

The default collection configuration requests **300 successful episodes** and records front/wrist RGB, time-aligned observations, actions and episode metadata. Before launching, review `config/benchmark/collect.yaml`, especially `num_workers` and `egl_device_ids`; select device IDs that exist on your machine.

For a custom collection configuration, use the Python entrypoint in the matching simulation environment:

```bash
python -m script.collect_data \
  --config /absolute/path/to/collect.yaml \
  --task regular_insert --profile sb3/default \
  --checkpoint /absolute/path/to/compatible/expert.zip
```

Raw episodes for this example live under `<data root>/regular_insert/sb3/default/`. Collection can resume the configured dataset. Use a trained expert with suitable performance before requesting a large successful-episode count.

## 2. Convert for ACT

```bash
bash policy/ACT/process_data.sh regular_insert sb3/default 300
```

Conversion reads the raw episodes and writes ACT's processed dataset without changing the source data. The episode-count argument identifies the workflow's processed-data path; ensure the intended episodes have actually been collected.

Append `--validate-config` to inspect the configuration without converting data. It does not verify that a dataset has been collected.

## 3. Train and package

```bash
bash policy/ACT/train.sh regular_insert sb3/default 300 42 0
```

The arguments are **task, backend/profile, episode count, training seed, GPU ID**. The ACT wrapper defaults to `finest-act`; use `CONDA_ENV` to select a different environment. Review `policy/ACT/configs/train.yaml` for the training budget, device, pretrained backbone and experiment logging settings before a full run.

Training saves the native model and packages the last checkpoint with `policy_manifest.json` and the required metadata. Use the packaged **directory** when starting the server. The manifest verifies model files, observation requirements, actions and task identity.

For this example, the locations are:

| Artifact | Path relative to its root |
| --- | --- |
| Raw demonstrations | `<data root>/regular_insert/sb3/default/` |
| ACT conversion | `<data root>/processed/ACT/regular_insert/sb3/default/300/` |
| ACT training run | `<output root>/policy/ACT/regular_insert/sb3/default/300/42/run/` |

The terminal reports the native checkpoint, for example `<run>/checkpoints/step_000100000.ckpt`. After successful training, its service-ready package is `<run>/step_000100000/`: the native filename without its extension, directly inside the run directory. Confirm that this directory contains `policy_manifest.json`, and pass the directory to the server. The native `.ckpt` file and the run directory itself are not the packaged checkpoint.

Add `--resume` to the training command to continue a compatible existing run.

## 4. Start the policy service

In one terminal:

```bash
bash policy/ACT/serve_policy.sh \
  --checkpoint /absolute/path/to/packaged/checkpoint --gpu-id 0
```

ACT's default service listens on `127.0.0.1:10093`. Its deployment configuration is `policy/ACT/deploy_policy.yaml`. The service owns action chunks, temporal execution and recurrent/reactive state; the evaluator receives one selected action per control step.

## 5. Evaluate in a second terminal

```bash
CONDA_ENV=finest bash eval_policy.sh \
  regular_insert sb3/default 200000 --check-server

CONDA_ENV=finest bash eval_policy.sh \
  regular_insert sb3/default 200000
```

`200000` is the **starting evaluation seed**. The first command checks the connection and protocol handshake. The second runs evaluation, including task/profile/asset compatibility checks, and writes the report. See [evaluation](evaluation.md) for output files and metric definitions.

When using an MJLab profile, select `CONDA_ENV=finest-mjlab` for the evaluator. The policy service can remain in its own environment.

## Use another policy

Each policy has conversion, training and serving instructions in its component README under `policy/`. The shared workflow keeps the same task/profile identity, but model-specific preparation differs:

| Adapter | Main distinction |
| --- | --- |
| ACT | Action chunks with service-side execution |
| DP | Diffusion-policy data conversion and inference |
| RDP | Latent diffusion with reactive decoding in the service |
| ViTacFormer | Dual RGB, Cartesian proprioception and a wrist force/torque proxy by default |
| π0.5 | Dual RGB plus task prompt; compatible external base weights for fine-tuning |

ViTacFormer's force branch uses processed wrist wrench, not tactile images. Disabling `model.use_force` retains proprioception. π0.5 receives neither proprioception nor wrist wrench.

## Modes and action semantics

`insert_only` is the formal workflow. For experimental `grasp_then_insert`, select a profile that explicitly declares that mode; it is part of the checkpoint identity. Its grasp planner uses privileged simulator poses and geometry.

The five IL adapters use **seven action values in both modes**: six Cartesian pose increments and an absolute gripper width in metres. Native insertion RL experts use six pose increments; collection adds the recorded gripper width. Preserve these semantics during conversion and serving rather than padding or truncating actions.

Task coverage and completed runtime checks are recorded separately in [release scope](release_scope.md) and [validation](validation.md). A task-specific checkpoint does not become a universal five-task policy through this shared interface.
