# Training

InsertJoco trains RL experts through one profile-driven launcher and keeps IL
training inside each policy package. The two stages share task identity and data
contracts, but they do not share checkpoint formats.

## RL experts

Pass a complete `train.yaml` profile to the common entry point:

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml
```

The launcher selects SB3 or MJLab from the path. Resolve a profile before a
costly run:

```bash
python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve
```

New RL runs write below `logs/rl/<backend>/<task_id>/...` and include a
`run_manifest.json`. Collection uses that manifest to recover the resolved task,
environment, backend, checkpoint, and normalization identities.

## Imitation-learning policies

After collecting raw expert episodes, each baseline converts the common v3 data
into its own training representation. A representative ACT workflow is:

```bash
CONDA_ENV=insertjoco-act bash policy/ACT/process_data.sh \
  regular_insert sb3/default 300

CONDA_ENV=insertjoco-act bash policy/ACT/train.sh \
  regular_insert sb3/default 300 42 0
```

Replace `ACT` with `DP`, `RDP`, `ViTacFormer`, or `pi05` only after following
that baseline's environment and configuration instructions. The shared
requirement is a packaged checkpoint directory containing a valid
`policy_manifest.json`; internal optimization and training-time validation stay
baseline-owned.

Read [RL Backends](rl_backends.md), [Configuration](configuration.md), and
[Policies](../policies/index.md) before launching a full experiment.
