# Custom Policy Integration

InsertJoco separates benchmark rollout from policy implementation. Raw expert
collection and evaluation are benchmark features; every imitation-learning
strategy is a self-contained package under
`policy/<policy_name>/`.

## Required policy layout

Use the ACT package as the maintained example:

```text
policy/
└── ACT/
    ├── configs/            # policy conversion/training/server/input config
    ├── process_data.sh     # policy-specific conversion entrypoint
    ├── conversion.py       # benchmark raw data -> ACT training data
    ├── data.py             # policy-specific dataset reader
    ├── training.py         # policy-specific training
    ├── checkpoint.py
    ├── inference.py
    ├── deploy_policy.py    # input adapter + policy server
    ├── serve_policy.sh     # public deployable-checkpoint server entrypoint
    ├── deploy_policy.yaml  # fixed server/input/execution configuration
    ├── robotwin_adapter.py
    └── third_party/        # unmodified upstream model code
```

Policy-specific conversion, training, input and server configuration belongs
inside that policy package. A policy must not copy the benchmark collector,
generic WebSocket transport or evaluation rollout into its own package.

## Benchmark-owned interfaces

The shared implementation is under `benchmark/`:

- `collection.py`: records policy-independent raw episodes.
- `contract.py`: defines task action and raw dataset contracts.
- `protocol.py`: defines the generic WebSocket transport and adapter interface.
- `evaluation.py`: owns rollout, videos, metrics and resume; it consumes one
  server-decided action per control step.

The public entrypoints are:

```bash
python -m script.collect_data
python -m script.eval_policy
```

## Policy adapter contract

A policy server wraps the shared `WebSocketPolicyServer` transport with an adapter that
implements the `PolicyAdapter` protocol from
`benchmark.protocol`:

- `metadata`: protocol/metadata versions, policy name, supported tasks, action
  spec, chunk size, environment identity and capability ownership. Capabilities
  must declare the raw benchmark observation contract, server-side
  preprocessing/denormalization, required reset sessions, and policy-server-owned
  action execution. `observation_requirements` lists only the named public state
  and image fields the adapter actually consumes.
- `reset(episode_context)`: reset policy-owned episode state.
- `predict(observation)`: transform a raw benchmark observation into one finite
  `[7]` action selected by the policy-owned execution strategy.

Policy-specific image selection, state construction, normalization and model
inference belong in this adapter. The common evaluator validates task/action
compatibility and declared observation fields before rollout/inference. Chunk buffering, receding horizon, temporal
ensemble and reactive state are policy-side behavior. The evaluator neither
clips actions nor applies environment EMA.

## Policy-specific conversion

Every policy owns its converter because model training formats differ. A
converter should accept the versioned `insertjoco.raw_episode` contract and
publish its own versioned dataset metadata. It must not alter or reinterpret
the benchmark raw dataset in place.

ACT provides the reference command and implementation:

```bash
bash policy/ACT/process_data.sh regular_insert sb3/default 300
```

- implementation: `policy/ACT/conversion.py`
- configuration: `policy/ACT/configs/process_data.yaml`

## Evaluation

Evaluation is intentionally not policy-specific. Start the selected policy
server, then run the shared evaluator:

```bash
bash policy/ACT/serve_policy.sh --checkpoint /path/to/checkpoint_dir --gpu-id 0
bash eval_policy.sh regular_insert sb3/default 200000
```

The selected profile chooses CPU/SB3 or MJLab/CUDA simulation. Both use the same
WebSocket protocol, success accounting, and video artifact implementation.

These are deliberately two terminal commands so the model and simulator may
use independent Conda environments and retain independent logs, exit codes and
signal handling. The evaluator waits for the endpoint and validates the
metadata handshake; appending `--check-server` performs only
the readiness handshake and ping.

The selected task profile owns the resolved simulator environment.
Policy metadata advertises the checkpoint's expected environment identity and
the evaluator rejects incompatible task, asset, backend, task mode or immutable
environment fields before rollout. `task_mode` is declared by
`environment.yaml`; changing mode means selecting another complete profile.

The transport classes are named `WebSocketPolicyClient` and
`WebSocketPolicyServer` to distinguish them from the environment-owning
evaluation runner. Protocol v2 intentionally has no legacy aliases.

Adding a new policy therefore requires a converter, training/inference code,
checkpoint manifest v2 packaging and one protocol adapter. The manifest and
server handshake must declare matching `observation_requirements`; there is no
platform-level flattened state or model-input mapping. A baseline may keep
its own training-time eval; it must not copy the repository-level post-training
benchmark rollout.

## Unsupported policy code

Only policy implementations under `policy/` are supported. New
policies must use the common benchmark protocol and must not introduce a second
project-level client package or a copied evaluation loop.
