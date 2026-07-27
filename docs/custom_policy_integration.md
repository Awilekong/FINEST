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
    ├── deploy_policy.sh    # policy-specific server entrypoint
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
- `evaluation.py`: executes action chunks and owns videos, metrics and resume.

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
  preprocessing/denormalization, required reset sessions, and evaluator-owned
  action execution.
- `reset(episode_context)`: reset policy-owned episode state.
- `predict(observation)`: transform a raw benchmark observation into a finite
  `[chunk, action_dim]` action array.

Policy-specific image selection, state construction, normalization and model
inference belong in this adapter. The common evaluator validates task/action
compatibility before rollout. Sequential non-overlapping execution is the
benchmark default; evaluator-side temporal ensemble is available only when both
the policy capability metadata and evaluation config select it. Neither mode
clips actions or applies environment EMA.

## Policy-specific conversion

Every policy owns its converter because model training formats differ. A
converter should accept the versioned `insertjoco.raw_episode` contract and
publish its own versioned dataset metadata. It must not alter or reinterpret
the benchmark raw dataset in place.

ACT provides the reference command and implementation:

```bash
bash policy/ACT/process_data.sh
```

- implementation: `policy/ACT/conversion.py`
- configuration: `policy/ACT/configs/process_data.yaml`

## Evaluation

Evaluation is intentionally not policy-specific. Start the selected policy
server, then run the shared evaluator:

```bash
bash policy/ACT/deploy_policy.sh
bash eval_policy.sh
```

For native MJLab/CUDA simulation evaluation, use the same policy server and
shared evaluator through:

```bash
bash eval_policy_gpu.sh
```

The CPU and GPU launchers select only the simulation backend. They share the
same WebSocket policy protocol, action execution, success accounting, and video
artifact implementation.

These are deliberately two terminal commands so the model and simulator may
use independent Conda environments and retain independent logs, exit codes and
signal handling. The evaluator waits for the endpoint and validates the
metadata handshake; `bash eval_policy.sh --check-server` performs only
the readiness handshake and ping.

The evaluation configuration owns the simulator environment through exactly one
of `benchmark.environment_config` or `benchmark.environment_config_path`.
Policy metadata advertises the checkpoint's expected environment identity and
the evaluator rejects a hash mismatch before rollout.

`evaluation.task_mode` is evaluator-owned and defaults to
`grasp_then_insert`. Use `--task-mode insert_only` for the legacy insertion-only
setup. The evaluator neither requires nor reads task mode or grasp-planning
metadata from a policy checkpoint; it reads `grasp_planning` from its own
configuration and reproduces the collection start state and randomization. It
never executes demonstration planning actions during policy evaluation.

The transport classes are named `WebSocketPolicyClient` and
`WebSocketPolicyServer` to distinguish them from the environment-owning
evaluation runner. Compatibility aliases for the former `PolicyClient` and
`PolicyServer` names remain available to external adapters.

Adding a new policy therefore requires a converter, training/inference code and
one protocol adapter, but no copied `eval_<policy>.py` rollout.

## Unsupported policy code

Only policy implementations under `policy/` are supported. New
policies must use the common benchmark protocol and must not introduce a second
project-level client package or a copied evaluation loop.
