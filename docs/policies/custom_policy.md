# Custom Policy

A custom policy integrates with the existing raw-data and evaluation boundary;
it does not add another project-level collector or rollout loop. Start from
`policy/Your_Policy/` and use ACT as the maintained end-to-end example.

## Package responsibilities

Create a self-contained directory under `policy/` that owns:

- raw v3 conversion into the model's private dataset format;
- model and optimizer configuration;
- training and any training-time validation;
- checkpoint packaging and native artifacts;
- observation preprocessing and action denormalization;
- a `PolicyAdapter` implementation and server launcher.

Reuse `benchmark/collection.py`, `benchmark/protocol.py`, and
`benchmark/evaluation.py`. Do not copy them into the policy package.

## Adapter interface

The shared `WebSocketPolicyServer` accepts an adapter with three members:

```python
class PolicyAdapter:
    @property
    def metadata(self) -> dict: ...

    def reset(self, episode_context: dict) -> dict: ...

    def predict(self, observation: dict) -> PolicyPrediction: ...
```

`reset` clears all episode-local history. `predict` consumes a raw named
`benchmark_observation.v3` mapping and returns exactly one finite
`single_arm_delta_pose_gripper_7d` action. Chunk buffering, history, temporal
ensembling, and reactive execution remain inside the adapter.

Metadata must declare the protocol and metadata versions, policy identity,
supported task IDs, task mode, action specification, execution strategy,
capability ownership, and the exact named observation fields consumed. The
manifest's `observation_requirements` and the live handshake must agree.

## Observation requirements

Request only public fields the adapter actually reads. For example:

```yaml
observation_requirements:
  state_fields:
    - eef_pos
    - eef_quat_wxyz
    - wrist_wrench_processed
    - gripper_width
  image_fields:
    - front
    - wrist
```

The server validates field presence, state shapes and finite values, and RGB
`uint8` HWC images before inference. The policy may then build any private
flattened state, rotation representation, history, or token sequence.

## Checkpoint packaging

Package native weights and all inference-critical artifacts into one directory.
`policy_manifest.json` records task/backend/profile/mode identity, environment
and asset hashes, raw dataset identity, public contracts, observation
requirements, prediction horizon, training configuration, and SHA-256 hashes
for every artifact.

The current manifest schema enumerates the five built-in public policy names.
Adding a sixth name therefore requires an intentional schema update and
regression coverage in addition to the new package; renaming an existing policy
to bypass that validation is not compatible.

Before full evaluation, validate conversion and training configuration, start
the server, and run the evaluator with `--check-server`. Add tests for manifest
round-tripping, handshake mismatch, reset behavior, observation validation,
finite 7D actions, and at least one short shared-evaluator rollout.
