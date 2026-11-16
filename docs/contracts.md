# Public contracts

FINEST validates data and model boundaries before a rollout. New artifacts and services use current `finest.*` identities. Old development artifacts, import aliases, schema labels, and asset fingerprints are not compatibility inputs for the release.

## Observations and actions

The benchmark observation is a named mapping with task identity, state fields, and RGB images. State declarations have fixed shapes and finite numeric values. Images must satisfy the public image format. A policy declares which fields it actually consumes.

Native insertion RL experts use six Cartesian pose increments. The released IL datasets and five policy adapters use seven values: those six increments plus absolute gripper width in metres, for both task modes. The evaluator also accepts an explicitly declared six-dimensional policy in `insert_only`; experimental grasp workflows require gripper control. Position increments, rotation convention, scaling, and gripper width must follow the declared action specification.

## Stored artifacts

Raw-episode metadata records the dataset schema, capture phase, image color order, and action/transition alignment. Policy manifests record task/backend/mode, environment and asset identity, observation requirements, action contract, native weights, auxiliary artifacts, and training provenance. Artifact hashes are checked; path entries must remain checkpoint-relative.

RL run manifests and policy manifests have different responsibilities. An RL checkpoint is not a packaged IL checkpoint. Changing a backend, geometry, task mode, or observation contract may require retraining or explicit regeneration of artifacts.

## Protocol lifecycle

The policy server owns prediction state, action chunks, and temporal/reactive execution. Session initialization and metadata validation occur before rollout. The evaluator does not borrow privileged success/geometry information as policy input. Evaluation reports only the [released basic metrics](evaluation.md).

Use the definitions in `benchmark/contract.py`, `benchmark/policy_manifest.py`, `benchmark/protocol.py`, and `envs/tasks/catalog.py` as the source of truth. Regression tests must reject mismatched schemas, missing fields, tampered weights, and incorrect action dimensions.
