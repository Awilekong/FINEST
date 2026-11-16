# Extending tasks and profiles

The released task set is fixed at five insertion/assembly families. Adding another family is a scope change and should begin with a proposal and its required data/action/metric semantics.

For a new supported profile within the existing task set:

1. Select a catalog task, supported backend, maintained asset, and task mode.
2. Create the `environment.yaml`, `train.yaml`, and `eval.yaml` triplet using shared recipes.
3. Resolve all three configurations and verify identity is stable across training and evaluation.
4. Test reset, step, finite observations/actions, contact geometry, success, and termination. Add CPU/GPU parity checks when both backends are declared.
5. Run a short smoke rollout, record the exact environment, and update the support/validation documentation.

For new assets, preserve generation parameters and provenance, validate XML and mesh references, and verify coordinate conventions, scale, collision geometry, grasp pose, and insertion depth. Do not update golden baselines without explaining the intended semantic change.

Runtime-generated files belong under the configured external cache/output roots. A copied development script with hardcoded local paths is not a public task integration.
