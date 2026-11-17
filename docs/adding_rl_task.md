# Adding task profiles

FINEST currently supports five insertion and assembly task families. Before adding a family, propose its observations, actions, success criteria, and evaluation metrics so that the interface changes can be reviewed.

To add a profile for an existing task:

1. Choose a task from the catalog, a supported backend, an asset, and a task mode.
2. Create `environment.yaml`, `train.yaml`, and `eval.yaml` using the shared recipes.
3. Resolve all three files and check that training and evaluation select the same task and environment.
4. Test reset, step, finite observations and actions, contact geometry, success, and termination. If the profile supports both backends, also check CPU/GPU consistency.
5. Run a short rollout and record the environment and results in the support and validation documentation.

For new assets, record the source and generation parameters. Check XML and mesh references, coordinates, scale, collision geometry, grasp pose, and insertion depth. Explain any intended behavior change when updating golden test references.

Store generated files under the configured [cache and output paths](runtime.md). Use configuration values instead of machine-specific paths in task code and scripts.
