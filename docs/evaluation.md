# Evaluation

The release evaluates policies through one common runtime, with a matching task, backend, mode, and profile. Its basic report consists of success, simulated elapsed time, and processed wrist-load peaks.

| Metric | Definition |
| --- | --- |
| Success | The environment's task success criterion, including the configured consecutive-frame stability requirement |
| Success rate | Successful completed evaluation episodes divided by completed evaluation episodes |
| Simulated elapsed time | Completed control steps multiplied by the environment control timestep; not wall-clock runtime |
| Wrist-force peak | Maximum norm of the processed wrist force over the full evaluated rollout |
| Wrist-torque peak | Maximum norm of the processed wrist torque over the full evaluated rollout |

Processed wrench means the environment's configured tare/filter signal. Peak values use the full rollout, including non-contact portions; they are not contact-mask averages or top-tail means. Record the task mode and control timestep when interpreting duration and load values.

Only compatible checkpoints can establish learned-policy results. Smoke rollouts check execution and finite signals, not a minimum success rate. Record completed/failed episode counts rather than treating crashed or missing episodes as measured successes.

Fine-grained failure attribution, AA/MA contact metrics, and paper-specific diagnostic figures remain in archived development history. They are not additional public release metrics. Experimental grasp workflows must be labeled separately from formal insert-only results.
