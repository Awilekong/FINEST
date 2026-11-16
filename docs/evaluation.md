# Evaluation

The release evaluates policies through one common runtime, with a matching task, backend, mode, and profile. Its basic report consists of success, simulated elapsed time, and processed wrist-load peaks.

| Metric | Definition |
| --- | --- |
| Success | The environment's task success criterion held for the configured consecutive-frame requirement, with no invalid physics anywhere in the evaluated rollout |
| Success rate | Successful completed evaluation episodes divided by completed evaluation episodes |
| Simulated completion time | For a successful episode, control steps through the first stable-success frame multiplied by the control timestep; for a failure, the executed horizon is recorded as a right-censored duration |
| Wrist-force peak | Maximum norm of the processed wrist force over the full evaluated rollout |
| Wrist-torque peak | Maximum norm of the processed wrist torque over the full evaluated rollout |

Processed wrench means the environment's configured tare/filter signal. Reports record whether tare is enabled and the EMA coefficient. Peak values use the full rollout, including non-contact portions; they are not contact-mask averages or top-tail means. Record the task mode and control timestep when interpreting duration and load values.

Completion time is simulated time, not wall-clock runtime. When `stop_on_stable_success` is false, a successful episode can continue beyond its recorded completion time; `rollout_sim_time_s` records the whole rollout. Any invalid-physics sample makes the episode a failure, even if stability was reached earlier. Raw stability flags remain diagnostic fields. The all/failure duration summaries include right-censored observations and are not estimates of expected time to success.

Only compatible checkpoints can establish learned-policy results. Smoke rollouts check execution and finite signals, not a minimum success rate. Record completed/failed episode counts rather than treating crashed or missing episodes as measured successes.

Fine-grained failure attribution, AA/MA contact metrics, and paper-specific diagnostic figures remain in archived development history. They are not additional public release metrics. Experimental grasp workflows must be labeled separately from formal insert-only results.
