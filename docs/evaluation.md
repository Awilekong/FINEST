# Evaluation

Use FINEST's shared evaluator to compare trained policies on the same task, backend, mode and profile. It connects to a policy service, checks artifact compatibility, records each rollout and reports success, simulated time and wrist-load peaks.

## Run an evaluation

Start a [policy service](il_product_workflow.md), then use a second terminal for the simulator:

```bash
CONDA_ENV=finest bash eval_policy.sh \
  regular_insert sb3/default 200000 --check-server

CONDA_ENV=finest bash eval_policy.sh \
  regular_insert sb3/default 200000
```

The positional arguments are task, backend/profile and **starting seed**. The profile's `eval.yaml` owns `policy_endpoint` and `policy_evaluation`, including episode count, rollout horizon and video settings. For GPU evaluation, choose an `mjlab` profile and `CONDA_ENV=finest-mjlab`.

To control the episode count, output location or video selection for an individual run, use the Python entrypoint in the appropriate environment:

```bash
python -m script.eval_policy \
  --config config/regular_insert/sb3/default/eval.yaml \
  --seed-start 200000 --episodes 10 \
  --output-dir /absolute/path/to/evaluation/run \
  --video-policy failures
```

This entrypoint evaluates a served IL policy. To evaluate an RL expert directly, use `python -m script.rl.eval` as shown in the [quickstart](quickstart.md).

## Find your results

The evaluator prints its output directory. With default paths, results are organized below `<output root>/evaluation/` by task, backend, profile and mode, then namespaced by policy when configured.

| File | What it contains |
| --- | --- |
| `summary.json` | Aggregate results, metric definitions and group statistics |
| `episodes.jsonl` | Per-episode outcome, time and load metrics |
| `steps.jsonl` | Control-step records |
| `resolved_config.yaml` | The configuration used for the run |
| `server_metadata.json` | The evaluated policy's declared identity |
| `metric_distributions.png` | Basic metric distributions for insertion tasks |

Videos and terminal frames are saved according to the profile's video policy. To resume a compatible interrupted run, repeat the original command with `--resume`; keep the policy, environment and evaluation identity unchanged.

## Read the metrics

| Metric | Definition |
| --- | --- |
| Success | The task criterion holds for the required consecutive frames, and the evaluated rollout contains no invalid physics |
| Success rate | Successful completed episodes divided by completed episodes |
| Simulated completion time | For success: control steps through the first stable-success frame × control timestep |
| Failed-episode duration | Executed simulation duration, recorded as a right-censored observation |
| Wrist-force peak | Maximum norm of the processed wrist force over the full rollout |
| Wrist-torque peak | Maximum norm of the processed wrist torque over the full rollout |

Processed wrench follows the environment's tare and filter configuration. Reports record the tare setting and EMA coefficient. Peaks include the full rollout, including non-contact portions.

If `stop_on_stable_success` is false, the policy may continue after first reaching stable success. Completion time still refers to that first frame; `rollout_sim_time_s` describes the entire rollout. A later invalid-physics sample makes the episode a failure even if it previously reached stable success.

## Compare runs consistently

Keep task, assets, mode, backend, seed protocol, time limit and force-processing settings consistent when comparing policies. Report the number of completed episodes and account for crashed or missing runs.

To study the paper's central question, vary **direct/exploratory training demonstrations** and **without/with policy F/T input** independently, using matched variants of the same architecture. Keep demonstration counts and training budgets consistent as well. The [research design](research_design.md#force-feedback) explains this comparison and adapter-specific observation limits.

The paper's TMCF/TMCT summarize the largest 5% of loads over contact timesteps. The current evaluator reports full-rollout peaks instead; label these metrics explicitly rather than comparing them as the same statistic.

Simulation duration is not wall-clock runtime. A failure's recorded duration only says how long it was observed; averages that include failed episodes do not estimate the expected time to success.

Label experimental grasp workflows separately from formal `insert_only` results. The public metrics do not include fine-grained failure attribution or AA/MA contact-mask statistics. Short smoke rollouts verify execution and finite signals; actual baseline claims require trained-checkpoint evaluation. See the [validation record](validation.md) for the checks already performed.
