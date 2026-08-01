# Recurrent policy interpretability

The first InsertJoco interpretability study treats the deployed actor LSTM as a
candidate belief-state estimator. It asks whether the recurrent state contains
simulator truth that is not directly present in the actor's noisy 25-dimensional
observation.

## Data contract

`collect_mjlab_lstm_probe.py` records tuples aligned as follows:

```text
simulator state s_t and raw actor observation o_t
    -> actor LSTM consumes o_t and produces h_t, c_t, a_t
    -> record (o_t, h_t, c_t, a_t, privileged targets from s_t)
    -> environment applies a_t and advances to s_{t+1}
```

The actor hook therefore records the recurrent state used to choose `a_t`, not
the state after the environment step. Each trace also carries the checkpoint
SHA-256, run directory, seed, sampling stride, target names, and alignment
metadata.

The privileged targets include true peg-root and peg-tip displacement from the
socket, penetration, tilt, the sampled socket-position observation error, and
contact/engagement indicators. Wrench magnitude is retained as a diagnostic but
is not treated as evidence of latent-state recovery because wrench is already an
actor input.

## Collection

Run collection in the MJLab CUDA environment that owns the source checkpoint:

```bash
python -m script.interpretability.collect_mjlab_lstm_probe \
  --run-dir /path/to/source/run \
  --checkpoint model_120.pt \
  --output /path/to/recurrent_probe_trace.npz \
  --episodes 512 \
  --num-envs 256 \
  --max-steps 500 \
  --sample-stride 5
```

At the 50 Hz control rate, a stride of five stores 10 Hz probe samples. Hidden
and cell states are stored as float16 and converted to float32 while fitting.

## Linear probes

```bash
python -m script.interpretability.fit_mjlab_lstm_probe \
  --trace /path/to/recurrent_probe_trace.npz \
  --output-dir /path/to/probe_results \
  --device cuda:0
```

The default comparison includes the current observation, each LSTM layer, both
hidden layers, observation plus hidden state, and both cell layers. Ridge
regularization is selected on validation episodes. Final metrics are reported on
held-out episodes, with episode-level bootstrap confidence intervals.

The primary regression metric is held-out `R2`; binary targets use AUROC. A
positive `hidden_minus_observation` result indicates that recurrent state makes a
target more linearly decodable than the current observation. This is evidence of
representation, not causal use. Hidden-state reset, patching, or history
truncation is required before claiming that the policy relies on that variable.

## Leakage controls

- Timesteps from one episode never appear in multiple splits.
- Normalization statistics and ridge hyperparameters are fit without test data.
- Confidence intervals resample complete test episodes rather than timesteps.
- Constant or single-class targets are skipped instead of reporting misleading
  scores.
- Socket noise, contact labels, and other simulator truth are sampled before
  `env.step(a_t)` to avoid a one-step target shift.

## Model-120 result (2026-08-01)

The reference run used the original training commit `1170db5`, checkpoint
`model_120.pt` (SHA-256
`f3f23fd4ffcf5ff2d2a7b886116bda7241b90f7fccd2152af06c8a81af276437`), 256
complete 500-step episodes, and a five-step sampling stride. The grouped test
split contained 52 episodes and 5,200 samples. Confidence intervals below are
95% episode-bootstrap intervals.

| Privileged target | Current observation | LSTM hidden | Observation + hidden | Interpretation |
| --- | ---: | ---: | ---: | --- |
| root XY error, R2 | 0.526 | 0.805 | 0.809 | strong history-dependent geometry |
| penetration, R2 | 0.590 | 0.693 | 0.731 | recurrent state adds insertion-depth evidence |
| socket Z observation error, R2 | 0.089 | 0.579 [0.518, 0.621] | 0.688 | strongest latent-noise recovery result |
| socket X observation error, R2 | 0.829 | 0.871 | 0.913 | modest recurrent denoising gain |
| socket Y observation error, R2 | 0.804 | 0.860 | 0.905 | modest recurrent denoising gain |
| contact force > 1 N, AUROC | 0.940 | 0.985 | 0.985 | contact is more separable with memory |
| engaged, AUROC | 1.000 | 1.000 | 1.000 | current geometry already exposes the label |

Peg tilt was only weakly decoded by the hidden state (R2 0.266, bootstrap
interval crossing zero), so it is not treated as a robust finding. Layer 0 was
generally more informative than layer 1 for physical and observation-noise
targets; cell state was similar or slightly stronger for depth and noise.

The defensible conclusion is that the actor LSTM contains a history-integrated
estimate of geometry, contact, and observation disturbance that is not fully
available from the current observation. These probes do not establish that the
policy uses those variables causally; memory intervention is the next study.

Remote evidence is retained at:

```text
/vepfs-danny1/insertjoco/logs/interpretability/model120_lstm_probe_v1/
```

## Causal memory interventions

`eval_mjlab_lstm_memory_interventions.py` follows the representation probe with
paired rollouts that keep the checkpoint, simulator seed, initial state, and
physical state fixed while changing only the actor LSTM state immediately before
an action. The default matrix contains phase-specific zero resets, last-1/8/32/64
observation history truncation, a nearest-physical-state cross-episode swap, and
a self-swap negative control.

```bash
python -m script.interpretability.eval_mjlab_lstm_memory_interventions \
  --run-dir /path/to/source/run \
  --checkpoint model_120.pt \
  --output-dir /path/to/memory_interventions \
  --episodes 256 --num-envs 256 --seed 100000
```

The three intervention points are first force contact above 1 N, half engagement
at 55% of insertion depth, and engagement at 90%. Outcomes are paired by episode
and include success, return, maximum force, and final root XY/Z, with paired
episode-bootstrap intervals. The evaluator also reports trigger coverage,
pre-trigger action equality, first-action divergence, insufficient history, and
donor availability. A causal interpretation is allowed only when pre-trigger
actions match numerically, the self-swap is inert, and the intervention changes
the first post-trigger action or downstream outcome.

## Phase-conditioned observation interventions

The 25-dimensional model-120 actor observation is audited by its fixed feature
blocks: position `0:3`, WXYZ quaternion `3:7`, linear velocity `7:10`, angular
velocity `10:13`, wrench `13:19`, and previous action `19:25`. The evaluator
changes exactly one block for a fixed window after entering a physical phase.

```bash
python -m script.interpretability.eval_mjlab_phase_feature_interventions \
  --run-dir /path/to/source/run \
  --checkpoint model_120.pt \
  --output-dir /path/to/phase_feature_interventions \
  --episodes 256 --num-envs 256 --seed 100000 --window-steps 20
```

The default matrix covers position bias during approach; velocity delay before
contact; wrench zero, delay, and freeze at contact/engagement; previous-action
delay and freeze; and a valid unit-quaternion yaw rotation. An identity
intervention is the negative control. Phase detection uses simulator truth, but
the actor receives only the modified observation. Outcomes and diagnostics use
the same episode-paired contract as memory intervention, so sensitivity can be
localized to a feature and task phase rather than averaged over the rollout.
