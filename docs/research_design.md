# Research design

The paper *FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback* studies insertion when the remaining alignment error is larger than the mating gap. This page explains the experiments and how their settings map to the code.

[中文](zh/research_design.md) · [Run a first scene](quickstart.md) · [Collect demonstrations](il_product_workflow.md)

## The question behind the benchmark

With a generous clearance, a robot can often align a part and move it straight down. A tighter fit leaves less room for perception and control errors: the part may hit the rim, tilt, or jam. Recovering can require probing, pose corrections, withdrawal, and retries.

FINEST tests two ways to help a policy recover: training on demonstrations that include corrections, and providing wrist force–torque measurements during execution. These can be varied independently. For example, a force-aware expert can generate demonstrations for an imitation policy that does not receive force input.

```{figure} _static/finest-research.svg
:alt: Three study controls: mating clearance, target-observation perturbation for generating exploratory demonstrations, and a direct/exploratory by without/with force-feedback comparison.
:target: _static/finest-research.svg

Experiment design. The paths are schematic illustrations, not recorded trajectories.
```

## Assembly clearance

The asset generator lets you set the mating gap independently of the part size. Cross-section determines rotational symmetry, while clearance determines how much alignment error the fit allows. Initial pose and friction can also be varied.

The regular-geometry specification provides seven total-gap settings: **2, 1, 0.5, 0.1, 0.05, 0.02, and 0.01 mm**. Part scaling (`sim_scale=1.5`) and gap scaling (`clearance_scale=1.0`) are separate, so enlarging a part leaves its configured gap unchanged. The supplied connectors use a 0.5 mm total gap. Charger and gear assets have their own geometry definitions.

Generate a single gap with `--clearance-mm`, all presets with `--all-clearances`, or sampled gaps with `--random-clearance-mm MIN MAX` and `--random-clearance-seed`. Sampling happens when assets are generated. To use a new geometry, add it to a profile and check it in simulation.

### Paper and code units

The paper's `c` is the **per-side clearance**. The current asset parameter `clearance_mm` is the **total size difference** between the socket and peg: diameter difference for circles, inradius-diameter difference for regular polygons. The profile boundary is offset by half that amount on each side.

For the current spec, with `clearance_scale=1`:

```text
total_gap_mm = clearance_mm
per_side_clearance_mm = total_gap_mm / 2
```

A `clearance_0p5mm` asset therefore has a 0.5 mm total gap and a 0.25 mm per-side gap. The paper's `c=0.5 mm` corresponds to `clearance_mm=1.0`. Its six per-side settings `2, 1, 0.5, 0.1, 0.05, 0.01 mm` map to total gaps `4, 2, 1, 0.2, 0.1, 0.02 mm`; some require generating new assets. Check the exported geometry and metadata when matching a paper setting. These values describe the fit, not the robot's positioning accuracy.

Source: [asset specification](https://github.com/Awilekong/InsertJoco/blob/main/assets/spec/asset_spec_rlscale1p5.yaml) and [asset generator](https://github.com/Awilekong/InsertJoco/blob/main/script/asset/generate_insert_assets.py).

## Exploratory demonstrations

The paper trains a force-aware recurrent PPO expert for each task. Its actor receives a perturbed target pose, proprioception, wrist force–torque measurements, and interaction history. An asymmetric critic uses privileged state during training. With an uncertain target estimate, the actor can use contact feedback to correct misalignment.

To generate demonstrations:

1. Choose geometry, clearance, initial-state randomization, and contact conditions.
2. Set the expert's target-position and orientation observation-noise regime.
3. Train a force-aware expert under that uncertainty.
4. Collect its rollouts and retain complete successful episodes, including any probing, correction, withdrawal, or recovery before completion.
5. Train downstream policies on separate demonstration corpora and compare them under matched evaluation conditions.

Small observation perturbations tend to produce direct insertion; larger perturbations can lead to more probing and correction. The perturbation applies to the target estimate, leaving actions and RGB images unchanged. The default collector runs the trained expert deterministically. Inspect its rollouts to establish what behavior the demonstrations actually contain.

### Fixed bias and step noise

The paper samples a target-observation bias once at the start of each episode and keeps it fixed throughout the rollout. The code also supports noise resampled at every step. Check the profile before running this comparison: some defaults use step noise.

This is the position-noise block from an existing 2 mm episode-bias profile:

```yaml
environment:
  observation_noise:
    socket_position_m:
      episode_bias_std: [0.002, 0.002, 0.002]
      step_noise_std: [0.0, 0.0, 0.0]
    relative_yaw_rad:
      episode_bias_std: 0.0
      step_noise_std: 0.0
```

Position standard deviations are in **metres**; angular standard deviations are in **radians**. This block is part of an environment profile. See the [2 mm episode-bias profile](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_episode_noise_2mm_yaw0deg_fine_xy_30m/environment.yaml) and [zero-noise profile](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_no_observation_noise_fine_xy_il/environment.yaml) for examples. Compare the full resolved configurations and match training budgets before using them for an ablation.

Collection stores synchronized front/wrist RGB, state, six-axis wrench, and actions for the complete successful episode. See the [collection workflow](il_product_workflow.md) for commands, storage paths, and policy-specific conversion.

## Force feedback

Wrist force and torque help distinguish contacts that are difficult to see in images. Experts and compatible policy adapters use the same six-axis wrist-wrench interface. The code supports per-episode taring and EMA filtering; dataset metadata and policy manifests record the signals used.

The paper compares four combinations of training data and policy input:

| Training demonstrations | Policy without F/T input | Policy with F/T input |
| --- | --- | --- |
| Mostly direct insertion | Direct-insertion examples | Direct-insertion examples + contact feedback |
| Exploratory | Correction examples | Correction examples + contact feedback |

Use variants of the same architecture, keeping geometry, clearance, controller, seeds, demonstration count, training budget, and evaluation horizon fixed. Available input options depend on the adapter: ViTacFormer has force/no-force configurations using wrist F/T as a tactile proxy; π0.5 uses images and a task prompt, with no proprioception or wrench input.

A policy without force input can still learn corrections from exploratory demonstrations. A policy with force input still needs examples of how to respond to contact. The four combinations test these effects separately.

## Four suites and ten tasks

| Paper suite | Concrete tasks | Public task ID |
| --- | --- | --- |
| Peg-in-Hole | Circle, Triangle, Square, Pentagon, Octagon | `regular_insert` |
| Connector | Type-C, USB-A | `connector_insert` |
| Charger | Charger Insertion | `charger_insert` |
| Gear | Gear Meshing | `gear_insert` |
| Gear | Peg-Gear Assembly | `gear_assembly` |

The standard `insert_only` mode starts with the part already grasped, allowing insertion to be evaluated separately from grasping and transport. The full grasp-to-assembly sequence is experimental. See [supported features](release_scope.md) for available backends and modes.

## Paper findings

The paper reports that:

- Direct-insertion demonstrations become less effective as clearance shrinks. Exploratory demonstrations allow successful insertion over a wider range of fits.
- Moderate observation perturbations give the largest learning gains in the reported comparisons. Stronger perturbations add behavioral variability without consistently improving learning.
- Combining exploratory demonstrations with force input improves success and reduces contact loads in simulation. The real-robot study also finds that using both improves success rates.

These results come from the paper, §III-A–D (experiment design) and §IV-B–E (experiments). The repository's runtime tests are listed separately in [validation](validation.md).

### Differences from the paper

| Topic | Paper | Current code |
| --- | --- | --- |
| Clearance | Per-side `c` | Total-gap `clearance_mm`; convert units explicitly |
| Observation perturbation | Episode-fixed Gaussian bias in the reported comparison | Both episode bias and step noise; choose the intended profile |
| Wrench processing | Includes learned MLP gravity/inertia compensation | Tare and EMA; the paper's learned compensation has not been verified here |
| Contact-load metrics | TMCF/TMCT average the largest 5% over contact timesteps | Full-rollout wrench peaks and simulation duration; these are different metrics |
| Datasets, trained results, real robot | Manuscript corpora and experiments | The repository does not include these datasets, trained weights, or a hardware deployment package |

See [evaluation](evaluation.md) for the metrics produced by the current code. The tests listed in [validation](validation.md) do not reproduce the paper's performance tables or hardware experiments.
