# Research design

**FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback** studies how robots complete insertion when visual alignment leaves an error larger than the available mating gap. FINEST stands for **Force-aware INsertion with Exploratory Search Trajectories**.

[中文](zh/research_design.md) · [Run a first scene](quickstart.md) · [Collect demonstrations](il_product_workflow.md)

## The question behind the benchmark

At generous clearances, aligning a part with its target and moving downward can be sufficient. As the fit tightens, residual errors from perception and execution can instead cause contact, misalignment, or jamming. A policy needs experience of **probing, correcting, withdrawing, and retrying**, together with observations that reveal what the contact means.

FINEST separates two sources of help: **corrective experience in training demonstrations** and **force–torque information during execution**. The expert that generates a demonstration can use force feedback even when the downstream imitation policy is trained without a force input. These are different experimental choices.

```{figure} _static/finest-research.svg
:alt: Three study controls: mating clearance, target-observation perturbation for generating exploratory demonstrations, and a direct/exploratory by without/with force-feedback comparison.
:target: _static/finest-research.svg

Conceptual study design. The drawn paths illustrate the mechanism; they are not measured trajectories or performance results.
```

## Assembly clearance

Parameterized assets make clearance an explicit difficulty variable. Peg cross-section controls symmetry and orientation sensitivity; the mating gap controls how much alignment error can be tolerated. Initial-pose and friction variations provide additional, separate controls over spatial configuration and contact dynamics.

The regular-geometry asset specification contains seven **total-gap** settings: **2, 1, 0.5, 0.1, 0.05, 0.02, and 0.01 mm**. It separates geometry scaling (`sim_scale=1.5`) from gap scaling (`clearance_scale=1.0`), so enlarging the part does not silently enlarge the configured gap. The supplied connector assets use a total gap of 0.5 mm; specialized charger and gear assets retain their own geometry definitions.

The generator supports one `--clearance-mm` value, `--all-clearances`, or seeded sampling with `--random-clearance-mm MIN MAX` and `--random-clearance-seed`. This sampling happens during asset generation; it does not change clearance every simulation step. New geometry must be registered in an appropriate profile and validated before use.

### Paper and code units

The paper's `c` is the **per-side clearance**. The current asset parameter `clearance_mm` is the **total size difference** between the socket and peg: diameter difference for circles, inradius-diameter difference for regular polygons. The profile boundary is offset by half that amount on each side.

For the current spec, with `clearance_scale=1`:

```text
total_gap_mm = clearance_mm
per_side_clearance_mm = total_gap_mm / 2
```

For example, a `clearance_0p5mm` asset has a 0.5 mm total gap and a 0.25 mm per-side gap. The paper's `c=0.5 mm` instead corresponds to `clearance_mm=1.0`. Its six per-side settings `2, 1, 0.5, 0.1, 0.05, 0.01 mm` map to total gaps `4, 2, 1, 0.2, 0.1, 0.02 mm`; not all are supplied presets. Check exported geometry and metadata rather than equating asset filenames with the paper's axis labels. A nominal gap is not a claim of achieved robot positioning accuracy.

Source: [asset specification](https://github.com/Awilekong/InsertJoco/blob/main/assets/spec/asset_spec_rlscale1p5.yaml) and [asset generator](https://github.com/Awilekong/InsertJoco/blob/main/script/asset/generate_insert_assets.py).

## Exploratory demonstrations

The paper uses task-specific, force-aware recurrent PPO experts. The actor combines an uncertain target-pose observation, proprioception, wrist force–torque measurements, and interaction history; the asymmetric critic has privileged state during training. Target-observation perturbation creates a reason to use contact information to resolve residual misalignment.

The generation mechanism is:

1. Choose geometry, clearance, initial-state randomization, and contact conditions.
2. Set the expert's target-position and orientation observation-noise regime.
3. Train a force-aware expert under that uncertainty.
4. Collect its rollouts and retain complete successful episodes, including any probing, correction, withdrawal, or recovery before completion.
5. Train downstream policies on separate demonstration corpora and compare them under matched evaluation conditions.

Near-zero perturbation tends to produce direct-insertion-dominant data; higher uncertainty can produce exploration-rich data. The mechanism perturbs **what the expert observes**, not its actions or the RGB pixels. The default collector executes the learned expert deterministically; it does not inject a scripted search motion. Demonstration composition depends on the resulting trained policy and must be measured, not inferred from a noise value alone.

### Fixed bias and step noise

The paper samples a target-observation perturbation at episode initialization and holds it fixed for that rollout. The implementation also supports fresh per-step noise. Keep these regimes distinct: generic default profiles can use step noise and are not automatically the paper's fixed-bias experiment.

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

Position standard deviations are in **metres** and angular standard deviations in **radians**. This block belongs to an environment profile; it is not a standalone training configuration. The [2 mm episode-bias profile](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_episode_noise_2mm_yaw0deg_fine_xy_30m/environment.yaml) and [zero-noise profile](https://github.com/Awilekong/InsertJoco/blob/main/config/regular_insert/mjlab/circle_v3_clearance_0p5mm_no_observation_noise_fine_xy_il/environment.yaml) illustrate the controls. Audit their full resolved settings and use matched training budgets before treating runs as an ablation.

Collection aligns front/wrist RGB, state, six-axis wrench, and actions. Successful episodes preserve recovery behavior rather than only the final insertion segment. The [collection workflow](il_product_workflow.md) explains checkpoint identity, storage, and conversion for each policy.

## Force feedback

Wrist force and torque provide execution-time evidence of interaction that images alone may not resolve. FINEST exposes a common six-axis wrist-wrench interface to expert generation and the policy adapters that consume it. Current runtime processing includes episode tare and EMA filtering; datasets and policy manifests record the relevant signals and observation requirements.

The paper isolates demonstration experience from online force input with a 2 × 2 design:

| Training demonstrations | Policy without F/T input | Policy with F/T input |
| --- | --- | --- |
| Direct-dominant | Nominal insertion experience | Nominal experience + online contact evidence |
| Exploratory | Corrective experience | Corrective experience + online contact evidence |

Use matched variants of the same architecture and keep geometry, clearance, controller, seeds, demonstration count, training budget, and evaluation horizon fixed. This is a study design, not a claim that every adapter exposes a universal force toggle. ViTacFormer has force/no-force configurations; its force branch uses a wrist-wrench proxy, not tactile images. The current π0.5 adapter is a **visual-only reference** and receives neither proprioception nor wrench.

Turning off an imitation policy's force input does not erase the expert's exploratory experience from its training data. Conversely, adding a force channel does not ensure that the training corpus contains examples of useful corrections. This distinction is central to the benchmark.

## Four suites and ten tasks

| Paper suite | Concrete tasks | Public task ID |
| --- | --- | --- |
| Peg-in-Hole | Circle, Triangle, Square, Pentagon, Octagon | `regular_insert` |
| Connector | Type-C, USB-A | `connector_insert` |
| Charger | Charger Insertion | `charger_insert` |
| Gear | Gear Meshing | `gear_insert` |
| Gear | Peg-Gear Assembly | `gear_assembly` |

Ten benchmark tasks are represented by five code-level task IDs. The formal `insert_only` protocol starts with the part already grasped so that insertion is studied independently of grasp acquisition and transport. Full grasp-to-assembly execution remains an experimental mode in this checkout. See [release scope](release_scope.md) for the backend and mode boundaries.

## Paper findings

The manuscript reports three main observations across its controlled studies:

- **Clearance exposes capability limits.** Direct-insertion demonstrations become less effective as the fit tightens; exploratory demonstrations extend the range of successful insertion.
- **Exploration is useful, but more perturbation is not always better.** Moderate perturbations give the strongest learning gains in the reported comparisons, while stronger perturbations increase behavioral variability.
- **Experience and feedback are complementary.** Exploratory demonstrations supply corrective examples; force input supplies online contact evidence. Their combination improves success and reduces contact loads in simulation; the real-robot study further supports their complementary success-rate benefits.

These are findings from the manuscript, not results of the repository's short runtime checks. Source: *FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback*, §III-A–D (benchmark design) and §IV-B–E (controlled studies).

### Reading the paper alongside this checkout

| Topic | Paper | Current checkout |
| --- | --- | --- |
| Clearance | Per-side `c` | Total-gap `clearance_mm`; convert units explicitly |
| Observation perturbation | Episode-fixed Gaussian bias in the reported comparison | Both episode bias and step noise; choose the intended profile |
| Wrench processing | Includes learned MLP gravity/inertia compensation | Tare and EMA are present; the paper's learned compensation is not established by this release |
| Contact-load metrics | TMCF/TMCT average the largest 5% over contact timesteps | Full-rollout wrench peaks and simulation duration; these are different metrics |
| Datasets, trained results, real robot | Manuscript corpora and experiments | No implied dataset/weight download or hardware deployment package |

Use the [evaluation specification](evaluation.md) for the outputs actually produced here and the [validation record](validation.md) for executed engineering checks. The paper's quantitative tables, figures, and real-robot experiments should not be relabeled as checkout validation.
