---
hide-toc: true
---

# Precision insertion through exploration.

```{image} _static/finest-banner.svg
:alt: FINEST — precision insertion and assembly, with a schematic peg and socket
:class: finest-banner
```

**FINEST — Force-aware INsertion with Exploratory Search Trajectories.**

When residual alignment error exceeds the available clearance, a nominal align-and-insert trajectory is no longer enough. The robot needs to probe contact, correct its pose, and sometimes withdraw and retry.

FINEST is a benchmark for studying this transition to submillimeter insertion. It makes **assembly clearance**, **exploratory demonstrations**, and **execution-time force feedback** separate experimental variables.

[Research design →](research_design.md) · [Run a first scene](quickstart.md) · [中文文档](zh/index.md)

## Three controlled factors

```{raw} html
<div class="finest-steps">
  <div class="finest-step"><span>01 / TASK DIFFICULTY</span><strong>Control the clearance</strong><p>Vary the mating gap independently of geometry scale. Change initial poses and friction to study distinct sources of difficulty.</p><a href="research_design.html#assembly-clearance">Geometry and units →</a></div>
  <div class="finest-step"><span>02 / TRAINING EXPERIENCE</span><strong>Generate exploration</strong><p>Perturb the target pose observed by a force-aware RL expert to elicit probing, correction, withdrawal, and retry.</p><a href="research_design.html#exploratory-demonstrations">How data is generated →</a></div>
  <div class="finest-step"><span>03 / ONLINE INFORMATION</span><strong>Use contact feedback</strong><p>Compare matched policy variants with and without wrist force–torque input, separately from the demonstration regime.</p><a href="research_design.html#force-feedback">Design the comparison →</a></div>
</div>
```

## From direct insertion to exploratory demonstrations

**Choose geometry and clearance → Set target-observation uncertainty → Train a force-aware expert → Retain successful rollouts, including recovery → Learn and evaluate a policy.**

Near-zero observation perturbation favors direct alignment and insertion. Greater uncertainty encourages a trained expert to use contact evidence to resolve misalignment. The dataset preserves the full successful trajectory, including earlier probing or failed contacts followed by recovery; exploration is not a hand-scripted action pattern.

The paper's central finding is that **exploratory demonstrations supply corrective experience during training, while force feedback supplies contact evidence during execution**. Their benefits are complementary; stronger perturbation does not automatically produce better training data. See the [research design and paper findings](research_design.md#paper-findings).

## Four suites, ten insertion tasks

| Suite | Concrete tasks | What changes |
| --- | --- | --- |
| Peg-in-Hole | Circle, Triangle, Square, Pentagon, Octagon | Cross-section, symmetry, and controlled clearance |
| Connector | Type-C, USB-A | Plug geometry and engagement constraints |
| Charger | Charger Insertion | Two-prong alignment and insertion |
| Gear | Gear Meshing, Peg-Gear Assembly | Tooth-phase alignment and coupled axial insertion |

These ten tasks are represented by [five public task IDs](release_scope.md#tasks-and-backends), with CPU/SB3 and GPU/MJLab backends. Formal evaluation uses **insert_only** to isolate insertion from grasp acquisition; **grasp_then_insert** remains experimental.

## Compare policies under a shared protocol

ACT, DP, RDP, ViTacFormer, and visual-only π0.5 connect to the same collection and evaluation interfaces. Keep geometry, clearance, controller, demonstration budget, and evaluation conditions matched when studying the effect of data or sensing. Force-input variants must declare their actual observation requirements; π0.5 remains a visual-only reference.

```{raw} html
<div class="finest-steps">
  <div class="finest-step"><strong>Run a scene</strong><a href="quickstart.html">Quickstart →</a></div>
  <div class="finest-step"><strong>Build a demonstration corpus</strong><a href="il_product_workflow.html">Collection and learning →</a></div>
  <div class="finest-step"><strong>Measure insertion behavior</strong><a href="evaluation.html">Evaluation →</a></div>
</div>
```

[Supported integrations](release_scope.md) · [Validation evidence](validation.md) · [Architecture](multi_task_rl_architecture.md)

```{toctree}
:hidden:
:caption: Get started

research_design
installation
quickstart
runtime
```

```{toctree}
:hidden:
:caption: Train & evaluate

il_product_workflow
evaluation
release_scope
```

```{toctree}
:hidden:
:caption: Extend FINEST

multi_task_rl_architecture
contracts
adding_rl_task
custom_policy_integration
```

```{toctree}
:hidden:
:caption: Reference

provenance
validation
中文文档 <zh/index>
```
