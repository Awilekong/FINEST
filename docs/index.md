---
hide-toc: true
---

# FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback

```{figure} _static/paper-fig1.png
:alt: Fig. 1. Overview of the FINEST benchmark.
:target: _static/paper-fig1.png
:class: paper-figure

Fig. 1. Overview of the FINEST benchmark.
```

FINEST provides precision insertion tasks in MuJoCo and MJLab, with tools to train RL experts, collect demonstrations, and train and evaluate imitation policies.

[Quickstart](quickstart.md) · [Installation](installation.md) · [Code](https://github.com/Awilekong/FINEST) · [Paper website](https://awilekong.github.io/FINEST-Paper/) · [中文文档](zh/index.md)

## Insertion tasks

```{figure} _static/paper-fig2.png
:alt: Fig. 2. FINEST task suite and shared grasp-to-assembly stages.
:target: _static/paper-fig2.png
:class: paper-figure

Fig. 2. FINEST task suite and shared grasp-to-assembly stages.
```

| Suite | Tasks | Task ID |
| --- | --- | --- |
| Peg-in-Hole | Circle, triangle, square, pentagon, octagon | `regular_insert` |
| Connector | Type-C, USB-A | `connector_insert` |
| Charger | Two-prong charger insertion | `charger_insert` |
| Gear | Gear meshing; peg-gear assembly | `gear_insert`, `gear_assembly` |

All ten tasks run on CPU/SB3 and GPU/MJLab. The standard `insert_only` mode starts with the part already grasped. The full `grasp_then_insert` sequence is experimental.

Panda is the default robot. [Flexiv Rizon 4S + Grav](quickstart.md#flexiv-rizon-4s--grav) is available for `insert_only` RL training and evaluation. The imitation-learning adapters are ACT, DP, RDP, ViTacFormer, and visual-only π0.5; see [supported features](release_scope.md) for details.

## Experiments

Tight clearances make insertion sensitive to small alignment errors. FINEST studies whether demonstrations that include probing and correction help a policy recover from these errors, and how wrist force–torque feedback affects its behavior.

You can vary the assembly clearance, perturb an RL expert's target-pose observations to generate exploratory demonstrations, and compare policies trained with different data or force inputs. The [research design](research_design.md) describes these controls, the paper's findings, and the configuration details needed to reproduce a comparison.

## Using FINEST

```{raw} html
<div class="finest-steps">
  <div class="finest-step"><strong>Run a task</strong><p>Check a scene, choose a profile, and train an RL expert.</p><a href="quickstart.html">Quickstart →</a></div>
  <div class="finest-step"><strong>Train an imitation policy</strong><p>Collect demonstrations, prepare a dataset, and train a policy adapter.</p><a href="il_product_workflow.html">Collection and training →</a></div>
  <div class="finest-step"><strong>Evaluate a policy</strong><p>Serve a checkpoint and measure success, contact loads, and execution time.</p><a href="evaluation.html">Evaluation →</a></div>
</div>
```

For implementation details, see the [architecture](multi_task_rl_architecture.md) and [data and policy interfaces](contracts.md). [Test results](validation.md) record what has been run and which checks remain incomplete.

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
