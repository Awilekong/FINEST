---
title: InsertJoco
hide-toc: true
---

# InsertJoco

<div class="ij-home">
  <section class="ij-hero" aria-labelledby="ij-hero-title">
    <div class="ij-hero-copy">
      <p class="ij-eyebrow">MUJOCO · REINFORCEMENT LEARNING · IMITATION LEARNING</p>
      <h1 id="ij-hero-title">Contact-rich insertion,<br><span>built to be reproducible.</span></h1>
      <p class="ij-hero-lede">InsertJoco is a MuJoCo benchmark for precision insertion and assembly, with CPU and GPU reinforcement-learning backends, policy-independent data collection, and unified evaluation.</p>
      <div class="ij-hero-actions">
        <a class="ij-button ij-button-primary" href="introduction/quickstart.html">Get started</a>
        <a class="ij-button ij-button-secondary" href="tasks/index.html">Explore tasks</a>
        <a class="ij-button ij-button-ghost" href="../">Project website</a>
      </div>
      <dl class="ij-hero-stats" aria-label="Project summary">
        <div><dt>5</dt><dd>RL tasks</dd></div>
        <div><dt>2</dt><dd>native backends</dd></div>
        <div><dt>5</dt><dd>IL baselines</dd></div>
        <div><dt>v3</dt><dd>raw data contract</dd></div>
      </dl>
    </div>
    <div class="ij-hero-visual" role="img" aria-label="Reserved visualization area for a future InsertJoco simulation render">
      <div class="ij-visual-grid"></div>
      <div class="ij-fixture">
        <span class="ij-fixture-mouth"></span>
        <span class="ij-fixture-body"></span>
      </div>
      <div class="ij-insert-part"><span></span></div>
      <div class="ij-contact-ring"></div>
      <p class="ij-media-label"><span></span> Simulation preview coming soon</p>
    </div>
  </section>
</div>

## A benchmark with explicit boundaries

::::{grid} 1 2 2 4
:gutter: 3
:class-container: ij-capability-grid

:::{grid-item-card} Precision task families
:class-card: ij-info-card
Regular shapes, USB-A and Type-C connectors, chargers, gear insertion, and gear assembly share a catalog without collapsing their success semantics.
:::

:::{grid-item-card} Native CPU and GPU training
:class-card: ij-info-card
Use SB3 with the reference MuJoCo environments or MJLab with vectorized MuJoCo Warp execution. Profiles keep backend-specific training explicit.
:::

:::{grid-item-card} Policy-independent benchmark
:class-card: ij-info-card
Collect one versioned raw dataset, convert it inside each policy package, and evaluate deployable checkpoints through a common protocol.
:::

:::{grid-item-card} Contact-aware evaluation
:class-card: ij-info-card
Measure stable success alongside wrist force and torque, execution time, insertion progress, alignment, and structured failure reasons.
:::

::::

## Explore the task catalog

<div class="ij-task-grid">
  <a class="ij-task-card" href="tasks/index.html#regular-insert">
    <span class="ij-task-media ij-shape-regular" aria-hidden="true"><i></i></span>
    <span class="ij-task-meta"><strong>Regular Insert</strong><small>Circles and regular polygons</small></span>
  </a>
  <a class="ij-task-card" href="tasks/index.html#connector-insert">
    <span class="ij-task-media ij-shape-connector" aria-hidden="true"><i></i></span>
    <span class="ij-task-meta"><strong>Connector Insert</strong><small>USB-A and Type-C</small></span>
  </a>
  <a class="ij-task-card" href="tasks/index.html#charger-insert">
    <span class="ij-task-media ij-shape-charger" aria-hidden="true"><i></i></span>
    <span class="ij-task-meta"><strong>Charger Insert</strong><small>Dual-pin alignment</small></span>
  </a>
  <a class="ij-task-card" href="tasks/index.html#gear-insert">
    <span class="ij-task-media ij-shape-gear" aria-hidden="true"><i></i></span>
    <span class="ij-task-meta"><strong>Gear Insert</strong><small>Periodic phase alignment</small></span>
  </a>
  <a class="ij-task-card" href="tasks/index.html#gear-assembly">
    <span class="ij-task-media ij-shape-assembly" aria-hidden="true"><i></i></span>
    <span class="ij-task-meta"><strong>Gear Assembly</strong><small>Contact-rich meshing</small></span>
  </a>
</div>

All five registered RL tasks support the CPU/SB3 and GPU/MJLab backends. Media slots intentionally remain neutral until task renders are approved.

## One workflow, clear ownership

<div class="ij-pipeline" aria-label="InsertJoco training and evaluation workflow">
  <div><span>01</span><strong>Task profile</strong><small>Environment, asset, backend</small></div>
  <b aria-hidden="true">→</b>
  <div><span>02</span><strong>RL expert</strong><small>SB3 or MJLab checkpoint</small></div>
  <b aria-hidden="true">→</b>
  <div><span>03</span><strong>Raw episodes</strong><small>Named state, images, actions</small></div>
  <b aria-hidden="true">→</b>
  <div><span>04</span><strong>Policy package</strong><small>Convert, train, serve</small></div>
  <b aria-hidden="true">→</b>
  <div><span>05</span><strong>Unified eval</strong><small>Success, contact, failure</small></div>
</div>

## Start by resolving a profile

The smallest safe first step validates a complete training profile without starting a training run:

```bash
conda env create -f envs/environment.yml
conda activate insertjoco

python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml \
  --resolve
```

Continue with the [installation guide](introduction/installation.md), the [quickstart](introduction/quickstart.md), or the [configuration model](training/configuration.md).

## Project resources

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} Documentation
:link: introduction/overview
:link-type: doc
:class-card: ij-resource-card
Concepts, workflows, task semantics, and references.
:::

:::{grid-item-card} Source code
:link: https://github.com/Awilekong/InsertJoco
:class-card: ij-resource-card
MIT-licensed environments, benchmark code, policies, and assets.
:::

:::{grid-item-card} Paper & citation
:class-card: ij-resource-card ij-coming-soon
Coming soon. No citation record is published yet.
:::

:::{grid-item-card} Datasets & results
:class-card: ij-resource-card ij-coming-soon
Coming soon. Dataset and benchmark releases will be linked here.
:::

::::

```{toctree}
:hidden:
:caption: Introduction

introduction/overview
introduction/installation
introduction/quickstart
introduction/codebase_overview
```

```{toctree}
:hidden:
:caption: Tasks & Assets

tasks/index
tasks/task_modes
tasks/assets
```

```{toctree}
:hidden:
:caption: Training

training/index
training/rl_backends
training/configuration
```

```{toctree}
:hidden:
:caption: Data & Benchmarking

benchmarking/index
benchmarking/data_collection
benchmarking/evaluation
```

```{toctree}
:hidden:
:caption: Policies

policies/index
policies/custom_policy
```

```{toctree}
:hidden:
:caption: Reference

reference/index
reference/contracts
reference/cli
```

```{toctree}
:hidden:
:caption: Contributing

contributing/index
contributing/adding_tasks
```
