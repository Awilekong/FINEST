<p align="center">
  <img src="docs/_static/finest-banner.svg" alt="FINEST — precision insertion and assembly" width="960" />
</p>

<p align="center">
  <strong>A benchmark for submillimeter insertion with exploratory demonstrations and force feedback.</strong><br />
  Controlled clearances · Exploratory demonstrations · Force feedback
</p>

<p align="center">
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/Python-3.11-3977A8?style=flat-square" alt="Python 3.11" /></a>
  <a href="docs/release_scope.md"><img src="https://img.shields.io/badge/Simulation-MuJoCo%20%2B%20MJLab-087F8C?style=flat-square" alt="MuJoCo and MJLab simulation" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="Project license: MIT" /></a>
</p>

<p align="center">
  <a href="docs/index.md"><strong>Documentation</strong></a> ·
  <a href="docs/quickstart.md">Quickstart</a> ·
  <a href="docs/research_design.md">Research design</a> ·
  <a href="README_zh.md">中文</a>
</p>

**FINEST** — **Force-aware INsertion with Exploratory Search Trajectories** — studies insertion when residual alignment error exceeds the available clearance. A nominal align-and-insert trajectory can then fail: the robot needs to probe contact, correct its pose, and sometimes withdraw and retry.

## 🔬 Research idea

FINEST makes three parts of this problem controllable:

| Design | What it enables |
| --- | --- |
| **Controlled assembly clearances** | Vary peg–hole fit alongside geometry, initial pose, and friction to study where insertion policies reach their precision limits. |
| **Exploratory demonstration generation** | Perturb a force-aware RL expert's target-pose observations to elicit probing, correction, withdrawal, and retry. Retain successful rollouts, including their recovery behavior. |
| **Independent force-feedback comparisons** | Treat demonstration regime and policy access to six-axis wrist force–torque observations as separate experimental factors. |

Exploration comes from the expert's learned contact response, without hand-scripted search motions or added random-action bias. The paper finds complementary roles: **exploratory demonstrations provide corrective experience during training; force feedback supplies contact evidence during execution**. The [research design](docs/research_design.md) explains the mechanism, clearance conventions, and how the paper maps to this codebase.

## 🧩 Tasks and policies

**Ten concrete tasks across four suites** cover different mating geometries and contact constraints:

| Suite | Tasks |
| --- | --- |
| **Peg-in-Hole · 5** | Circle, Triangle, Square, Pentagon, Octagon |
| **Connector · 2** | Type-C, USB-A |
| **Charger · 1** | Charger Insertion |
| **Gear · 2** | Gear Meshing, Peg-Gear Assembly |

These instances map to **five code-level task IDs**, with **CPU/SB3** and **GPU/MJLab** backends. `insert_only` is the formal workflow; `grasp_then_insert` remains experimental. See the [task mapping](docs/research_design.md) and [support matrix](docs/release_scope.md).

[**ACT**](policy/ACT/README.md) · [**DP**](policy/DP/README.md) · [**RDP**](policy/RDP/README.md) · [**ViTacFormer**](policy/ViTacFormer/README.md) · [**π0.5**](policy/pi05/README.md)

The five policy adapters share collection and evaluation interfaces while retaining their own training environments. ViTacFormer uses RGB, proprioception, and wrist F/T; π0.5 uses dual RGB and a task prompt. Current runtime checks are recorded in [validation](docs/validation.md).

Panda remains the default robot. **Flexiv Rizon 4S + Grav** is selectable for `insert_only` RL on both backends; see the [setup and profile commands](docs/quickstart.md#flexiv-rizon-4s--grav).

## 🚀 Quickstart

Create the CPU environment and validate a training configuration:

```bash
git clone https://github.com/Awilekong/InsertJoco.git FINEST
cd FINEST
conda env create -f envs/environment.yml
conda activate finest

python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

`--resolve` checks configuration without starting training. Run commands from the repository root, and configure [external storage](docs/runtime.md) before generating data or checkpoints. For GPU setup and the complete train → collect → learn → evaluate workflow, follow the [installation guide](docs/installation.md) and [quickstart](docs/quickstart.md).

## 📖 Explore

| I want to… | Start here |
| --- | --- |
| Control clearances and generate exploratory demonstrations | [Research design](docs/research_design.md) · [Quickstart](docs/quickstart.md) |
| Train and evaluate a learned policy | [Imitation-learning workflow](docs/il_product_workflow.md) |
| Understand observations, actions, and metrics | [Public contracts](docs/contracts.md) · [Evaluation](docs/evaluation.md) |
| Add a task or bring my own policy | [New tasks](docs/adding_rl_task.md) · [Custom policies](docs/custom_policy_integration.md) |

---

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). FINEST is released under the [MIT license](LICENSE); third-party components retain their own licenses, documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
