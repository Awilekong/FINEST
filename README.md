<h1 align="center">FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback</h1>

<p align="center">
  <a href="docs/installation.md"><img src="https://img.shields.io/badge/Python-3.11-3977A8?style=flat-square" alt="Python 3.11" /></a>
  <a href="docs/release_scope.md"><img src="https://img.shields.io/badge/Simulation-MuJoCo%20%2B%20MJLab-087F8C?style=flat-square" alt="MuJoCo and MJLab simulation" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="Project license: MIT" /></a>
</p>

<p align="center">
  <a href="https://awilekong.github.io/FINEST/"><strong>Documentation</strong></a> ·
  <a href="https://awilekong.github.io/FINEST/quickstart.html">Quickstart</a> ·
  <a href="https://awilekong.github.io/FINEST-Paper/">Paper website</a> ·
  <a href="README_zh.md">中文</a>
</p>

<p align="center">
  <a href="docs/_static/paper-fig1.png"><img src="docs/_static/paper-fig1.png" alt="Fig. 1. Overview of the FINEST benchmark." width="960" /></a>
</p>
<p align="center"><em>Fig. 1. Overview of the FINEST benchmark.</em></p>

FINEST (Force-aware INsertion with Exploratory Search Trajectories) provides insertion tasks, RL experts, and imitation-learning tools in MuJoCo and MJLab. It covers the workflow from expert training and demonstration collection to policy training and evaluation.

## Why exploratory demonstrations?

When alignment error exceeds the peg–hole clearance, moving straight into the hole often fails. A robot may need to probe, adjust its pose, or withdraw and try again. FINEST generates examples of these behaviors by training a force-aware RL expert with perturbed target-pose observations, then collecting successful episodes in full, including the corrections that led to success.

The benchmark lets you vary assembly clearance, demonstration type, and wrist force–torque input to study how each affects insertion. The [research design](docs/research_design.md) explains these experiments and the differences between the paper and the current code.

## Tasks, robots, and policies

<p align="center">
  <a href="docs/_static/paper-fig2.png"><img src="docs/_static/paper-fig2.png" alt="Fig. 2. FINEST task suite and shared grasp-to-assembly stages." width="960" /></a>
</p>
<p align="center"><em>Fig. 2. FINEST task suite and shared grasp-to-assembly stages.</em></p>

| Suite | Tasks | Task ID |
| --- | --- | --- |
| Peg-in-Hole | Circle, triangle, square, pentagon, octagon | `regular_insert` |
| Connector | Type-C, USB-A | `connector_insert` |
| Charger | Two-prong charger insertion | `charger_insert` |
| Gear | Gear meshing; peg-gear assembly | `gear_insert`, `gear_assembly` |

All ten tasks support CPU/SB3 and GPU/MJLab. The standard `insert_only` mode starts with the part already grasped; `grasp_then_insert` is experimental.

Panda is the default robot. **Flexiv Rizon 4S + Grav** is also available for `insert_only` RL training, checkpoint resume, and evaluation on both backends. See the [Flexiv setup](docs/quickstart.md#flexiv-rizon-4s--grav) for asset preparation and profiles.

The imitation-learning adapters are [ACT](policy/ACT/README.md), [DP](policy/DP/README.md), [RDP](policy/RDP/README.md), [ViTacFormer](policy/ViTacFormer/README.md), and [π0.5](policy/pi05/README.md). They share collection and evaluation tools, with a separate training environment for each adapter. ViTacFormer uses RGB, proprioception, and wrist F/T; π0.5 uses dual RGB and a task prompt. See [supported features](docs/release_scope.md) and [test results](docs/validation.md) for current coverage.

## Quickstart

Create the CPU environment and check a training configuration:

```bash
git clone https://github.com/Awilekong/FINEST.git FINEST
cd FINEST
conda env create -f envs/environment.yml
conda activate finest

python -m script.rl.train \
  --config config/regular_insert/sb3/default/train.yaml --resolve
```

Run commands from the repository root. `--resolve` validates the configuration without starting training. Before generating datasets or checkpoints, set up [storage paths](docs/runtime.md).

The [quickstart](docs/quickstart.md) covers a first rollout and RL training. For GPU dependencies, see [installation](docs/installation.md).

## Documentation

| Topic | Guide |
| --- | --- |
| Clearances, exploratory demonstrations, and force feedback | [Research design](docs/research_design.md) |
| Collecting data and training an imitation policy | [Imitation-learning workflow](docs/il_product_workflow.md) |
| Observations, actions, and metrics | [Data and policy interfaces](docs/contracts.md) · [Evaluation](docs/evaluation.md) |
| Adding tasks or policies | [Task profiles](docs/adding_rl_task.md) · [Policy adapters](docs/custom_policy_integration.md) |

For development guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md). FINEST uses the [MIT license](LICENSE); third-party licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
