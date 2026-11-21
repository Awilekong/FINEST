# Tests and validation

This page lists the checks used before a release and records completed runs below. Each record identifies what was tested and any remaining gaps.

| Check | What to run | Limits |
| --- | --- | --- |
| Source/static | Syntax, Ruff, configuration and asset reference checks | Simulation stability or policy quality |
| CPU contracts | Task/profile, dataset, manifest, action/protocol and metric tests | GPU execution |
| CPU runtime | Reset/step and short headless rollouts for all five tasks | Learned-policy success rates |
| GPU/MJLab | CUDA reset/step/contact and short expert-training checks for all five tasks | Long-run convergence |
| Policy adapters | Conversion, short training/load where feasible, real service and evaluator smoke by adapter/task | Published baseline performance |
| Documentation | Sphinx build with warnings as errors; working local links and current examples | Availability of external model weights |
| Fresh checkout | Independent install and canonical workflow smoke | Compatibility with old development artifacts |

For each run, record the commit SHA, dependencies, hardware and renderer, command, exit status, test counts, and output path. Include the reason for skipped tests, such as missing weights or unavailable GPU memory.

GitHub CI runs CPU environment, benchmark, and script regressions, an action-execution interface check, and the documentation build. GPU-only tests are skipped in CI and run separately by maintainers, along with model-specific checks.

Before a release, complete the required checks and source/archive review. Publishing datasets, trained weights, and performance tables is a separate step.

## Documentation checks (2026-11-16)

The 2026-11-16 candidate working tree built successfully in an independent `finest-docs` Conda environment with Sphinx 8.2.3 and MyST 4.0.1. All 15 English/Chinese documents passed `sphinx -nW --keep-going -b html` without warnings. Doctrees were stored in the external runtime cache and HTML under `$OUTPUT_ROOT/finest/docs-build`.

The same environment passed `python -m pip check`. Local Markdown links, code-fence balance, workflow YAML parsing, and `git diff --check` were also checked. These checks ran locally. Rebuild the documentation after further changes.

## CPU and policy checks (2026-11-16)

The release-candidate working tree passed 332 environment, benchmark, and script tests in the `finest` environment; 16 MJLab-specific checks skipped there and are validated separately on GPU. The command was `python -m pytest -q -rs -p no:cacheprovider test/envs test/benchmark test/script`, with EGL rendering and one CPU thread. MuJoCo was 3.4.0, PyTorch 2.12.1+cpu, NumPy 1.26.4, and SB3/sb3-contrib 2.9.0. The profile and trajectory references were regenerated for the expanded 120-profile catalog, V3 connector geometry, and pinned MuJoCo 3.4.0 physics; the trajectory JSON records its MuJoCo version.

All six CPU release profiles (four non-connector defaults plus USB-A and Type-C) completed 16 steps of real recurrent PPO training, checkpoint restoration to 32 total steps, and three-step checkpoint evaluation with front/wrist rendering. These short runs exercise all five tasks without measuring trained-policy success rates. Checkpoints, resolved configurations, and logs are under the validation output's `cpu-release-check/`; `core-evidence/verification.json` and JUnit record the checks.

The policy suite passed 177 tests without skips, with three additional optimizer-based DP step-count regressions. ACT, DP, and ViTacFormer completed actual short training runs, native loading, portable packaging, WebSocket serving, and MuJoCo evaluation on `regular_insert`. The RDP run is described below. The five-task/two-backend workflow matrix is separately unit-tested; these runs are not a 50-combination runtime benchmark.

π0.5 completed a real 445.9M-parameter random-initialization architecture smoke, checkpoint save/load, state-input invariance, and an OpenPI Policy → FINEST adapter → WebSocket → MuJoCo rollout. Run `python -m policy.pi05.smoke_model --output /absolute/output/path` in the prepared π0.5 environment to reproduce the architecture check. It uses dummy language variants with the full visual backbone, fixed token IDs, and identity action normalization. It does **not** verify pretrained-base fine-tuning, the full dataset-training CLI, or the standard pretrained checkpoint loader. The policy test record lists versions and these limits in `policy-evidence/verification.json` under the validation output root.

The full π0.5 CPU recipe also passed dependency resolution with the pinned LeRobot source archive and Gymnasium 0.29.1, without bypassing dependencies. This was a pip dry-run in an existing environment, not an independent full installation or fine-tuning run. ViTacFormer's actual smoke retained its default force branch (`use_force=true`), alongside RGB and Cartesian proprioception.

## GPU/MJLab checks (2026-11-16)

An independent `finest-mjlab` environment on NVIDIA A100 80GB / driver 535.129.03 passed 148 GPU regressions. The tested stack was MuJoCo 3.10.0, MuJoCo Warp 3.10.0.2 with EPA horizon 64, Warp 1.15.0, MJLab 1.5.0, RSL-RL 5.4.0, and PyTorch 2.12.1+cu126. CPU/MJLab controller parity retained its original tolerance; FINEST disables TF32 in its GPU environment to keep small controller matrix operations in IEEE float32. This process-wide choice also affects neural-network matrix throughput.

All six release profiles completed two-environment reset/step and geometry checks, actual 256-step training followed by restoration to a 512-step target, and 500-step evaluation from their resumed checkpoints without invalid physics. Each profile produced nonempty 640×640 front and wrist RGB frames. The GPU grasp/handoff regression uses the same action-EMA path as collection; the experimental planner still uses privileged simulator information.

The report `mjlab-release-verification.json` under the validation output root links the per-profile results, dependency inventory, and `mjlab-pytest.xml`. These runs check execution and physics stability; they do not measure convergence or trained-policy success rates.

## Independent checkout

After committing the candidate as `aed3547`, a separate clone passed 74 checks covering runtime roots, package layout, command entrypoints, assets, all profile definitions, real CPU training/restoration, checkpoint manifests, and evaluation metrics. It used the existing validated CPU environment; this was a fresh source checkout, not another dependency installation. Generated arenas correctly followed the new checkout location rather than reusing stale include paths. `git fsck --full` and the final strict 15-page Sphinx build also passed. The final documentation-only commit does not alter the tested runtime code. The cloned-checkout JUnit is `fresh-checkout.xml` in the external validation output.

## RDP runtime check (2026-11-16)

On 2026-11-16, the candidate working tree based on `3180bc7cd67b2adf735d3668edc55beb4765e39e` completed the real RDP AT and LDP training entry points (`policy/RDP/rdp_training/train.py --config-name=train_at_workspace` and `--config-name=train_ldp`) on CPU, with one optimizer step each and finite losses of 0.861408 and 1.141820. LDP resumed the saved checkpoint at epoch 1 and completed a further optimizer step.

Input was one three-frame episode collected from the real MuJoCo `regular_insert` environment, converted through the public RDP converter; it contained two RGB cameras, 14-dimensional state and 7-dimensional actions. The smoke configuration kept the 64-step action horizon, used a smaller diffusion U-Net (`down_dims=[32,64]`), and selected two DDIM denoising steps.

The packaged checkpoint then loaded after the original dataset path was moved and completed a real WebSocket-server-to-MuJoCo evaluation of three control steps: one latent query, three reactive decoder executions, finite force/torque metrics, and no invalid physics. The fixture started near insertion success and the resulting actions exceeded nominal ranges, so the run checks training, checkpoint portability, and serving, without measuring policy quality.

Artifacts, Hydra overrides and logs are under `$OUTPUT_ROOT/finest/validation/policy-runtime/rdp/{at,ldp,packaged/latest,evaluation}`. The environment used PyTorch 2.12.1+cpu, torchvision 0.27.1+cpu, MuJoCo 3.4.0, NumPy 1.26.4, Diffusers 0.43.0 and Accelerate 1.15.0; this was a combined validation environment, not a fresh installation of the complete RDP recipe. The focused RDP regressions passed 48 tests, and the checkpoint-manifest suite passed 7 tests, including preservation of packaged weights when a native checkpoint is overwritten.

## Flexiv Grav fingertip contact audit (2026-11-21)

The v4 robot asset adds convex collision surfaces for the exposed backing of both Grav fingertips. The surfaces follow the backing in the pinned vendor visual CAD, including the counterbore above its shoulder. The inner pad still provides a planar contact face.

A 0.9 × 1.0 × 0.9 mm box approached each fingertip along its local surface normal with the wrist fixed. At the rear lip, v3 first registered contact 11.10 mm inside the visible surface on both sides. The error at that location fell below 0.01 mm in v4. A 0.5 mm scan over 1,846 rear-face positions per fingertip found a maximum absolute discrepancy below 0.104 mm in CPU MuJoCo. At 21 inner-face positions per side, contact remained 0.10 mm inside the visible face. The reference is the first intersection of the entire box footprint with the rendered CAD triangles.

GPU MuJoCo Warp and CPU agreed on all 216 clear/contact checks bracketing the 108 paired approach positions by 0.03 mm. Their estimated contact boundaries differed by less than 0.001 mm. A separate sweep on the four sloped side-wing locations retained contact at every sampled inward displacement from 0.001 through 0.100 mm in 0.001 mm increments.

## Flexiv model and reset audit (2026-11-21)

The v3 model uses the manufacturer's fixed-base inertia and the Grav description's explicit zero mass for both fixed fingertip links. The gripper pad collision boxes remain a simulation approximation. A 32-configuration check compared the seven arm links, flange, gripper linkage and TCP against forward kinematics derived from the pinned Flexiv description. The wrist retains its physical ±3.0543 rad joint range.

For Flexiv, CPU MuJoCo and MJLab evaluate an alternative wrist IK seed at reset, sample the midpoint and end of a nominal vertical insertion, and prefer a reachable path with greater minimum joint clearance. Both torque controllers use the chosen pregrasp posture as the null-space reference. A candidate that reaches the starting pose is still available when neither candidate passes the vertical probes. The probes approximate a vertical path at the requested orientation.

On the V3 square peg with 0.5 mm clearance, the original 20 paired XY/yaw offsets improved from 9/20 to 20/20 stable insertions on CPU with the same scripted controller and timing. Both ±2° yaw cases at a 3 mm lateral offset also reached the bottom and held for 25 control steps on GPU. These checks use pregrasped parts and simulated pose feedback. Model preparation installs v3 alongside v2. The audited runs used the v3 fingerprint.

## Flexiv Rizon 4S + Grav (2026-11-17)

The Flexiv candidate adds 12 profiles: five task IDs, two backends, with separate USB-A and Type-C recipes. The original 120 profiles retain their composed configuration hashes. The robot assets are pinned by `assets/robots/flexiv_sources.json`; downloaded geometry and generated MJCF stay outside the checkout. All checks below use the final 0.5 ms Flexiv physics step and 20 ms control period. Panda retains its existing settings.

- CPU: `python -m pytest -q -rs -p no:cacheprovider test/envs test/benchmark test/script` passed **350 tests**, with 16 GPU-only skips. A focused follow-up for the robot, evaluation dispatch, Panda RL and golden trajectories passed 81 tests.
- GPU: the backend, MJLab algorithm/connector/validation, gear-assembly benchmark and MJLab contract test modules passed **148 tests** in `finest-mjlab`, without skips. These cover the checks skipped by the CPU environment.
- Flexiv reset and control: `script.smoke.smoke_flexiv_rl` passed all six task configurations on each backend. CPU used five seeds × 50 steps per configuration. GPU used three seeds × eight environments × 50 steps. The 8,700 total control steps include zero and small nonzero actions, finite actor/critic observations and rewards, grasp retention and peg-axis checks, with no unexpected termination. Maximum observed grasp distance was 3.7 mm on CPU and 4.7 mm on GPU.
- All 72 release configuration files (Panda and Flexiv) pass `script.setup.validate_release_profiles`. Ruff, `git diff --check` and the Sphinx build with warnings as errors pass. Negative checks reject cross-robot checkpoints and changed robot fingerprints while preserving legacy Panda manifests.

All six configurations per backend completed real PPO, resume and checkpoint evaluation (36 successful commands). CPU used one environment, eight-step rollouts and small 32-unit networks: 24 steps / three PPO updates initially, then 48 steps / six updates after resume; evaluation reloaded each checkpoint and its VecNormalize state. GPU used two environments and the stock recurrent architecture with 128-step rollouts: 768 steps / three updates initially, then 1,024 steps / four updates after resume. Each restored GPU checkpoint completed two 500-step evaluation episodes with zero invalid-physics rate. Exact commands and logs are in `cpu-training-final/summary.json` and `gpu-training-final/summary.json`. The runs check training, resume, and evaluation; they are too short to establish convergence.

CPU uses MuJoCo 3.4.0, SB3/sb3-contrib 2.9.0 and PyTorch 2.12.1+cpu. GPU uses the existing A100 80 GB environment with MJLab 1.5.0, MuJoCo 3.10.0, MuJoCo Warp 3.10.0.2, RSL-RL 5.4.0 and PyTorch 2.12.1+cu126. No dependency upgrade is part of this integration.

Reports, resolved training configurations, commands, JUnit XML and the rendered gear-assembly scene are under `$OUTPUT_ROOT/finest/validation/flexiv_rizon4s_grav/`. `cpu-smoke.json` and `gpu-smoke.json` record the task matrix. Trained-policy success rates and hardware deployment remain untested.

### V3 regular shapes

The default regular-insertion profile uses the original round peg. A follow-up
checks all five 0.5 mm V3 assets explicitly: circle, upright triangle, square,
pentagon and octagon. Each shape passed five CPU seeds × 50 steps and three GPU
seeds × eight environments × 50 steps, adding **7,250 control steps** without
unexpected termination, non-finite observations/rewards, or failed grasp/axis
checks. These are reset and control checks, not insertion-success measurements.

The triangular asset has a larger post-reset grasp-site offset: the maximum was
14.54 mm on CPU and 14.09 mm on GPU, within the existing 15 mm check. The other
four shapes stayed below 3.30 mm and 3.88 mm respectively. A separate CPU check
tracked the triangle's relative grasp position in the gripper frame for five
seeds × 100 steps. Its maximum change from the post-reset position was 0.033 mm;
the larger absolute offset did not indicate continuing slip in these runs.

The smoke command accepts `--asset-id` together with `--profile` and records the
resolved asset in its JSON output. Reports and the reproduction script are under
`$OUTPUT_ROOT/finest/validation/flexiv_rizon4s_grav/regular-v3/`:
`sb3.json`, `mjlab.json`, `triangle-grasp-diagnostic.json` and `check.py`.
