# Single-arm peg insertion RL implementation review

This document records what was done while integrating and debugging the
single-arm peg-in-hole RL environment in `dexjoco-my`, from the SB3+PPO plan to
the latest evaluated checkpoint. It is intentionally written as an audit trail:
what changed, why it changed, what went wrong, how it was diagnosed, and what
still needs attention.

## 1. Final state

- Working branch: `feat/single-arm-insert-rl`
- Relevant commits:
  - `574daee feat: add single-arm insert rl environment baseline`
  - `126f250 feat: add sb3 ppo training for single-arm insert`
  - `cec36ae fix: stabilize single-arm insert rl grasp`
- Important point: the peg is still a free physical body. It was never made to
  kinematically follow the fingertip pose.
- Current best evaluated policy artifact:
  - Training run: `logs/single_arm_insert_sb3/stablegrasp_3m_64env`
  - Evaluated checkpoint: `checkpoints/model_2499840_steps.zip`
  - Eval output: `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840`
- Evaluation summary over 3 deterministic episodes:
  - random policy: 0/3 success episodes, cumulative reward about 322
  - trained policy: 1/3 success episodes, 245 success steps, cumulative reward about 1092
  - output videos were generated and checked as non-empty:
    - `trained_front.mp4`
    - `trained_wrist.mp4`
    - `random_front.mp4`
    - `random_wrist.mp4`
    - `reward_curve.png`
    - `eval_metrics.csv`

## 2. Reference behavior taken from IsaacLab

The implementation was repeatedly checked against IsaacLab's Factory
`peg_insert` environment:

- Actor observation:
  - fingertip position relative to fixed asset observation frame
  - fingertip quaternion
  - end-effector linear/angular velocity
  - previous actions
- Action:
  - 6D action: 3D position delta and 3D rotation delta
  - EMA smoothing factor: `0.2`
  - position delta threshold: `[0.02, 0.02, 0.02]`
  - rotation delta threshold: `[0.097, 0.097, 0.097]`
- Reward:
  - multiscale keypoint reward with coefficients `[5, 4]`, `[50, 2]`, `[100, 0]`
  - keypoints are centered around the held/fixed base frame, not around the peg tip
  - engage and success bonuses use the same root-frame success predicate
- Success:
  - root-frame xy threshold: `0.0025`
  - z threshold: `fixed_asset_height * 0.04`
  - success does not terminate the episode; timeout is still the normal episode end
- Reset/grasp:
  - held peg is spawned in the gripper, not attached to the gripper
  - IsaacLab disables gravity for the held asset during rollout
  - IsaacLab also disables global gravity during reset randomization, then restores normal gravity
  - Franka hand joints use a strong PD drive:
    - stiffness `7500`
    - damping `173`
    - effort limit `40`
  - gripper starts near the peg width before closing, instead of starting fully open

The MuJoCo version follows these ideas as closely as possible while keeping the
peg as a normal free joint object and using MuJoCo's actuator/controller APIs.

## 3. Commit-by-commit changes

### `574daee`: baseline single-arm insert RL environment

Main purpose: create the MuJoCo task and the first RL environment surface.

Important changes:

- Added single-arm and bimanual InsertJoco scene XML files.
- Added Panda hand XMLs used by the insert task.
- Added fixed-hole asset XML.
- Adjusted peg/hole assets to match IsaacLab asset size at 1.5x scale:
  - IsaacLab peg height: `0.050`
  - MuJoCo peg height after 1.5x: `0.075`
  - IsaacLab hole height: `0.025`
  - MuJoCo socket height after 1.5x: `0.0375`
- Added `PandaSingleAssemblyRLEnv`.
- Added RL observation/action space and reward computation.
- Added physical reset logic where the peg starts held in the hand.
- Added `body_gravcomp=1.0` for the held peg to match IsaacLab's held-asset
  gravity-disabled behavior during rollout.
- Added tests:
  - `scripts/test_insertjoco_contract.py`
  - `scripts/test_single_arm_insert_rl.py`

Important design choice:

- The peg was kept as a free joint object. There is no hidden kinematic
  constraint, equality weld, or fingertip-following update.

### `126f250`: SB3 PPO training/evaluation pipeline

Main purpose: add the first trainable RL route using existing libraries instead
of writing a custom algorithm.

Important changes:

- Added `scripts/train_single_arm_insert_sb3.py`
  - SB3 PPO
  - optional RecurrentPPO support
  - `VecNormalize`
  - `DummyVecEnv`/`SubprocVecEnv`
  - network architecture aligned with IsaacLab/RL-Games: `[512, 128, 64]`
  - PPO settings aligned with IsaacLab where practical:
    - `gamma=0.995`
    - `gae_lambda=0.95`
    - `learning_rate=1e-4`
    - `n_steps=128`
    - `batch_size=512`
    - `n_epochs=4`
    - `target_kl=0.008`
- Added `scripts/eval_single_arm_insert_sb3.py`
  - loads trained checkpoints
  - records deterministic trained policy videos
  - records random policy videos
  - writes `eval_metrics.csv`
  - writes `reward_curve.png`
- Added `scripts/test_single_arm_insert_sb3.py`.
- Added dependencies for SB3/SB3-contrib.
- Ignored generated training logs/checkpoints.

First training result:

- A short 100k run worked mechanically but did not learn success.
- A longer frame-fixed run later improved reward slightly but still had 0 eval
  success and MuJoCo QACC warnings on the peg free-joint DOFs.

### `cec36ae`: stabilize physical grasp and align reward frame

Main purpose: fix the biggest correctness/stability gaps found after training
and scripted diagnostics.

Important changes:

- Changed reward/success frame from peg tip/socket site to IsaacLab-style
  held-base/fixed-base frame:
  - added body-root rotation helper
  - keypoints are centered around peg body root and socket body root
  - success uses peg root to socket root xy/z metrics
- Added root-frame metrics to `info`:
  - `root_to_socket_xy`
  - `root_to_socket_z`
- Added root-frame metrics to eval CSV.
- Changed `_set_peg_to_success_pose()` to place peg root at socket root instead
  of deriving success from the old tip/socket-site convention.
- Added test for IsaacLab base-frame success pose.
- Stabilized gripper/controller:
  - added peg diameter constant: `0.0119`
  - added pregrasp width: `peg_diameter * 1.25`
  - gripper drive now uses:
    - stiffness `7500`
    - actuator damping `173`
    - force limit `40`
  - reset starts the gripper near the peg width before closing
  - reset opspace gain changed to IsaacLab-like reset gains:
    - position gains `(300, 300, 300)`
    - orientation gains `(20, 20, 20)`
  - rollout opspace gain reduced:
    - position gains `(200, 200, 200)`
    - orientation gains `(60, 60, 60)`
    - damping ratio `1.0`
- Added a scripted physical insertion regression:
  - verifies a slow insert trajectory does not eject the peg from the gripper
  - verifies peg free-joint acceleration stays bounded

Important correction:

- I first tested setting MuJoCo passive finger joint damping to `173`, but that
  was not equivalent to IsaacLab. IsaacLab's `damping=173` is drive damping in
  the hand actuator, not passive slide-joint damping. Passive damping made the
  behavior worse, so the final implementation maps it to MuJoCo's position
  actuator velocity term instead.

## 4. Major issues encountered and how they were handled

### 4.1 Initial peg/hole size and distance were not aligned

Problem:

- The asset looked too large and the peg/hole initial distance looked wrong.

Investigation:

- IsaacLab task config says:
  - peg height `0.050`
  - hole height `0.025`
  - peg diameter about `0.007986`
  - hole diameter about `0.0081`
- We chose IsaacLab asset size times 1.5, rather than keeping the larger scale.

Result:

- MuJoCo peg and hole dimensions were set/tested as IsaacLab 1.5x.
- Tests now assert the important local dimensions.

### 4.2 Hole top vs socket site caused confusion

Problem:

- The visual/semantic socket site was not the same as the physical collision
  top. There was a 4.5 mm-level discrepancy in some earlier checks.

Clarification:

- "Actual collision top" means the top z of the physical wall collision geoms.
- For reset observation, the useful fixed frame is the hole collision top,
  matching IsaacLab's "fixed asset tip" frame.
- For reward/success, IsaacLab does not use the top site. It uses the fixed
  asset root/base frame and a target held-base pose.

Result:

- Reset observation frame uses the hole top.
- Reward/success uses root/base frame.
- This removed the old false "near success" interpretation.

### 4.3 Reward/success frame was initially wrong

Problem:

- The early reward used peg tip and socket site. That was not IsaacLab's reward
  frame.
- A manually constructed "success pose" could maximize old reward while peg root
  was still about 4.5 mm above the socket root.

Diagnosis:

- Compared IsaacLab `factory_utils.get_held_base_pose()` and
  `get_target_held_base_pose()`.
- Found that peg_insert success target is fixed asset root/base frame with
  local z offset 0.

Fix:

- Switched keypoints and success to root/base frame.
- Added `test_success_pose_uses_isaaclab_base_frame()`.
- This test failed under the old implementation, then passed after the fix.

### 4.4 PPO did not learn under the first reward/frame version

Problem:

- Early training improved reward slightly but did not produce successful
  insertion.
- Long frame-fix training still produced 0 eval success and QACC warnings on peg
  free-joint DOFs.

Evidence:

- Earlier `framefix_3m_64env` eval:
  - random reward sum about 301
  - trained reward sum about 346
  - trained success steps 0
  - trained root xy improved but still missed the 2.5 mm success threshold

Conclusion:

- The policy was learning something, but physical grasp/contact stability was
  not good enough for reliable insertion.

### 4.5 Physical grasp instability

Problem:

- User explicitly warned that directly making peg follow fingertip would be
  invalid. The environment needed a real physical grasp.
- Some scripted insertions pushed/ejected the peg from the gripper.
- MuJoCo emitted QACC warnings on peg free-joint DOFs during training.

Investigation:

- Checked compiled MuJoCo model:
  - finger collision geoms already had tangential friction around `1.0`
  - peg friction was not obviously too low
  - original gripper actuator was much weaker than IsaacLab's hand drive
  - original reset opened gripper to 80 mm, then closed all the way to 0
- Ran one-variable scripted diagnostics:
  - only increasing passive finger damping made behavior worse
  - gripper pregrasp alone reduced QACC but made grasp weak
  - pregrasp + strong actuator drive + actuator damping improved scripted
    success and reduced peg ejection
  - reducing arm rollout gains reduced contact aggression

Fix:

- Kept peg free.
- Set pregrasp width before spawning/closing around the peg.
- Used MuJoCo position actuator drive parameters to mirror IsaacLab hand PD.
- Reduced single-arm RL opspace gains during rollout.
- Added `test_scripted_insert_does_not_eject_physical_grasp()`.

### 4.6 Long training became very slow near the end

Problem:

- A `3,276,800` step run was launched after the stability fixes.
- It wrote checkpoints up to `2,499,840` steps and TensorBoard scalars to about
  `2,891,776` steps.
- After that, TensorBoard/checkpoints stopped updating for a long time while
  workers still consumed high CPU.

Interpretation:

- This looked like the learned policy entered contact-heavy states that made
  rollout simulation much slower, not an immediate process crash.

Action taken:

- I interrupted the run instead of letting it consume indefinite time.
- Because there was no final `model.zip`, I copied the latest checkpoint into
  the filenames expected by the eval script:
  - `checkpoints/model_2499840_steps.zip` -> `model.zip`
  - `checkpoints/model_vecnormalize_2499840_steps.pkl` -> `vecnormalize.pkl`
- Evaluated that checkpoint.

Current risk:

- The environment is now demonstrably trainable to some success, but long
  training can still enter slow contact-heavy rollout regimes. This needs a
  follow-up stabilization pass.

## 5. Verification performed

Final tests after the latest code commit:

```bash
MUJOCO_GL=egl conda run -n forcejoco python scripts/test_single_arm_insert_rl.py
MUJOCO_GL=egl conda run -n forcejoco python scripts/test_single_arm_insert_sb3.py
MUJOCO_GL=egl conda run -n forcejoco python scripts/test_insertjoco_contract.py
git diff --check -- dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py scripts/test_single_arm_insert_rl.py scripts/test_single_arm_insert_sb3.py scripts/eval_single_arm_insert_sb3.py
```

All passed.

Expected warnings still appear from `dm_robotics.transformations` about NumPy
`where` usage. They are pre-existing warnings from dependency code and were not
the source of the RL failures.

## 6. Evaluation artifacts

Evaluation run:

```bash
MUJOCO_GL=egl conda run -n forcejoco python scripts/eval_single_arm_insert_sb3.py \
  --run-dir logs/single_arm_insert_sb3/stablegrasp_3m_64env \
  --output-dir logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840 \
  --episodes 3 \
  --max-steps 500 \
  --cameras front,wrist \
  --device cpu
```

Outputs:

- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/trained_front.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/trained_wrist.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/random_front.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/random_wrist.mp4`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/reward_curve.png`
- `logs/single_arm_insert_sb3/stablegrasp_3m_64env/eval_ckpt2499840/eval_metrics.csv`

Metric summary:

| policy | episodes | success episodes | success steps | reward sum | min root xy | min abs root z | min keypoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random | 3 | 0 | 0 | ~322.34 | 0.000178 | 0.037313 | 0.038926 |
| trained | 3 | 1 | 245 | ~1092.22 | 0.000296 | 0.000563 | 0.000915 |

The trained final row had a large `final_root_xy` because the successful episode
was not the last episode in the CSV; success is reflected in per-step success
flags and the min-distance metrics.

## 7. Current code files touched by the work

Core files:

- `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`
- `dexjoco/dexjoco/tasks/bimanual_assembly/config.py`
- `dexjoco/dexjoco/tasks/mappings.py`
- `dexjoco/dexjoco/tasks/policy_wrappers.py`
- `dexjoco/dexjoco/tasks/state_restorers.py`
- `dexjoco/dexjoco/sim/envs/__init__.py`

MJCF/assets added or changed:

- `dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_single.xml`
- `dexjoco/dexjoco/sim/envs/xmls/arena_insertjoco_bimanual.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand_left.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand_right.xml`
- `dexjoco/dexjoco/sim/envs/xmls/insertjoco_panda_hand_bimanual.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_round_peg_8mm.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_tray_insert_round_peg_8mm.xml`
- `dexjoco/dexjoco/sim/envs/xmls/industreal_tray_insert_round_peg_8mm_fixed.xml`

Training/eval/test files:

- `scripts/train_single_arm_insert_sb3.py`
- `scripts/eval_single_arm_insert_sb3.py`
- `scripts/test_single_arm_insert_rl.py`
- `scripts/test_single_arm_insert_sb3.py`
- `scripts/test_insertjoco_contract.py`

Dependency/config files:

- `.gitignore`
- `environment-dexjoco.yaml`
- `dexjoco/pyproject.toml`

## 8. Worktree note

The repository currently has many unrelated dirty changes, including README,
`opspace.py`, and many deleted task/env files. I treated those as pre-existing
or user-side changes and did not revert them.

The latest code commit only staged the four files relevant to the final grasp
stability fix:

- `dexjoco/dexjoco/sim/envs/panda_bimanual_assembly_env.py`
- `scripts/eval_single_arm_insert_sb3.py`
- `scripts/test_single_arm_insert_rl.py`
- `scripts/test_single_arm_insert_sb3.py`

## 9. Practical summary

What is now working:

- Single-arm insert RL environment exists and can be trained with SB3 PPO.
- Reset starts with the peg physically held in the gripper.
- Held peg gravity behavior is aligned with IsaacLab.
- Reward/success now uses IsaacLab's base-frame interpretation.
- The gripper/controller are no longer the obvious first-order failure mode.
- Evaluation videos, reward curve, and CSV metrics are generated.
- A trained checkpoint can produce successful insertion in at least one
  deterministic eval episode.

What is still not fully solved:

- Success rate is still low: 1/3 deterministic eval episodes for the latest
  usable checkpoint.
- Long training can enter very slow contact-heavy rollouts after about 2.9M
  steps.
- SB3 first version lacks IsaacLab's asymmetric critic state; actor observation
  is aligned, but critic does not receive held/fixed privileged state in the same
  way IsaacLab/RL-Games does.
- Further work should focus on contact stability, rollout slowdown diagnosis,
  and possibly adding a more IsaacLab-like privileged critic or curriculum.

Recommended next small target:

- Train from the stabilized environment for a shorter fixed budget, evaluate
  every checkpoint, and select the best checkpoint by deterministic success
  rate rather than waiting for a single long run to finish.
- In parallel, instrument contact-heavy episodes to identify whether slowdown
  comes from peg-socket wedging, hand-socket collision, or arm controller
  oscillation.
