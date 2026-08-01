# Universal shape-conditioned MJLab policy

`universal_circle_square_hex` trains one recurrent PPO checkpoint for round,
square, and hexagonal insertion.  The condition mapping is fixed by the profile:

| index | one-hot | shape | asset |
| --- | --- | --- | --- |
| 0 | `[1, 0, 0]` | circle | `circle_clearance_0p5mm_rect_fixture_rlscale1p5_v2` |
| 1 | `[0, 1, 0]` | square | `square_clearance_0p5mm_rect_fixture_rlscale1p5_v2` |
| 2 | `[0, 0, 1]` | hexagon | `hexagon_clearance_0p02mm_rect_fixture_rlscale1p5_v2` |

The one-hot vector is appended to both actor and asymmetric critic observations.
All phases also expose the relative quaternion, so actor/critic widths remain
constant.  Polygon phases keep their symmetry-aware quaternion, yaw reward, and
success gate; the hexagon phase also keeps the v5 descent curriculum.
Deployment code can call `encode_shape_condition` with either the integer index
or the corresponding one-hot vector; invalid lengths, non-binary values, and
multi-hot inputs are rejected.

MJLab/MuJoCo Warp uses one static geometry specification per process.  The
universal launcher therefore rotates geometries at checkpoint boundaries.  Each
phase restores the same actor, critic, recurrent state contract, optimizer, and
VecNormalize statistics.  A phase change is not a new policy.

Validate the complete plan without training:

```bash
python -m script.rl.train_universal \
  --config task_config/regular_insert/mjlab/universal_circle_square_hex/train.yaml \
  --plan-only --device-check cuda:0
```

Start the full 75M shared schedule (approximately 25M samples per shape):

```bash
python -m script.rl.train_universal \
  --config task_config/regular_insert/mjlab/universal_circle_square_hex/train.yaml \
  --phase-iterations 32 \
  --output-root /path/on/data/disk/universal_circle_square_hex_seed0
```

Evaluate the same final checkpoint on a selected shape by supplying its asset:

```bash
python -m envs.rl.mjlab.eval \
  --run-dir /path/to/final/phase/run \
  --checkpoint /path/to/final/model.pt \
  --output-dir /path/to/eval/circle \
  --episodes 256 \
  --asset-id circle_clearance_0p5mm_rect_fixture_rlscale1p5_v2
```

Repeat the evaluation command for square and hexagon.  The checkpoint's stored
one-hot mapping is validated before the active asset override is accepted.
