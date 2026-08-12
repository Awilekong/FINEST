# Virtual Guidance Wrench proof-of-concept protocol v2

Status: frozen after the v1 pilot and before generating any v2 replay result.

## Why v2 is required

The v1 pilot compared guidance labels constructed from the demonstrated actual
TCP motion against a Cartesian control that replayed the original commanded
trajectory. That comparison did not use the same supervision source and cannot
attribute their error difference to the action representation. The v1 output is
retained as pilot evidence, but its `FAIL_EXECUTION` verdict is superseded by
`INCONCLUSIVE_UNFAIR_BASELINE`.

V2 changes only the comparison and attribution protocol. It does not tune the
virtual mass, damping, wrench filter, demonstration, controller gains, or
contact thresholds in response to replay performance.

## Frozen pose-only architecture

The virtual state is `(x_r, xi_r)`. At every 500 Hz step,

\[
M_v\dot\xi_r+D_v\xi_r=w_g+w_{\mathrm{ext}}^{current},
\qquad
x_r\leftarrow\operatorname{integrate}(x_r,\xi_r).
\]

`xi_r` is internal to the virtual admittance. Only Cartesian pose `x_r` is sent
to the existing operational-space pose controller. Target twist or acceleration
feed-forward is explicitly outside this experiment.

The frozen dynamics remain

\[
M_v=\operatorname{diag}(5,5,5,0.05,0.05,0.05),\qquad
D_v=\operatorname{diag}(100,100,100,1,1,1).
\]

The physics, pose servo, wrench loop and virtual dynamics run at 500 Hz. The
recorded policies run at 50 Hz with prediction horizon 25, execute horizon 5,
and no virtual-state reset at chunk boundaries.

## Fair actual-motion comparison

All four replay conditions use labels derived from the same demonstrated
**actual executed TCP motion** and the same initial state and pose controller:

1. `motion_oracle_500hz`: the next demonstrated actual pose is supplied every
   2 ms;
2. `motion_policy_50hz`: future demonstrated actual poses form a 50 Hz chunk,
   and each selected pose is held for ten physics steps;
3. `guidance_oracle_500hz`: the 500 Hz actual-motion-derived guidance wrench is
   integrated with current measured wrench;
4. `guidance_policy_50hz`: the 50 Hz actual-motion-derived guidance chunk is
   executed by the continuous 500 Hz admittance loop.

The two motion conditions establish the achievable error floor caused by using
an executed trajectory as a new pose reference. The two guidance conditions
are judged by their **excess error above the matched motion condition**, not by
comparison with the original commanded demonstration trajectory.

## Diagnostic wrench attribution

The 500 Hz guidance oracle is also replayed using the recorded demonstration
wrench. This is not a deployable condition and is not a success gate. It
separates pose-servo rendering error from the difference between current and
demonstration wrench. Offline inverse/forward identity must remain exact.

## Free-space gate

Both motion baselines and both guidance replays must remain contact-free, avoid
safety/physics termination, and satisfy maximum position error <= 3 mm, final
error <= 1 mm, and orientation RMSE <= 0.5 degrees.

Guidance is non-inferior to its rate-matched motion baseline when all excess
errors are no larger than the following frozen margins:

- position RMSE: 0.25 mm;
- position P95: 0.50 mm;
- maximum position error: 0.50 mm;
- final position error: 0.25 mm;
- orientation RMSE: 0.10 degrees.

The original 1 mm RMSE and 2 mm P95 thresholds are still reported, but are no
longer used to blame one representation for a rendering floor shared by both.
Contact replay is allowed only if both the 500 Hz and 50 Hz non-inferiority
gates pass.

## Contact and feedback gate

Contact replay runs the same four conditions. The primary proposed condition
is `guidance_policy_50hz` with current wrench. Its unchanged thresholds are:

- contact-onset error <= 20 ms;
- normal-force RMSE <= max(0.5 N, 15% of demonstration peak);
- steady-force mean error <= max(0.5 N, 10%);
- impact-peak relative error <= 20%;
- contact z-position RMSE <= 2 mm;
- release error <= 40 ms;
- peak force < 15 N;
- no NaN, divergence, safety stop, or virtual-state reset.

Finally, the same 50 Hz guidance chunk is replayed with external feedback set
to zero. A change exceeding 0.5 N in hold mean or peak force, or a safety stop,
counts as evidence that current wrench has a causal execution effect.

## V2 verdicts

- `FREE_SPACE_PASS`: both rate-matched guidance conditions are non-inferior;
- `INCONCLUSIVE_MOTION_RENDERING`: an actual-motion baseline violates the
  common safety/renderability limits;
- `FAIL_GUIDANCE_RENDERING`: the 500 Hz guidance oracle is inferior to the
  500 Hz motion oracle;
- `FAIL_POLICY_RATE`: only the 50 Hz guidance comparison fails;
- `CONTACT_PASS`: the primary 50 Hz guidance contact replay passes;
- `FAIL_CONTACT_RENDERING`: free space passes but primary contact replay fails.

This experiment still does not test policy learnability, perturbation
generalization, paper novelty, or real-robot stability.
