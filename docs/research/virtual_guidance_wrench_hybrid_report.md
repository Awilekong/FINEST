# Hybrid Motion--Guidance Wrench feasibility report

## Outcome

The hybrid reformulation is substantially better supported than the original
whole-trajectory guidance-wrench formulation.

Using motion actions for free-space approach completely removes accumulated
wrist-residual drift before contact. Once a wrist-force event activates the
local guidance executor, both the 500 Hz oracle and 50 Hz perfect chunk policy
recover the demonstrated steady contact force. The strict frozen-threshold overall
result is still `FAIL_CONTACT_RENDERING`, because impact-peak and release-time
criteria fail. The scientifically useful classification is therefore:

**steady-contact feasibility passes; contact transients remain unresolved.**

This is evidence for a local contact action representation, not yet for a
complete contact-operation policy.

## Relation to Force Policy

Force Policy explicitly factors contact-rich manipulation into global
vision-guided free-space motion and a high-frequency local force policy after
contact. Its local controller estimates an interaction frame and executes
hybrid force-position control. The revised Virtual Guidance Wrench architecture
uses the same broad global/local factorization, but tests a simpler local
interface: one six-dimensional guidance wrench enters fixed virtual admittance
dynamics together with the current wrist wrench.

The defensible distinction is not "no mode decomposition." This implementation
still has one coarse motion/contact gate. The distinction is:

- no interaction-frame recovery inside the local contact stage;
- no axis-level force/motion selection mask;
- no separate target-motion and target-force actions;
- one local six-dimensional interaction action rendered by the environment and
  fixed virtual dynamics.

The Force Policy comparison is supported by its [project
page](https://force-policy.github.io/) and [RSS 2026
paper](https://arxiv.org/abs/2602.22088).

## Frozen experiment

The revision reuses the calibrated wrist-only demonstration from protocol 5.
No contact-force ground truth enters labels, switching, or control.

The 50 Hz primary comparison uses the same recorded future actual-pose chunks
before contact. Prediction horizon is 25 actions and execute horizon is 5.
The motion executor remains active until the current filtered world-TCP wrist
normal force reaches 0.25 N. At that event, the virtual state is initialized
once from the current actual pose and measured twist, and a recorded local
guidance sequence begins from the demonstration's corresponding 0.25 N event.
The local 50 Hz clock begins at the event and the 500 Hz admittance loop remains
continuous between policy queries. Chunk boundaries never reset virtual state.

The primary comparisons are full-trajectory 50 Hz motion-only replay, 500 Hz
hybrid oracle, 50 Hz hybrid perfect-policy replay, and a 50 Hz hybrid replay
whose online external-wrench input is forced to zero.

## Quantitative results

| Metric | Demonstration / threshold | 50 Hz motion only | 50 Hz hybrid | Result |
|---|---:|---:|---:|---|
| Pre-switch hybrid--motion max difference | <= 0.001 mm | -- | 0.000 mm | pass |
| Activation reference step | <= 0.5 mm | -- | 0.011 mm | pass |
| Hold normal force | 4.009 N | 0.613 N | 4.043 N | hybrid pass |
| Hold-mean force error | <= 0.5 N | 3.396 N | 0.034 N | hybrid pass |
| Local normal-force RMSE | <= 0.640 N | 2.706 N (global) | 0.629 N | hybrid pass |
| Impact-peak relative error | <= 20% | 89.3% | 30.2% | fail |
| Force-bearing contact z RMSE | <= 2 mm | 1.585 mm (global) | 1.799 mm | pass |
| Force-bearing release error | <= 40 ms | -- | 124 ms late | fail |
| Physical peak force | < 15 N | 0.776 N | 4.545 N | pass |
| Safety / invalid physics | none | none | none | pass |

The 500 Hz hybrid oracle and 50 Hz hybrid policy are nearly identical: hold
means are 4.044 N and 4.043 N, force RMSE values are 0.631 N and 0.629 N, and
both release errors are 124 ms. Policy-rate boxcar aggregation is therefore not
the limiting factor in this experiment.

With current wrist feedback forced to zero, force rises to 15.665 N and the run
hits the safety limit after only 261 local high-rate samples. Over the shared
window, the current-feedback run averages 4.005 N while the zero-feedback run
averages 8.631 N. The local contact behavior is causally dependent on current
wrist feedback rather than merely replaying a motion trajectory.

## Why steady force succeeds but impact does not

The motion prefix is exactly identical between the hybrid run and its motion
baseline, so the remaining error is not free-space guidance drift. However,
future actual-pose replay does not recreate the demonstration's velocity at the
force-trigger event through the pose-only servo:

- demonstration vertical velocity at the trigger: approximately -9.34 mm/s;
- 50 Hz replay vertical velocity at the trigger: approximately -2.41 mm/s;
- demonstration tangential x velocity: approximately 0.51 mm/s;
- 50 Hz replay tangential x velocity: approximately 4.85 mm/s.

The virtual controller correctly initializes from the replay's current state.
It therefore receives the recorded active guidance intent from a different
incoming velocity. Guidance wrench is not a desired force trajectory and does
not command the missing impact velocity back into existence. The environment
builds a lower initial reaction peak. Damping and live force feedback then
settle the system to almost exactly the demonstrated 4 N hold.

The numerical thresholds were frozen before replay. The final report is based
on a protocol-corrected rerun rather than an untouched preregistration: an
initial diagnostic exposed unequal trigger sampling and an unsuitable raw
geometric-contact release definition. Both corrections are documented in the
protocol record, and the corrected impact and release criteria still fail.

This result is consistent with the proposed interpretation: the action encodes
active interaction effort, while the realized motion and force depend on the
current state and constraints. It also exposes the cost of that interpretation:
perfectly replaying the action does not imply perfectly replaying a contact
transient when the state at mode entry differs.

## Release analysis

Release is evaluated when physical normal force falls below 0.25 N, not by the
last raw MuJoCo geometric contact. The latter includes near-zero-force grazing
contacts and gives a misleading timing result. Under the force-bearing
definition, hybrid release occurs 124 ms later than the demonstration.

The 4 N hold itself is stable, but during withdrawal the current reaction force
differs from the recorded reaction force. Because the guidance sequence is an
active cause rather than a force target, this changes the generated reference
velocity and delays unloading. This is a real limitation of open-loop recorded
guidance replay; it is not caused by the 50 Hz chunk rate.

## Interpretation and claim boundary

The revised idea is credible and better scoped:

> Use ordinary motion actions for global free-space execution, then use a
> guidance-wrench local action with high-rate wrist feedback to regulate a
> contact episode without recovering an interaction frame or choosing force
> axes explicitly.

This experiment supports stable sustained contact under that formulation. It
does not yet support claims about autonomous phase prediction, contact-impact
reproduction, release timing, learning, geometry generalization, or task
success. It also does not prove that Cartesian frames are irrelevant: all
wrenches and twists must still use one consistent frame, and a learned policy
must handle object-orientation variation.

## Recommended next validation

1. Treat the coarse phase scheduler as an explicit component and compare fixed
   wrist threshold, learned phase prediction, and hysteretic entry/exit gates.
2. Perturb contact-entry velocity while holding the local guidance sequence
   fixed. This directly measures the claimed state-conditioned consequence of
   one interaction intent.
3. Train the local policy with current pose, twist, and wrist wrench so it can
   adapt the guidance action after a shifted mode-entry state; recorded
   open-loop labels cannot do this.
4. Compare two local scopes: force build-up/hold only versus build-up/hold/
   release. A motion executor after force disengagement may be the cleaner
   global/local architecture.
5. Only after these tests, compare against Force Policy under the same phase
   labels and bottom-level servo, isolating interaction-frame/mask recovery from
   the rest of its global-local system.

The generated data and publication exports are under
`outputs/virtual_guidance_wrench_v6_hybrid/` and remain Git-ignored.
