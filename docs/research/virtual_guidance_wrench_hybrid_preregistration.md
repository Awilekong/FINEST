# Hybrid Motion--Guidance Wrench preregistration

This revision tests a narrower claim than the original whole-trajectory
guidance-wrench proof of concept. Free-space motion is represented by future
executed TCP poses. A virtual guidance wrench is used only during the local
contact-intent interval. No learned policy is trained: recorded chunk policies
return the frozen demonstration actions exactly.

The claim, comparison set, numerical thresholds, and wrist-only sensing rule
were frozen before inspecting hybrid replay results. Two protocol-conformance
corrections were made after an initial diagnostic run: the demonstration trigger
was changed from the next 50 Hz boundary to the exact 500 Hz threshold sample so
that demonstration and replay use the same event definition, and release was
changed from last raw geometric contact to the frozen 0.25 N force-bearing
threshold because MuJoCo reports long-lived near-zero-force grazing contacts.
The final results come from a complete deterministic rerun after both fixes.
Impact and release still fail, so neither correction turns a failed criterion
into a pass. This history is recorded to avoid presenting the run as a fully
untouched preregistration.

## Claim under test

Given a correct coarse contact schedule, a six-dimensional guidance wrench and
current wrist force/torque feedback can render post-onset force build-up, force
maintenance, and release without estimating an interaction frame or an
axis-level force/motion selection mask. The motion executor remains responsible
for the approach and first physical contact in this revision.

The method still requires a coarse motion/contact-intent gate. Therefore this
experiment does **not** support a claim of eliminating contact-mode scheduling.
It tests whether directional force/motion decomposition inside the local
contact stage can be removed.

## Frozen action and execution protocol

- Demonstration, calibration, virtual mass/damping, wrist processing, seed, and
  safety limits are reused unchanged from protocol revision 5.
- Both methods use actions built from the same executed demonstration motion.
- Motion-only baseline: 50 Hz future actual-pose chunks, prediction horizon 25,
  execute horizon 5, held for ten 2 ms servo updates.
- Hybrid method: the identical 50 Hz pose actions before contact intent, then
  50 Hz guidance-wrench chunks under a continuous 500 Hz virtual-admittance
  loop using the replay's current wrist wrench.
- A 500 Hz hybrid oracle is retained only to separate policy-rate error from
  execution error.
- Contact truth is used only for evaluation, never for labels, switching, or
  control.

The coarse transition is event-relative rather than tied to demonstration wall
time. The demonstration local guidance sequence begins at the exact 500 Hz
sample when its filtered wrist normal force first reaches 0.25 N. During replay,
the motion executor remains active until the current filtered wrist normal force
first reaches the same
0.25 N threshold. Contact truth is not consulted. At that single transition,
the virtual reference pose and twist are initialized from the replay robot's
current measured state, and the local recorded guidance sequence starts from
index zero. This removes the motion baseline's contact-time shift from the
local-policy phase alignment and prevents a reference jump. There are no
virtual-state resets at chunk boundaries. The local 50 Hz policy clock starts
asynchronously at the trigger; the final incomplete 20 ms label interval is
padded only for chunk construction and is not executed beyond the frozen local
sequence length.

Guidance remains active through the demonstrated release because release is a
contact operation outcome being tested. The trajectory ends after withdrawal;
this revision does not test a second guidance-to-motion transition.

## Fair comparisons

1. 50 Hz motion-only replay over the full trajectory.
2. 500 Hz motion-to-guidance hybrid oracle.
3. 50 Hz motion-to-guidance recorded perfect-policy replay.
4. The same 50 Hz hybrid replay with external feedback forced to zero.

The primary comparison is (1) versus (3). Comparison (2) diagnoses temporal
aggregation. Comparison (4) tests whether live wrist feedback has a causal
effect.

## Predictions frozen before replay

1. Before the replay wrist trigger, the 50 Hz hybrid trajectory should be
   numerically identical to the 50 Hz motion baseline because it uses the same
   actions and executor.
2. The motion-to-guidance switch should introduce no commanded-pose jump beyond
   one normal 2 ms reference update.
3. Starting guidance only at the measured contact event should remove the
   multi-second free-space accumulation of wrist residual seen in revision 5.
4. If current wrist feedback is an adequate environment-reaction estimate near
   contact, hybrid replay should recover contact timing and hold force much more
   closely than whole-trajectory guidance.
5. If hybrid replay still fails while the motion baseline succeeds, the failure
   is attributable to contact-local wrist mismatch, virtual-dynamics rendering,
   or their coupling, rather than free-space guidance drift.
6. Zeroing current external feedback should materially change penetration or
   contact force. It is an ablation, not a success criterion.

## Frozen metrics

Metrics after the wrist trigger are aligned by elapsed local-contact time rather
than global episode time. The absolute replay-versus-demonstration trigger delay
is reported as a diagnostic inherited from the motion executor, but it is not a
guidance success criterion. The existing local contact thresholds remain
unchanged: trigger-relative contact onset error no more than 20 ms;
normal-force RMSE no more than max(0.5 N, 15% of demonstration
peak); hold-mean error no more than max(0.5 N, 10%); impact-peak relative error
no more than 20%; contact-z RMSE no more than 2 mm; release error no more than
40 ms; physical peak below 15 N; no safety stop or invalid physics.
Force-bearing contact onset/release are defined by the 0.25 N normal-force
threshold. Raw geometric contact persistence is reported separately because
near-zero-force grazing contacts are not force-control engagement.

Additional hybrid checks are:

- pre-switch 50 Hz hybrid versus 50 Hz motion position max difference no more
  than 1 micrometre;
- reference jump at activation no more than 0.5 mm;
- exactly one executor-transition initialization and zero chunk-boundary
  virtual-state resets.

## Figure contract

Core conclusion: stage-local guidance must improve contact reproduction without
altering the preceding motion execution.

The final quantitative-grid figure will show (a) the frozen mode timeline and
activation point, (b) pre-switch trajectory identity and switch continuity,
(c) contact force onset/impact/hold/release, (d) contact-position error, (e)
current-wrist versus zero-feedback causality, and (f) a threshold scorecard.
The plotting backend is Python/matplotlib, with editable SVG/PDF and 600 dpi
TIFF plus PNG preview. Single deterministic runs are a systems identity test;
no confidence intervals or inferential statistics are claimed.
