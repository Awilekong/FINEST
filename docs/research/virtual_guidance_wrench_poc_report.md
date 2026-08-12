# Virtual Guidance Wrench minimal proof of concept

> Follow-up: revision 5 replaces privileged contact wrench with a causally
> processed wrist sensor and finds a sensing-coupled contact failure. See
> `virtual_guidance_wrench_wrist_report.md` for the current result.

## Executive result

The experiment supports the core force-control mechanism but does not satisfy the
full preregistered contact pose/timing gate.

- Free-space motion is self-consistent. At 500 Hz, guidance replay and the fair
  future-actual-motion baseline are numerically identical in every evaluated
  metric. At 50 Hz, guidance adds 0.087 mm position RMSE relative to the
  rate-matched motion baseline, below the frozen 0.250 mm noninferiority margin.
- Contact-force reproduction succeeds. The 50 Hz guidance replay produces a
  4.326 N hold force from a 4.183 N demonstration, 0.555 N normal-force RMSE, and
  18.1% impact-peak error; all frozen force and safety gates pass.
- The fair 50 Hz motion baseline reaches only 0.629 N during the same hold. Its
  force RMSE is 2.673 N. Guidance reduces this error by 79.2% while using the same
  actual-motion source, chunk timing, pose-only bottom controller, and initial
  state.
- Full contact trajectory reproduction fails the absolute gate. Guidance contact
  begins 130 ms late, contact-z RMSE is 2.705 mm, and release is 172 ms late,
  versus limits of 20 ms, 2 mm, and 40 ms.
- Current environment-wrench feedback is causal. Forcing feedback to zero leaves
  free motion unchanged, but raises the partial-hold mean from 4.339 N to
  10.287 N and the peak from 4.743 N to the 15.035 N safety stop.

The strict final classification is `FAIL_CONTACT_TIMING`, with a separate positive
finding that the free-motion and contact-force hypotheses pass.

## What was implemented

The policy is a perfect recorded policy rather than a learned network. It queries
at 50 Hz, returns a 25-action guidance chunk, executes the first five actions, and
queries again every 100 ms. One guidance action is held for 20 ms. During those
20 ms, the virtual admittance runs ten times at 500 Hz with the current external
wrench. Position, quaternion, and internal virtual twist remain continuous across
action and chunk boundaries.

The virtual state is

`(reference position, reference quaternion, world-frame virtual twist)`.

The twist is internal state only. Semi-implicit integration and an SO(3)
exponential map convert it to a Cartesian pose. The bottom controller receives
only that pose at every 2 ms cycle. No reference twist is sent to the robot.

The fair motion baseline uses future actual TCP poses from the same demonstration.
It follows the same 50 Hz chunk horizon and execute horizon and sends pose-only
references to the same operational-space controller. Thus both methods include
the same finite-bandwidth pose-rendering floor.

## Why a simulated robot does not exactly follow a pose target

MuJoCo integrates idealized dynamics, but the robot is not teleported to each
target. The pose target enters a finite-gain operational-space torque controller;
the arm and grasped object retain inertia, actuator limits, damping, contact
compliance, and one-cycle state evolution. A continuously changing target can
therefore lead the actual TCP.

The non-blocking interface is not itself the cause. It exposes the expected
finite-bandwidth lag because new targets arrive without waiting for convergence.
A blocking interface would reduce the lag by slowing or pausing the trajectory,
but would change the timing of the demonstrated task rather than make the same
dynamic replay exact.

This is why replaying future actual poses encounters the same issue as guidance:
an actual trajectory used as a new command is passed through the servo dynamics a
second time. The fair baseline quantifies that common error instead of attributing
it to the guidance representation.

## Corrections made before the final protocol

### External-wrench semantics

A statically tared wrist force/torque sensor is not equal to environment reaction.
It contains transmitted payload and inertial forces. With no virtual stiffness,
the small free-space residual accumulated into pose and orientation drift.

The final simulation protocol therefore sums MuJoCo peg--socket constraint
wrenches, transforms them to environment-on-tool in the world frame, transports
their moments to the TCP, and applies the frozen 20 Hz causal filter. This
continuous contact-force sum is naturally zero in free space; it is not a Boolean
contact-mode gate. Raw and transformed wrist data remain saved as diagnostics.

This isolates representation validity from wrench-estimator quality. A real robot
will require payload-, gravity-, and inertia-compensated external-wrench
estimation; static tare alone is not sufficient.

### Policy-rate discretization

An intermediate protocol inverted the virtual dynamics as one 20 ms Euler step,
then executed that label as ten 2 ms steps. It missed the rate-matched RMSE margin
by 0.010 mm. The final protocol uses the boxcar mean of the ten aligned 500 Hz
inverse labels for each 50 Hz action. This matches the action aggregation window
to the sample-and-hold executor. The online gates and virtual parameters were not
changed.

## Detailed result interpretation

### Free motion

The 500 Hz guidance replay exactly matches the 500 Hz future-actual-pose baseline:
1.424 mm RMSE, 2.185 mm P95, 2.225 mm maximum, 0.327 mm final error, and
0.144 degrees orientation RMSE. The common error is almost entirely actual robot
motion versus the requested pose, not virtual reference versus demonstration.

At 50 Hz, motion replay has 1.336 mm RMSE and guidance replay has 1.424 mm RMSE.
Guidance remains inside every frozen rate-matched margin and both are safely below
the 3 mm maximum and 1 mm final-error limits. The older absolute 1 mm RMSE gate is
not achieved by either representation, so it cannot isolate the action-space
effect.

### Contact

Before contact, the guidance virtual reference inherits the same pose-rendering
delay as the motion baseline. This shifts physical contact by 130 ms. After
contact, the live reaction wrench closes the virtual loop. The reference adapts
its penetration until the environment balances the learned active guidance, which
restores the demonstrated force despite the pose lag.

This is the central positive result: the future-actual-pose baseline loses force
authority, while the guidance representation reproduces hold and impact force
without a force/motion mask or force-control axis. However, the zero-stiffness
admittance has no mechanism to remove the earlier absolute phase error, so the
strict pose/onset/release claim is not yet supported.

### Causal ablation

When the current reaction wrench is replaced by zero, the active guidance keeps
driving penetration because nothing balances it. The run reaches the 15 N safety
limit. This rules out the interpretation that contact performance comes from an
open-loop motion trajectory hidden inside the guidance labels.

## What this experiment validates—and what it does not

It validates, in one deterministic simulated task, that:

1. actual motion and interaction wrench can be mapped through fixed virtual
   dynamics into a replayable 6D action;
2. a 50 Hz chunked guidance action can drive a continuous 500 Hz pose-only
   admittance executor without state resets;
3. live environment reaction can convert the same action mechanism from motion in
   free space to stable force in contact;
4. the current-wrench term is causally necessary for that force stability.

It does not validate policy learnability, visual inference, generalization,
novelty, real-sensor estimation, robustness to changed geometry/stiffness, or full
contact trajectory timing. The next technically meaningful experiment is not
training yet: first quantify whether better pose-servo tracking or phase-aligned
contact evaluation removes the common timing floor without changing the guidance
dynamics. After that, train matched motion and guidance policies on the same data.

## Artifact index

Revision-4 data, videos, and figures are under
`outputs/virtual_guidance_wrench_v4/` and are intentionally Git-ignored. The final
scorecard is exported as PNG, SVG, PDF, and TIFF. Protocol revisions are retained
in the adjacent preregistration documents so that measurement and discretization
corrections remain auditable.
