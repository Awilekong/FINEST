# Virtual Guidance Wrench POC — protocol revision 5

This addendum is frozen before viewing revision-5 replay results. It replaces the
privileged MuJoCo peg--socket contact wrench used by revisions 3--4 with a wrist
force/torque measurement that is available to a real controller.

## Question isolated by this revision

Can the same recorded-guidance experiment reproduce free motion and contact force
when both offline label construction and online virtual admittance use only a
causally processed wrist wrench?

MuJoCo contact forces remain logged only as evaluation ground truth. They must not
enter the guidance labels, virtual dynamics, safety stop, contact-probe stopping
condition, or any calibration fit.

## Frozen wrist-wrench pipeline

Each environment reset is followed by a 0.6 s no-contact hold at the initial
orientation. The mean of the final 0.2 s of local six-axis wrist readings is the
run-specific tare. This mirrors the real-robot requirement to zero an unloaded,
non-contacting force/torque measurement before force-sensitive operation.

At every subsequent 500 Hz cycle:

1. subtract the run-specific local-frame tare;
2. rotate force and moment into the world frame;
3. transport the moment from the wrist site to the TCP;
4. apply the frozen environment-on-tool sign convention;
5. apply the same causal 20 Hz first-order low-pass filter offline and online.

The resulting signal is the only `external_wrench` used by inverse labels and
online virtual dynamics. The experiment retains fixed orientation and smooth,
slow translation, so this revision deliberately does not use simulator dynamics
to remove residual payload inertia. This is conservative and implementable with
the signals available from a physical wrist sensor. It also matches the intended
first real-robot protocol, where vendor payload calibration and external-wrench
estimation can replace this minimal tare.

## Expected result and attribution

- Static zeroing should remove the constant gravity/load contribution at the
  frozen orientation.
- Residual free-space wrench should mainly follow small translational
  accelerations. Because demonstration and replay use identical smooth motion and
  identical causal processing, much of this residual should cancel between the
  inverse label and online execution.
- In contact, the wrist estimate should track the normal peg--socket reaction
  closely enough to preserve the prior hold-force result.
- The 500 Hz recorded-wrench forward identity must remain numerical. Online replay
  can differ because its wrist signal follows the replayed motion rather than the
  demonstration motion.

The original free-space noninferiority and contact-force gates remain unchanged.
Additional sensor diagnostics report free-space wrench RMS/bias and wrist-versus-
contact-truth force error. If the wrist signal prevents safe free-space execution,
the result is classified as `INCONCLUSIVE_WRIST_ESTIMATION`, not a failure of the
guidance representation. No claim about arbitrary tool orientation, payload
change, or high-acceleration motion is made by this revision.

Revision-5 artifacts are written to `outputs/virtual_guidance_wrench_v5_wrist/`.
