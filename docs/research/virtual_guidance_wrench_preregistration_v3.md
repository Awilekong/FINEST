# Virtual Guidance Wrench POC — protocol revision 3

This addendum is frozen before viewing revision-3 replay results. It changes only
the simulation measurement of the external wrench; the demonstration trajectory,
virtual dynamics, pose-only inner controller, action rates, chunks, and revision-2
acceptance margins remain unchanged.

## Why revision 2 is inconclusive

Revision 2 established a fair comparison between future-actual-pose chunks and
guidance-wrench chunks. It also showed that a 500 Hz guidance replay driven by the
recorded demonstration wrench produces exactly the same motion metrics as the fair
500 Hz motion baseline. However, the live replay used a statically tared wrist
force/torque sensor as `w_ext`. A MuJoCo site force sensor contains all transmitted
forces across the sensor cut, including payload and inertial terms. Static tare
therefore does not make it equal to the environment reaction required by

`M_v xi_dot + D_v xi = w_g + w_ext`.

The nonzero free-space residual accumulated because the virtual dynamics has no
stiffness. Revision 2 is therefore classified as
`INCONCLUSIVE_WRENCH_ESTIMATION`, not as a failure of the representation.

## Frozen revision-3 measurement

- `external_wrench` is the sum of MuJoCo peg--socket constraint wrenches, expressed
  as environment-on-tool in the world frame and transported from every contact
  point to the TCP.
- This is a continuous force sum, not a Boolean contact gate. It is naturally zero
  in free space and nonzero when the environment applies a contact reaction.
- A causal 20 Hz first-order low-pass filter remains in the 500 Hz loop.
- Raw and corrected wrist readings plus their world-TCP filtered form remain in
  every trace for diagnostics, but are not used by the virtual dynamics.
- A real-robot implementation would require a payload-, gravity-, and
  inertia-compensated external-wrench estimator. Contact ground truth is used here
  only to isolate the action-representation question from estimator quality.

## Frozen replay groups and gates

The four main groups remain:

1. future actual pose at 500 Hz;
2. future actual pose at 50 Hz with the same `H=25`, execute-horizon `5` protocol;
3. guidance wrench at 500 Hz with current environment wrench;
4. guidance wrench at 50 Hz with the same chunk protocol and current environment
   wrench.

All four send pose references only to the same bottom Cartesian controller. The
500 Hz guidance replay with recorded demonstration wrench remains a diagnostic
identity control. Revision-2 safe-render limits and rate-matched noninferiority
margins are unchanged. Contact replay proceeds only if both guidance rates pass
the free-space gate.

Revision-3 output is written to `outputs/virtual_guidance_wrench_v3`; revision-1
and revision-2 artifacts are retained unchanged.
