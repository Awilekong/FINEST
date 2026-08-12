# Virtual Guidance Wrench POC — protocol revision 4

This addendum is frozen before revision-4 online replay. It corrects the policy-rate
label/executor discretization mismatch found in revision 3. Virtual parameters,
the pose-only bottom controller, demonstration trajectory, policy/chunk rates,
external-wrench definition, and all revision-2 acceptance margins remain fixed.

## Revision-3 observation and diagnosis

With the corrected environment-contact wrench, the 500 Hz guidance replay and
500 Hz future-actual-pose baseline were identical in every free-space metric. The
50 Hz guidance replay was safe but exceeded its rate-matched RMSE noninferiority
margin by 0.000010 m: 0.000260 m observed versus 0.000250 m allowed.

The 50 Hz label had been constructed by inverting one 20 ms Euler update, while
online execution held that label through ten consecutive 2 ms updates. Those are
different discrete systems. An offline, recorded-data-only timing audit showed
that this mismatch produced 0.178253 mm virtual-reference RMSE. Merely averaging
the ten already-defined 500 Hz inverse labels over each action interval reduced
that executor-consistency error to 0.000811 mm. No online revision-4 result was
viewed before freezing this change.

Revision 3 is therefore retained as `INCONCLUSIVE_POLICY_DISCRETIZATION`, not
reinterpreted as a pass.

## Frozen revision-4 label

For policy interval `n`, the 50 Hz action is

`w_g_50[n] = mean(w_g_500[10 n : 10 n + 10])`.

The ten high-rate labels are still produced by the fixed discrete inverse virtual
dynamics from the same actual demonstration motion and environment wrench. The
50 Hz action is held for ten 2 ms virtual-admittance updates, exactly matching its
aggregation interval. The former single-20-ms inverse label remains saved only as
a diagnostic array.

This is not endpoint fitting, trajectory optimization, or use of replay results.
It is a boxcar rate conversion of the same guidance signal and uses no information
unavailable in the recorded demonstration.

## Frozen gates

The four main replay groups, `H=25`, execute horizon `5`, 50 Hz query protocol,
pose-only bottom interface, safe-render gates, and rate-matched noninferiority
margins remain unchanged. Contact replay proceeds only if both guidance rates pass
the unchanged free-space gate. Revision-4 artifacts are written to
`outputs/virtual_guidance_wrench_v4`; earlier outputs remain unchanged.
