# Virtual Guidance Wrench wrist-sensing feasibility report

## Executive result

Revision 5 removes privileged MuJoCo contact wrench from guidance-label
construction and online virtual dynamics. Both now use a statically zeroed,
world-TCP transformed, causally filtered wrist force/torque signal. MuJoCo
peg--socket contact wrench is retained only as evaluation truth.

The result is a sensing-coupled contact failure:

- calibration succeeds: the slow vertical probe's wrist-versus-contact-truth
  normal-force RMSE is 0.0125 N;
- offline inverse/forward identity is numerical, and two demonstrations are
  deterministic;
- 50 Hz free replay remains safe, but its extra final error is 0.337 mm versus
  the frozen 0.250 mm margin (`INCONCLUSIVE_WRIST_ESTIMATION`);
- the small free-space drift changes the narrow-clearance contact geometry;
- 500 Hz guidance then reaches only 1.505 N during a 4.009 N demonstrated hold;
- 50 Hz guidance stops at 5,980/6,890 steps after its measured normal force
  exceeds the 15 N safety limit;
- zeroing feedback causes physical force runaway, confirming that feedback is
  causal, but current wrist feedback is not a clean environment-reaction signal.

This does not invalidate the virtual-admittance equation. It invalidates the
assumption that a tared wrist sensor can be substituted directly for the
environment-on-tool wrench in this task.

## Non-privileged wrench pipeline

Every environment is independently reset and held without environment contact for
0.6 s. The mean of the final 0.2 s of local wrist force/torque readings defines a
run-specific tare. At each later 500 Hz cycle, the implementation:

1. subtracts that local tare;
2. rotates force and moment into the world frame;
3. transports moment from the wrist site to the TCP;
4. applies the fixed environment-on-tool sign convention;
5. applies a causal 20 Hz first-order low-pass filter.

The filtered wrist estimate is the `external_wrench` used in both

`w_g = M_v * xi_dot + D_v * xi - external_wrench`

and

`M_v * xi_r_dot + D_v * xi_r = w_g + external_wrench_current`.

The contact truth array is not consulted by labels, replay, safety stopping,
probe stopping, or zeroing. It is used only to score the physical contact result
and quantify sensing error.

## Calibration and demonstration

The no-contact zeroing window is stable. The largest local-force standard
deviation during its final 0.2 s is 0.00060 N. During the slow vertical contact
probe, the wrist estimate has the correct sign and tracks contact truth with
0.0125 N normal-force RMSE.

The frozen demonstration has a 4.009 N physical hold mean and a 4.006 N wrist
hold mean. Across the entire demonstration, wrist-versus-contact-truth normal
force RMSE is 0.0142 N. Free-space wrist-force RMS is 0.0133 N, 0.0140 N, and
0.00081 N in world x, y, and z. The offline inverse/forward position RMSE is zero
and twist max error is `8.67e-19`.

These numbers initially make the wrist signal look adequate. The failure appears
only after it is placed inside a continuous zero-stiffness feedback loop.

## Free replay

The fair 50 Hz future-actual-pose baseline has 1.333 mm position RMSE and
0.299 mm final error. Wrist-guidance replay has 1.356 mm RMSE and 0.637 mm final
error. Thus guidance adds only 0.023 mm RMSE, but adds 0.337 mm final error and
misses the frozen 0.250 mm endpoint noninferiority margin by 0.087 mm.

All safe-render limits still pass: maximum error is 2.222 mm and orientation RMSE
is 0.203 degrees. A 500 Hz guidance run using the recorded demonstration wrist
signal exactly matches the 500 Hz motion baseline. The mismatch appears only when
the executor uses the replay's current wrist signal, isolating the error to the
closed-loop sensing path rather than inverse dynamics or pose rendering.

With no virtual stiffness, even a small residual is persistent input. A 0.02 N
unbalanced force with 100 N s/m damping corresponds to roughly 0.2 mm/s residual
virtual velocity. Over several seconds, sub-millimetre drift is therefore the
expected scale, not a numerical surprise.

## Contact replay

The sub-millimetre free-space drift is enough to change contact location in the
narrow socket. The 500 Hz replay makes side contact 3.564 s earlier than the
demonstration. During the 500 Hz hold:

- physical normal force is 1.505 N instead of 4.009 N;
- wrist-versus-contact-truth translational-force RMS grows from 0.040 N in free
  space to 0.354 N during approach and 1.388 N during hold;
- physical peak reaches 12.940 N later in the trajectory.

The 50 Hz replay stops at step 5,980 of 6,890 on the measured 15 N force limit.
This is not primarily a 50 Hz Boxcar failure because the 500 Hz oracle already
fails. The failure class is `FAIL_CONTACT_RENDERING` under wrist-only feedback.

The causal ablation forces feedback to zero while keeping the same guidance
actions. It stops earlier at step 5,000: partial-hold physical force rises to
9.603 N and physical peak reaches 14.989 N. Current wrist feedback therefore does
prevent unbounded penetration, but it does not reproduce the intended contact
because its nuisance components alter the motion before and during contact.

## Why demonstration/deployment consistency is insufficient

Let a wrist-derived signal be

`w_wrist = w_environment + r(state, payload, grasp, acceleration, contact)`.

Using the same sensor pipeline offline and online cancels the nuisance term only
when `r_replay` closely matches `r_demo`. The label contains `-r_demo`, while the
online dynamics receives `+r_replay`; the residual is `r_replay - r_demo`.

In free space this difference is small but is integrated. Once that drift changes
the first contact point, the grasp load and contact wrench transmission change,
so `r_replay` can differ substantially from `r_demo`. The cancellation assumption
then breaks exactly where the method most needs robust feedback.

## Flexiv Rizon 4s implications

The current Flexiv RDK documentation exposes three relevant levels of support:

- `ZeroFTSensor` automatically zeros the force/torque sensors and must be run
  without robot contact;
- `Tool::CalibratePayloadParams` calibrates tool mass, centre of mass, and inertia;
- robot state exposes raw flange-frame `ft_sensor_raw` as well as estimated
  `ext_wrench_in_tcp` and `ext_wrench_in_world`, with filtered and unfiltered
  variants.

The official Rizon datasheet lists a dedicated force/torque sensor for Rizon 4s
(0.5 kg included in the payload accounting), a Cartesian force range of 1--150 N,
Txy/Tz ranges of 3/5 Nm, 0.03 N force-sensing accuracy, and 0.005 N resolution.
The `ZeroFTSensor` primitive also exposes a `calibExtraPayload` option for
accounting for extra payload during calibration. These are manufacturer
specifications and still need verification on the exact robot/software version.

Official references:

- https://www.flexiv.com/software/rdk/api/basics5_zero_force_torque_sensors_8cpp-example.html
- https://www.flexiv.com/software/rdk/api/classflexiv_1_1rdk_1_1_tool.html
- https://www.flexiv.com/software/rdk/api/structflexiv_1_1rdk_1_1_robot_states.html
- https://flexiv.com/uploaded/en/resource/file/2024/09/20/5upqi2xywow.pdf
- https://primitive.flexiv.com/primitives/en/3.9/rizon4/Basic%20Force%20Control.html

For a real Rizon experiment, the appropriate first input is the vendor's estimated
`ext_wrench_in_world`, after force/torque zeroing, payload calibration, correct
active-tool selection, and TCP validation. Using `ft_sensor_raw` with only a tare
would reproduce the known weakness of revision 5. It should still be logged for
audit. Whether the vendor estimate is adequate must be measured with free-space
drift tests across pose, speed, and payload; the API name alone is not evidence
that all task-specific nuisance is removed.

## Boxcar average in plain language

The 500 Hz inverse process produces ten guidance-wrench labels during every
20 ms policy interval. A 50 Hz policy can output only one action for that interval.
Boxcar averaging replaces those ten high-rate wrench values with their arithmetic
mean. Online, that one mean wrench is held for the same ten 2 ms admittance
updates.

It preserves the average wrench, or equivalently the wrench-time area, over the
20 ms window. It does not average pose, does not average the live wrist feedback,
does not reset virtual state, and does not execute a whole action chunk open loop.
The wrist feedback is still refreshed at every 2 ms update.

With `H=25` and execute horizon 5, one policy query returns 25 consecutive 20 ms
mean-wrench actions. The executor uses only the first five actions (100 ms), then
queries again. Inside each 20 ms action, the same guidance value is held while ten
different current wrist measurements enter the virtual dynamics.

Boxcar averaging is a coherent rate conversion, not an exact solution for every
nonlinear/contacting 20 ms interval. An exact alternative would solve for the
single constant wrench whose ten high-rate simulated updates best match the
recorded endpoint or subtrajectory. Revision 5's 500 Hz failure shows that Boxcar
aggregation is not the limiting issue in the wrist-only experiment.

## Method consequence

The paper-level formulation remains theoretically coherent if `w_ext` is defined
as a sufficiently accurate estimate of environment-on-tool wrench. The practical
method should therefore state this estimator as a required interface rather than
equating it with raw wrist force/torque.

The most informative next experiment is on the actual Rizon 4s:

1. run `ZeroFTSensor` without contact;
2. calibrate and activate the exact tool/payload model;
3. log `ft_sensor_raw`, `ext_wrench_in_world_raw`, and filtered
   `ext_wrench_in_world` together;
4. quantify free drift under several poses and speeds before contact replay;
5. repeat the recorded-guidance experiment with the vendor external-wrench
   estimate;
6. separately test increased transverse virtual damping, a small leak/stiffness,
   and estimator deadband, clearly reporting that these change the rendered
   virtual dynamics.

Revision-5 data and figures are under
`outputs/virtual_guidance_wrench_v5_wrist/` and remain Git-ignored.
