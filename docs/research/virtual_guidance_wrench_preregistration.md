# Virtual Guidance Wrench proof-of-concept preregistration

Status: frozen before replay data are generated.

## Scientific question

Can a six-dimensional guidance wrench recovered from executed motion and
interaction wrench be replayed through the same virtual mass--damper dynamics
to reproduce free-space motion and contact force, without a force/motion mask?

This proof of concept tests representation self-consistency and renderability.
It does not test imitation-learning accuracy, cross-demonstrator
canonicalization, perturbation generalization, or novelty relative to prior
work.

## Fixed virtual dynamics

All vectors are expressed at the TCP in the world frame, with external wrench
defined as environment-on-tool:

\[
M_v\dot\xi + D_v\xi = w_g + w_{\mathrm{ext}}.
\]

The parameters are fixed before collecting the demonstration:

\[
M_v=\operatorname{diag}(5,5,5,0.05,0.05,0.05),
\qquad
D_v=\operatorname{diag}(100,100,100,1,1,1).
\]

The translational and rotational time constants are both 50 ms. The online
integrator is semi-implicit Euler at 500 Hz. Policy actions are sampled at
50 Hz and held constant for ten virtual-dynamics steps. Rotation is integrated
on SO(3) by left-multiplying the exponential of the world angular-velocity
increment.

## Predictions frozen before replay

### Free space

For a constant guidance force and negligible external wrench,

\[
v(t)=\frac{w_g}{D_v}+
\left(v(0)-\frac{w_g}{D_v}\right)e^{-tD_v/M_v}.
\]

Velocity error decays with time constant \(M_v/D_v\), but an initial position
offset is not removed because \(K_v=0\). Exact-initial-state oracle replay
should therefore be nearly numerically exact, while perturbed free-space
position is not expected to converge without a new policy observation/action.

### Passive contact

Subtracting the demonstration and replay equations gives

\[
M_v\delta\dot\xi + D_v\delta\xi
=w_{\mathrm{ext}}(x_r)-w_{\mathrm{ext}}(x_d).
\]

For a locally passive environment,

\[
\delta w_{\mathrm{ext}}\approx-K_e\delta x-B_e\delta\xi,
\]

and therefore

\[
M_v\delta\ddot x+(D_v+B_e)\delta\dot x+K_e\delta x=0.
\]

Positive environment stiffness supplies a position-restoring term absent in
free space. At static contact, \(\xi=\dot\xi=0\), so
\(w_{\mathrm{ext}}=-w_g\). Steady contact force should be easier to reproduce
than contact onset and impact peak.

### Sampling and feedback

The 500 Hz oracle is expected to outperform the 50 Hz zero-order-held action
around impact. If the 500 Hz oracle fails after the Cartesian deterministic
control passes, the likely causes are wrench sign/frame, transition alignment,
integration, or insufficient inner-loop authority. If only the 50 Hz replay
fails, the representation is bandwidth-limited under the fixed virtual
dynamics.

With online external wrench forced to zero, the free-space phase should change
little. During contact, the guidance input inferred for the static hold is no
longer balanced in the virtual dynamics; the reference should keep moving into
the surface until force or tracking-error safety limits intervene.

## Figure contract

- Core conclusion: passive contact adds a restoring term to the same
  mass--damper guidance dynamics that only regulates velocity in free space.
- Archetype: quantitative grid with the contact/free error comparison as hero
  evidence.
- Backend: Python/matplotlib only.
- Output: editable SVG and PDF, PNG preview, and 600 dpi TIFF at double-column
  width.
- Panels: constant-guidance free response; free versus contact initial-error
  response; contact-stiffness sensitivity.
- Source data: analytic curves generated only from the fixed parameters above.
- Reviewer risks: the contact stiffness values in the theory figure are
  illustrative rather than measured; measured stiffness is added later as a
  separately labelled calibration result.

## Frozen decision thresholds

The Cartesian deterministic control must achieve position RMSE at or below
0.1 mm and normal-force RMSE at or below 0.1 N.

The primary 50 Hz free-space replay must remain contact-free and achieve
position RMSE at or below 1 mm, 95th-percentile error at or below 2 mm,
maximum error at or below 3 mm, final error at or below 1 mm, and orientation
RMSE at or below 0.5 degrees.

The contact replay must achieve contact-onset error at or below 20 ms, normal
force RMSE at or below the larger of 0.5 N and 15% of the demonstration peak,
steady-force mean error at or below the larger of 0.5 N and 10%, impact-peak
error at or below 20%, contact z-position RMSE at or below 2 mm, release-time
error at or below 40 ms, and peak force below 15 N.
