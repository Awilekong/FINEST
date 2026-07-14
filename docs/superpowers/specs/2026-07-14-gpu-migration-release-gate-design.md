# GPU Migration Release Gate Design

## Goal

Prove that the configurable MJX-Warp backend preserves the current single-arm
release task, training services, and learned-policy quality while providing a
measured end-to-end speedup over CPU simulation.

## Task contract

The active release configuration is the compatibility boundary. CPU and GPU
must share action scaling, action EMA, controller gains, gripper parameters,
reset settling, observations and their ordering, enabled observation noise,
wrist-wrench processing, reward components, success, and invalid-physics
termination. The CPU release behavior remains unchanged. A CPU-only
`noslip=0` compatibility profile is used for differential testing because
MJX-Warp has no noslip solver; learned GPU policies are still judged in the
unchanged CPU release environment.

Every active YAML field must affect both backends. Visual and dynamics
randomization are disabled in the current release and remain out of scope for
the GPU backend; enabling either with `simulation.backend=mjx_warp` must fail
configuration validation rather than become a no-op.

## Training services

GPU rank zero is the only process that initializes W&B or writes artifacts.
W&B supports the existing online, offline, disabled, directory, metadata, and
resume-ID behavior. TensorBoard is not produced. A local
`training_metrics.jsonl` remains available in every mode.

Checkpoints are written atomically and contain the RSL-RL policy and optimizer,
observation and reward normalization, iteration, global environment steps, and
evaluation queue state. Existing version-one checkpoints remain readable.

Training evaluation videos use a single asynchronous CPU sidecar. Each global
step trigger creates an immutable checkpoint task. The sidecar renders trained
and random policies for the configured cameras with overlays and metrics. The
trainer polls completed tasks and logs them to W&B. Resume is idempotent, the
trainer waits for the queue at shutdown, and any sidecar failure fails the job.

## Validation

Contract validation uses fixed resets and zero, random, and scripted actions.
Reset position, orientation, and joint tolerances are 2 mm, 2 degrees, and
0.02 rad. Controller torque tolerance is 5% relative L2 and 2 Nm maximum
absolute error. Fifty-step non-contact trajectories allow 5 mm end-effector
position RMSE and 5 degree orientation RMSE. Schemas, reward formulas, and
termination are exact contracts; contact behavior is compared statistically.

Learning validation uses CPU and GPU training seeds 0, 1, and 2. A three-million
step stage verifies all services and stops if GPU is both more than 15
percentage points worse in CPU-release success and more than 20% worse in final
raw return. Passing runs resume to thirty million steps. Each final policy is
evaluated on the same 256 CPU-release episode seeds. A 95% hierarchical
bootstrap over training seeds and episodes must put the GPU-minus-CPU success
lower bound above -5 percentage points and the invalid-physics upper bound
below +1 percentage point.

Performance validation runs CPU with 64 environments and GPU with one and four
A100s on the same host. First compilation is reported separately. Core training
uses two warm-up iterations, at least five measured minutes, and three repeats.
The full-service result includes checkpointing, W&B, all scheduled videos, and
the final queue drain. Four-GPU full-service throughput must be at least five
times the CPU baseline.

## Release decision

The release runner writes a resumable manifest plus JSON and Markdown reports.
The GPU backend remains experimental unless contract, service, learning-quality,
and speed gates all pass. A failed gate is a valid result and must be reported;
no release claim is made from smoke tests or partial measurements.
