# Deployment action-authority audit

This audit separates what the recurrent policy requested from what the robot-side
stack was allowed to execute. It is descriptive analysis of an existing log and
does not command hardware.

## Chain

```text
raw policy action
  -> EMA filtered action
  -> ActionLimits effective action
  -> contact-recovery guarded action
  -> xArm API pose
```

Run the audit with the action scales from the deployment contract:

```bash
python -m script.interpretability.analyze_deployment_authority \
  --log /path/to/policy.jsonl \
  --output-dir /path/to/authority_audit \
  --translation-scale-m 0.01,0.01,0.007 \
  --yaw-scale-rad 0.035
```

## Trial-3 finding (2026-07-29)

The 300-step slow-contact failure log is dominated by a saturated downward
request: raw Z equals -1 on 204 steps, and EMA Z is at most -0.9 on 237 steps.
ActionLimits changed translation on 299 steps and yaw on 298. The contact guard
then changed Z on all 300 steps.

Relative to the EMA motion budget, the final guarded command retained 63.3% of X,
60.7% of Y, only 1.88% of Z, and 20.6% of yaw absolute motion. Within the guard
alone, Z authority was 24.4% of the already-capped effective command: 150.0 mm of
absolute effective Z budget became 36.6 mm. Signed effective motion was
`[+21.3, +5.6, -150.0] mm` and `-60.05 deg`; guarded motion was
`[+21.3, +5.6, -19.6] mm` and `-60.05 deg`. The xArm API displacement was
`[+19.12, +2.90, -15.20] mm` and `-59.85 deg`.

Recovery started at step 281 and occupied 19 steps, including 17 unloading
steps. The actor observation's previous-action block matches the filtered action
from two logged steps earlier (mean absolute error `6.0e-9`), not the immediately
preceding JSONL row. This agrees with the environment's pre-action observation
and post-action logging order and must be preserved when aligning explanations.

The control interpretation is therefore not “the policy executed a long
downward insertion.” The policy persistently requested downward motion, while
ActionLimits and especially the contact guard owned most of the realized Z
trajectory. Any sim-to-real attribution that omits these stages would overstate
policy authority.
