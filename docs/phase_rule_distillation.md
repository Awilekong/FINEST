# Phase machine and local-rule distillation

This final interpretability layer approximates the recurrent checkpoint with a
small, auditable surrogate. It is deliberately evaluated as an approximation;
the exported rules are not presented as the LSTM's literal internal algorithm.

```bash
python -m script.interpretability.distill_mjlab_phase_rules \
  --trace /path/to/recurrent_probe_trace.npz \
  --output-dir /path/to/phase_rules
```

## Surrogate structure

Simulator truth labels six mutually exclusive physical phases: approach,
aligned, contact, inserted, success, and unsafe. Priority is explicit, so unsafe
force overrides success and engagement. A shallow axis-aligned decision tree
predicts these phases using only the 25D actor observation. Tree depth is chosen
on validation episodes and reported on held-out episodes with both ordinary and
balanced accuracy.

The action surrogate contains one ridge-linear rule per sufficiently represented
phase, plus a global fallback. It reports three held-out fidelity levels:

- one global linear rule;
- local rules with the oracle physical phase, an upper bound;
- local rules with the shallow tree's predicted phase, the deployable surrogate.

Fidelity includes action-wise and mean R2, MAE, and sign agreement for meaningful
actions. The five strongest standardized input coefficients are exported for
each phase and action. A transition matrix summarizes the physical phase
machine without joining transitions across episode boundaries.

If predicted-phase fidelity is low, the correct conclusion is that the simple
surrogate is insufficient—not that the policy follows the exported rules.
