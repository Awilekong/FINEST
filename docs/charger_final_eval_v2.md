# Charger final evaluation v2

This patch fixes two evaluation-only issues discovered after the tabletop geometry repair and successful 30M PPO run.

1. **Peer-censored vector evaluation.** The MJLab single-arm environment performs synchronized rank-local reset. If one parallel world becomes invalid, healthy peers are reset as timeouts. A 256-world evaluation therefore cannot be interpreted as 256 independent completed task episodes. Formal evaluation now defaults to `num_envs=1`. Periodic training evaluation uses 32 independent episodes; the final checkpoint uses 256 independent episodes.
2. **Invalid-success overlap.** The previous evaluator accumulated success and invalid flags independently, so an episode could be reported as both strict-success and invalid. Training already treats terminal invalid physics as failure. Evaluation now applies the same rule: invalid physics takes precedence over success, while raw predicates are retained for audit.

For an already-completed run, `script.analysis.finalize_charger_tabletop_run` repairs the saved post-hoc episode table without rerunning the 256 episodes, copies and hashes the final checkpoint, parses the console training log, generates CSV/PNG curves, writes a final Markdown result, and selects representative success/failure episode indices for exact deterministic video replay.

Typical use:

```bash
conda activate forcejoco-mjlab
cd /home/lmy/InsertJoco-main

./finalize_charger_tabletop_v2.sh
./render_charger_selected_videos_v2.sh
```

The final artifacts are written under `<run>/final_result/`.
