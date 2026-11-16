# Adding a policy adapter

Keep model-specific conversion, training, preprocessing, inference, and checkpoint packaging inside `policy/<adapter>/`. Use `policy/Your_Policy/` and a maintained adapter as the integration boundary; do not modify the evaluator to hide a model's incompatible action or observation representation.

An adapter must declare its observation requirements, consume the current raw-episode format, preserve time alignment, and emit the mode-specific public action contract. It must package native weights and all inference-time preprocessing artifacts with verified metadata.

Test conversion on a tiny valid dataset, one training/update step where dependencies allow it, packaged checkpoint load, server metadata, session reset, and common evaluator execution. Use fabricated fixtures only for contract tests and label them accordingly. A mocked endpoint is not evidence that the actual model trains or serves.

All formal task adapters must handle the five released task IDs without hardcoded asset/task paths. Keep optional heavyweight model dependencies isolated. Add a dependency/provenance record and preserve upstream licensing; third-party code is not renamed mechanically during project branding updates.
