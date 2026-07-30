# ViTacFormer vendored policy code

- Source repository: https://github.com/RoboVerseOrg/ViTacFormer.git
- Source commit: `9f3bfa9a7274edc9b56b275e01e70d192f6dc03b`
- Vendored date: 2026-07-24
- Vendored scope: complete repository
- License: Apache-2.0
- Extraction method: `git archive` from a shallow clone of the recorded commit

## Local adaptations

Files under `vitacformer/` are unmodified. InsertJoco-specific data conversion,
training configuration, model adaptation, checkpoint handling, policy serving,
and evaluation orchestration live in the parent `policy/ViTacFormer/`
directory.

Raw RL-expert collection and policy-independent simulator evaluation remain in
`benchmark/`.
