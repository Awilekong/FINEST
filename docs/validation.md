# Validation and release evidence

This page defines release gates and separately records executed checks. Unrecorded gates are not presumed to have passed. Record actual commands and results against the final candidate commit before marking a release complete.

| Gate | Required evidence | What it does not prove |
| --- | --- | --- |
| Source/static | Syntax, Ruff, configuration and asset reference checks | Simulation stability or policy quality |
| CPU contracts | Task/profile, dataset, manifest, action/protocol and metric tests | GPU execution |
| CPU runtime | Reset/step and short headless rollouts for all five tasks | Learned-policy success rates |
| GPU/MJLab | CUDA reset/step/contact and short expert-training checks for all five tasks | Long-run convergence |
| Policy adapters | Conversion, short training/load where feasible, real service and evaluator smoke by adapter/task | Published baseline performance |
| Documentation | Sphinx build with warnings as errors; working local links and current examples | Availability of external model weights |
| Fresh checkout | Independent install and canonical workflow smoke | Compatibility with old development artifacts |

For each run, retain the commit SHA, environment/dependency versions, hardware/renderer, command, exit status, passed/failed/skipped counts, and output location. Explain unavailable weights or GPU capacity explicitly. Do not turn a skipped runtime test into a passed capability claim.

The GitHub workflow runs a focused CPU contract subset and a separate documentation build. It is intentionally not a GPU or pretrained-model benchmark. Maintainer-side GPU and policy evidence complements those jobs.

The release is complete only when required code/runtime gates are recorded, source provenance is resolved, and branch/archive checks pass. Datasets, trained checkpoints, and performance tables are outside this release's required deliverables.

## Executed documentation check

The 2026-11-16 candidate working tree built successfully in an independent `finest-docs` Conda environment with Sphinx 8.2.3 and MyST 4.0.1. All 15 English/Chinese documents passed `sphinx -nW --keep-going -b html` without warnings. Doctrees were stored in the external runtime cache and HTML under `$OUTPUT_ROOT/finest/docs-build`.

The same environment passed `python -m pip check`. Local Markdown links, code-fence balance, workflow YAML parsing, and `git diff --check` were also checked. These are local documentation checks, not a remote GitHub Actions result or a final code/runtime release sign-off. Rebuild after final candidate changes.
