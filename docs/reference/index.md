# Reference

The reference section summarizes InsertJoco's stable public boundaries and
command entry points. It intentionally does not expose every internal Python
module as a supported API.

## Contracts

[Contracts](contracts.md) covers:

- task, asset, backend, and profile identity;
- raw episode v3 and online observation v3;
- RL expert and IL policy action specifications;
- policy manifest v2 and service protocol v2;
- evaluation metrics v1.

Consumers should compare versioned IDs and declared fields rather than infer a
format from array length or directory name.

## Commands

[CLI Reference](cli.md) lists profile resolution, training, evaluation, data
collection, policy serving, tests, and static checks. All commands run from the
repository root.

## Compatibility policy

Current entry points accept current task IDs, configuration structure,
contracts, and checkpoint manifests. Legacy task names, fingerprints, profile
paths, and manifest versions are not silently upgraded. Repackage a compatible
native weight only when the public observation/action contract is unchanged;
otherwise reconvert raw data and retrain.
