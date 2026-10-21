# Assets

Versioned insertion assets live under
`assets/mujoco/insertjoco_assets/<asset_id>/`. Each package contains a matching
XML entry point and `metadata.yaml`; meshes and materials remain beside those
files so the package can be hashed and reproduced offline.

## Asset metadata

The loader validates at least the following identity and capability fields:

```yaml
schema_version: "0.3"
asset_id: example_asset_v1
family: regular_polygon
shape: square
supported_backends: [cpu_sb3, mjlab]
supported_arm_modes: [single]
names:
  peg_body: example_peg
  socket_body: example_socket
  peg_collision_geom: example_peg_collision
  socket_wall_geoms: [example_socket_wall]
```

This is an illustrative subset, not a complete asset template. Runtime names,
phase/symmetry data, and task calibration must match the XML and the schema
accepted by `envs/assets.py`. Specialized schema `0.4` assets additionally
require initial poses, RL calibration, and task parameters.

## Compatibility

The task catalog validates asset family, optional shape restrictions, backend,
and single-arm support. Examples include:

- regular assets: circular or regular-polygon profiles;
- connector assets: USB-A or Type-C connector profiles;
- specialized assets: charger, gear insert, or gear assembly geometry.

An asset's SHA-256 covers its runtime XML, metadata, meshes, and materials.
Dataset and checkpoint identities retain this fingerprint; modifying a package
without changing its ID therefore still causes compatibility checks to fail.

## Generated arenas

InsertJoco composes a selected asset into a base scene and caches the result
under `assets/generated/arenas/`. Those files are runtime products and should
not be edited or committed. Make changes in the versioned asset package, then
let the arena builder produce a new fingerprinted cache entry.

Before adding geometry, decide whether it is merely a compatible variant or a
new task semantic. See [Adding Tasks](../contributing/adding_tasks.md).
