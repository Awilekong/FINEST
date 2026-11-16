# Runtime paths

FINEST keeps generated data, checkpoints, results, and caches outside the code checkout. `finest_runtime.py` is the dependency-free path authority.

| Function | Project override | Shared root | Fallback |
| --- | --- | --- | --- |
| `data_root()` | `FINEST_DATA_ROOT` | `DATA_ROOT/finest` | `$XDG_DATA_HOME/finest/data`, or `~/.local/share/finest/data` |
| `model_root()` | `FINEST_MODEL_ROOT` | `MODEL_ROOT/finest` | `$XDG_DATA_HOME/finest/models`, or `~/.local/share/finest/models` |
| `output_root()` | `FINEST_OUTPUT_ROOT` | `OUTPUT_ROOT/finest` | `$XDG_STATE_HOME/finest/outputs`, or `~/.local/state/finest/outputs` |
| `cache_root()` | `FINEST_CACHE_ROOT` | `XDG_CACHE_HOME/finest` | `~/.cache/finest` |

A project override names the exact project directory. A shared root is namespaced with `finest`. Explicit roots must be absolute after home expansion. Resolving a root does not create directories. Applications must use these functions or configuration interpolation rather than guessing paths from the working directory.

```python
from finest_runtime import data_root, model_root, output_root, cache_root

print(data_root())
print(model_root())
print(output_root())
print(cache_root())
```

Configuration interpolation uses `${finest_path:data}`, `${finest_path:models}`, `${finest_path:outputs}`, and `${finest_path:cache}`. Functions are singular (`model_root`, `output_root`); interpolation keys use the names above.

User-provided checkpoint and dataset arguments must point to actual compatible artifacts. Storage roots do not rewrite arbitrary absolute paths in external code. Changing a shell variable does not update a Python process that is already running.

On a shared server, verify that persistent mounts are present before creating large outputs. FINEST's portable path helper does not mount storage or know the server's quota. Conda environments, generated simulation scenes, model downloads, and training results must follow the host's storage policy.
