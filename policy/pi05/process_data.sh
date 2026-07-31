#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ $# -eq 0 || "$1" == -* ]]; then
  exec bash "${POLICY_DIR}/_process_pi05_data.sh" "$@"
fi
[[ $# -ge 3 ]] || {
  echo "Usage: bash policy/pi05/process_data.sh <task> <backend>/<profile> <episodes> [--overwrite|--validate-config]" >&2
  exit 2
}
for option in "${@:4}"; do
  if [[ "${option}" == "--validate-config" ]]; then
    PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
    cd "${PROJECT_ROOT}"
    exec conda run --no-capture-output -n "${CONDA_ENV:-forcejoco}" \
      python -m policy.pi05.process_data \
      --task "$1" --profile "$2" --episodes "$3" --validate-config
  fi
done
exec bash "${POLICY_DIR}/_process_pi05_data.sh" \
  --task "$1" --profile "$2" --episodes "$3" "${@:4}"
