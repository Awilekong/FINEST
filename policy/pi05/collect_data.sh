#!/usr/bin/env bash
# Collection runs in the selected simulator environment.
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
exec bash "${PROJECT_ROOT}/collect_data.sh" "$@"
