#!/usr/bin/env bash
# The shared evaluator owns task/backend/profile selection.
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd "${POLICY_DIR}/../.." && pwd -P)"
exec bash "${PROJECT_ROOT}/eval_policy.sh" "$@"
