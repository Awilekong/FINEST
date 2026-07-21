#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/docs/reports/rlscale1p5/usb_a_tacinsert_t1_20260720}"
INITIAL_STATUS="${REPORT_ROOT}/exit_status.yaml"
CHAIN_STATUS="${REPORT_ROOT}/usb_a_tacinsert_t1_20m_chain.status"
POLL_SECONDS="${POLL_SECONDS:-60}"

mkdir -p "${REPORT_ROOT}"
{
  printf 'state: waiting_for_initial_5m\n'
  printf 'started_at: %s\n' "$(date --iso-8601=seconds)"
} >"${CHAIN_STATUS}"

while [[ ! -f "${INITIAL_STATUS}" ]]; do
  sleep "${POLL_SECONDS}"
done

if ! grep -Eq '^exit_code:[[:space:]]*0$' "${INITIAL_STATUS}"; then
  {
    printf 'state: initial_5m_failed\n'
    printf 'finished_at: %s\n' "$(date --iso-8601=seconds)"
  } >"${CHAIN_STATUS}"
  exit 1
fi

{
  printf 'state: resuming_to_20m\n'
  printf 'resume_started_at: %s\n' "$(date --iso-8601=seconds)"
} >"${CHAIN_STATUS}"

set +e
REPORT_ROOT="${REPORT_ROOT}" \
  "${REPO_ROOT}/scripts/connector_insert/resume_single_arm_usb_a_tacinsert_t1_5m_to_20m.sh"
exit_code=$?
set -e

{
  if [[ "${exit_code}" -eq 0 ]]; then
    printf 'state: completed_20m\n'
  else
    printf 'state: resume_failed\n'
  fi
  printf 'exit_code: %s\n' "${exit_code}"
  printf 'finished_at: %s\n' "$(date --iso-8601=seconds)"
} >"${CHAIN_STATUS}"

exit "${exit_code}"
