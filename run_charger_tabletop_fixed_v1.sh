#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PROFILE="config/charger_insert/mjlab/tabletop_fixed_v1/train.yaml"
GPU_ID="${GPU_ID:-0}"
RUN_SMOKE="${RUN_SMOKE:-1}"
RUN_FULL_TRAIN="${RUN_FULL_TRAIN:-1}"
FULL_ORACLE_MIN_SUCCESS="${FULL_ORACLE_MIN_SUCCESS:-0.75}"
STAMP="$(date +%Y%m%d_%H%M%S)"
PREFLIGHT_DIR="logs/charger_tabletop_fixed_v1_preflight/${STAMP}"
mkdir -p "$PREFLIGHT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

require_imports() {
  python - <<'PY'
import importlib
required = (
    "mujoco",
    "mujoco_warp",
    "mjlab",
    "rsl_rl",
    "torch",
)
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as error:
        missing.append(f"{name}: {error}")
if missing:
    raise SystemExit("Missing runtime dependencies:\n  " + "\n  ".join(missing))
print("Runtime imports: PASS")
PY
}

check_oracle() {
  local json_path="$1"
  local min_success="$2"
  local require_all_descend="$3"
  python - "$json_path" "$min_success" "$require_all_descend" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
minimum = float(sys.argv[2])
require_all_descend = bool(int(sys.argv[3]))
data = json.loads(path.read_text(encoding="utf-8"))

invalid = int(data["invalid_physics"])
success = float(data["strict_success_rate"])
descend = float(data["descend_latched_rate"])

print(
    f"Oracle check: strict_success={success:.4f}, "
    f"descend_latched={descend:.4f}, invalid={invalid}"
)
if invalid != 0:
    raise SystemExit("Preflight failed: invalid physics detected")
if success + 1.0e-12 < minimum:
    raise SystemExit(
        f"Preflight failed: strict success {success:.4f} < {minimum:.4f}"
    )
if require_all_descend and descend < 0.999:
    raise SystemExit(
        f"Preflight failed: zero-randomization descend rate={descend:.4f}"
    )
PY
}

echo "================================================================================"
echo "Charger tabletop-fixed v1"
echo "profile:      $PROFILE"
echo "GPU_ID:       $GPU_ID"
echo "preflight:    $PREFLIGHT_DIR"
echo "smoke train:  $RUN_SMOKE"
echo "full train:   $RUN_FULL_TRAIN"
echo "================================================================================"

require_imports
python -m py_compile \
  envs/assets.py \
  envs/rl/mjlab/env.py \
  envs/rl/mjlab/state.py \
  envs/rl/mjlab/config.py \
  envs/rl/mjlab/eval.py \
  script/diagnose/diagnose_mjlab_insert_oracle.py \
  script/diagnose/validate_charger_tabletop_fix.py

python -m script.rl.train --config "$PROFILE" --resolve \
  > "$PREFLIGHT_DIR/resolved_train.yaml"
python -m script.diagnose.validate_charger_tabletop_fix \
  | tee "$PREFLIGHT_DIR/tabletop_contract.json"

python -m script.diagnose.diagnose_mjlab_insert_oracle \
  --config "$PROFILE" \
  --num-envs 16 \
  --steps 600 \
  --seed 200000 \
  --device cuda:0 \
  --zero-reset-randomization \
  --xy-descend-threshold-m 0.00025 \
  --phase-descend-threshold-deg 0.2 \
  --descend-action 0.20 \
  --fine-descend-action 0.20 \
  --fine-entry-remaining-m 0.005 \
  --contact-profile soft \
  --gripper-stiffness 7500 \
  --gripper-damping 250 \
  --gripper-force-limit 40 \
  --output-json "$PREFLIGHT_DIR/oracle_zero_random.json" \
  | tee "$PREFLIGHT_DIR/oracle_zero_random.log"
check_oracle "$PREFLIGHT_DIR/oracle_zero_random.json" 1.0 1

python -m script.diagnose.diagnose_mjlab_insert_oracle \
  --config "$PROFILE" \
  --num-envs 80 \
  --steps 900 \
  --seed 200000 \
  --device cuda:0 \
  --xy-descend-threshold-m 0.00025 \
  --phase-descend-threshold-deg 0.2 \
  --descend-action 0.20 \
  --fine-descend-action 0.20 \
  --fine-entry-remaining-m 0.005 \
  --contact-profile soft \
  --gripper-stiffness 7500 \
  --gripper-damping 250 \
  --gripper-force-limit 40 \
  --output-json "$PREFLIGHT_DIR/oracle_full_random.json" \
  | tee "$PREFLIGHT_DIR/oracle_full_random.log"
check_oracle "$PREFLIGHT_DIR/oracle_full_random.json" "$FULL_ORACLE_MIN_SUCCESS" 0

echo "All charger repair preflight checks passed."

if [[ "$RUN_SMOKE" == "1" ]]; then
  python -m script.rl.train \
    --config "$PROFILE" \
    runtime.gpu_ids='[0]' \
    training.total_timesteps=10240 \
    evaluation.enabled=false \
    video.enabled=false \
    logging.mode=disabled \
    experiment.name="charger_tabletop_fixed_v1_smoke_${STAMP}" \
    2>&1 | tee "$PREFLIGHT_DIR/ppo_one_iteration_smoke.log"
fi

if [[ "$RUN_FULL_TRAIN" != "1" ]]; then
  echo "RUN_FULL_TRAIN=$RUN_FULL_TRAIN; stopping after validated preflight."
  exit 0
fi

python -m script.rl.train \
  --config "$PROFILE" \
  runtime.gpu_ids='[0]' \
  run.resume_checkpoint=null \
  run.warm_start_checkpoint=null \
  2>&1 | tee "$PREFLIGHT_DIR/full_training.log"

echo "================================================================================"
echo "Training command completed."
echo "Preflight/training log: $PREFLIGHT_DIR"
echo "Run root: logs/rl/mjlab/charger_insert/charger_tabletop_fixed_v1_env80_30m"
echo "================================================================================"
