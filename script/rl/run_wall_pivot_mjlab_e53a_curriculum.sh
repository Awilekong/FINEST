#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${WALL_PIVOT_PYTHON_BIN:-python}"
BASE_CONFIG="config/wall_pivot/V2/e53a_like/train.yaml"
LOG_ROOT="logs/rl/mjlab/wall_pivot/e53a_curriculum_mjlab"
STATUS_LOG="$LOG_ROOT/suite_status.log"
NUM_ENVS="${WALL_PIVOT_NUM_ENVS:-256}"
GPU_ID="${WALL_PIVOT_GPU_ID:-0}"
EVALS_PER_TRAINING="${WALL_PIVOT_EVALS_PER_TRAINING:-2}"
VIDEO_ENABLED="${WALL_PIVOT_VIDEO_ENABLED:-true}"
RUN_VALIDATED_BOOTSTRAP="${WALL_PIVOT_RUN_VALIDATED_BOOTSTRAP:-${WALL_PIVOT_RUN_UNSTABLE_LEGACY_START:-false}}"
ALLOW_APPROXIMATE_SAFE_START="${WALL_PIVOT_ALLOW_APPROXIMATE_SAFE_START:-false}"

cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
mkdir -p "$LOG_ROOT"

latest_run_dir() {
    local experiment_name="$1"
    find "$LOG_ROOT/$experiment_name" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort | tail -n 1
}

select_checkpoint() {
    local run_dir="$1"
    if [ -f "$run_dir/checkpoints/best_model.pt" ]; then
        printf '%s\n' "$run_dir/checkpoints/best_model.pt"
        return
    fi
    find "$run_dir/checkpoints" -maxdepth 1 -name 'model_*.pt' 2>/dev/null | sort | tail -n 1
}

run_stage() {
    local stage="$1"
    local timesteps="$2"
    shift 2
    local experiment_name="wall_pivot_mjlab_curriculum_${stage}"
    local transfer_args=()
    if [ -n "${PREV_CHECKPOINT:-}" ]; then
        transfer_args=("run.warm_start_checkpoint=$PREV_CHECKPOINT")
    fi
    echo "stage_start name=$stage timesteps=$timesteps transfer=${PREV_CHECKPOINT:-none} time=$(date -u +%FT%TZ)" | tee -a "$STATUS_LOG"
    "$PYTHON_BIN" -m script.rl.train --config "$BASE_CONFIG" \
        "experiment.name=$experiment_name" \
        "run.log_root=$LOG_ROOT" \
        "runtime.num_envs=$NUM_ENVS" \
        "runtime.gpu_ids=[$GPU_ID]" \
        "training.total_timesteps=$timesteps" \
        "evaluation.evaluations_per_training=$EVALS_PER_TRAINING" \
        "video.enabled=$VIDEO_ENABLED" \
        "${transfer_args[@]}" \
        "$@"
    local run_dir
    run_dir="$(latest_run_dir "$experiment_name")"
    if [ -z "$run_dir" ]; then
        echo "stage_failed name=$stage reason=no_run_dir time=$(date -u +%FT%TZ)" | tee -a "$STATUS_LOG"
        return 1
    fi
    PREV_CHECKPOINT="$(select_checkpoint "$run_dir")"
    if [ -z "$PREV_CHECKPOINT" ]; then
        echo "stage_failed name=$stage reason=no_checkpoint run_dir=$run_dir time=$(date -u +%FT%TZ)" | tee -a "$STATUS_LOG"
        return 1
    fi
    echo "stage_end name=$stage run_dir=$run_dir checkpoint=$PREV_CHECKPOINT time=$(date -u +%FT%TZ)" | tee -a "$STATUS_LOG"
}

COMMON_OBJECT=(
    "environment.include_object_state=true"
    "environment.box_mass_scale=0.6"
    "environment.box_half_size=[0.06,0.04,0.11]"
    "environment.finger_friction=1.2"
    "environment.finger_contact_solref=[0.004,1.0]"
    "environment.finger_contact_solimp=[0.95,0.99,0.001]"
    "environment.gripper_kp=2000.0"
    "environment.gripper_force_limit=100.0"
    "environment.gripper_max_opening=0.0001"
    "environment.lock_gripper=true"
    "environment.position_workspace_min_z=1.0"
    "environment.rotation_action_scale_deg=0.5"
    "environment.rotation_action_limit_deg=[0.0,0.0,0.0]"
    "environment.initial_box_lateral_offset_range=[0.0,0.0]"
    "environment.initial_box_wall_gap_range=[0.0,0.0]"
    "environment.initial_box_yaw_range_deg=[0.0,0.0]"
    "environment.object_position_noise_std=0.0"
    "environment.object_position_noise_clip=0.0"
    "environment.object_position_noise_mode=step"
    "environment.fail_on_hand_box_contact=true"
    "environment.action_smoothness_weight=0.0"
    "environment.force_penalty_limit=80.0"
    "environment.force_penalty_weight=0.0"
    "environment.wall_gap_penalty_weight=0.0"
    "environment.box_y_penalty_weight=0.0"
    "environment.box_y_penalty_deadband=0.015"
    "environment.contact_edge_margin=0.0"
    "environment.contact_edge_penalty_weight=0.0"
    "environment.contact_direction_reward_weight=0.0"
    "environment.contact_direction_penalty_weight=0.0"
    "environment.reach_reward_weight=0.0"
    "environment.reach_reward_min_theta_deg=80.0"
    "environment.progress_linear_weight=0.0"
    "environment.progress_quadratic_weight=0.0"
    "environment.progress_discount_factor=1.0"
    "environment.success_reward=100.0"
)

PREV_CHECKPOINT="${WALL_PIVOT_TRANSFER_CHECKPOINT:-}"
{
cat <<EOF
suite_start log_root=$LOG_ROOT num_envs=$NUM_ENVS gpu=$GPU_ID time=$(date -u +%FT%TZ)
sb3_e53a_lineage=e23a->e23b->e23c->e23d3->e31a->e32a->e33a->e35b->e35c->e37d->e38e->e41a->e41b->e41c->e43a->e44a->e44b->e45a->e46a->e48a->e48c->e48c2->e48d->e51b->e51d->e52a->e53a
mjlab_note=do_not_cold_start_e35_without_a_valid_prior_checkpoint; e23-e33 bootstrap must be reset-validated before a full MJLab curriculum run
EOF
} | tee -a "$STATUS_LOG"

if [ -z "$PREV_CHECKPOINT" ] && [ "$RUN_VALIDATED_BOOTSTRAP" != "true" ] && [ "$ALLOW_APPROXIMATE_SAFE_START" != "true" ]; then
    {
        echo "suite_abort reason=missing_transfer_checkpoint time=$(date -u +%FT%TZ)"
        echo "To run the rigorous path, set WALL_PIVOT_TRANSFER_CHECKPOINT to a validated prior-stage checkpoint."
        echo "To run the known approximate MJLab cold-start diagnostic anyway, set WALL_PIVOT_ALLOW_APPROXIMATE_SAFE_START=true."
        echo "To run the reset-validated E23-E33 bootstrap, set WALL_PIVOT_RUN_VALIDATED_BOOTSTRAP=true."
    } | tee -a "$STATUS_LOG"
    exit 2
fi

if [ "$RUN_VALIDATED_BOOTSTRAP" = "true" ]; then
run_stage e23a 750000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=400" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,0.0,-0.03]" \
    "environment.position_action_max=[0.22,0.0,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.098,0.108]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[0.0,0.0]" \
    "environment.initial_pitch_offset_deg=0.0" \
    "environment.initial_box_angle_range_deg=[15.0,35.0]" \
    "environment.reach_reward_weight=3.0" \
    "environment.reach_reward_min_theta_deg=5.0" \
    "environment.progress_discount_factor=0.995" \
    "environment.contact_direction_reward_weight=0.08" \
    "environment.contact_direction_penalty_weight=0.05"

run_stage e23b 600000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=400" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,0.0,-0.03]" \
    "environment.position_action_max=[0.22,0.0,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.098,0.108]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[0.0,0.0]" \
    "environment.initial_pitch_offset_deg=0.0" \
    "environment.initial_box_angle_range_deg=[15.0,55.0]" \
    "environment.reach_reward_weight=3.0" \
    "environment.reach_reward_min_theta_deg=5.0" \
    "environment.progress_discount_factor=0.995" \
    "environment.contact_direction_reward_weight=0.08" \
    "environment.contact_direction_penalty_weight=0.05"

run_stage e23c 800000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=450" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,0.0,-0.03]" \
    "environment.position_action_max=[0.22,0.0,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.098,0.108]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[0.0,0.0]" \
    "environment.initial_pitch_offset_deg=0.0" \
    "environment.initial_box_angle_range_deg=[30.0,75.0]" \
    "environment.reach_reward_weight=3.0" \
    "environment.reach_reward_min_theta_deg=5.0" \
    "environment.progress_discount_factor=0.995" \
    "environment.contact_direction_reward_weight=0.08" \
    "environment.contact_direction_penalty_weight=0.05"

run_stage e23d3 1000000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=500" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,0.0,-0.03]" \
    "environment.position_action_max=[0.22,0.0,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.098,0.108]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[0.0,0.0]" \
    "environment.initial_pitch_offset_deg=0.0" \
    "environment.initial_box_angle_range_deg=[80.0,90.0]" \
    "environment.contact_edge_margin=0.008" \
    "environment.contact_edge_penalty_weight=0.1" \
    "environment.reach_reward_weight=3.0" \
    "environment.reach_reward_min_theta_deg=5.0" \
    "environment.progress_discount_factor=0.995" \
    "environment.contact_direction_reward_weight=0.08" \
    "environment.contact_direction_penalty_weight=0.05"

run_stage e31a 600000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=450" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.03,-0.03]" \
    "environment.position_action_max=[0.22,0.03,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.132,0.142]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[45.0,70.0]" \
    "environment.wall_gap_penalty_weight=2.0"

run_stage e32a 400000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=450" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.03,-0.03]" \
    "environment.position_action_max=[0.22,0.03,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.132,0.142]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[45.0,85.0]" \
    "environment.wall_gap_penalty_weight=2.0"

run_stage e33a 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=450" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.03,-0.03]" \
    "environment.position_action_max=[0.22,0.03,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.132,0.142]" \
    "environment.initial_height_offset_range=[0.02,0.05]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[45.0,85.0]" \
    "environment.wall_gap_penalty_weight=3.0" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3"
else
    echo "stage_skip name=e23_to_e33 reason=mjlab_no_legacy_reset_schedule time=$(date -u +%FT%TZ)" | tee -a "$STATUS_LOG"
fi

run_stage e35b 1000000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=500" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.03,-0.04]" \
    "environment.position_action_max=[0.22,0.03,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.136,0.136]" \
    "environment.initial_height_offset_range=[0.065,0.065]" \
    "environment.initial_lateral_offset_range=[0.0,0.0]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.wall_gap_penalty_weight=3.0" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e35c 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=500" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.01,-0.04]" \
    "environment.position_action_max=[0.22,0.01,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.136,0.136]" \
    "environment.initial_height_offset_range=[0.065,0.065]" \
    "environment.initial_lateral_offset_range=[0.0,0.0]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e37d 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=550" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.136,0.142]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e38e 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=550" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.136,0.142]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e41a 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=650" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.15" \
    "environment.initial_distance_range=[0.136,0.142]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=40.0" \
    "environment.force_penalty_weight=0.05" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e41b 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=650" \
    "environment.position_action_scale=[0.0005,0.0005,0.0005]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.142]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=40.0" \
    "environment.force_penalty_weight=0.05" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e41c 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=750" \
    "environment.position_action_scale=[0.00035,0.00035,0.00035]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.142]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.reach_reward_weight=3.0"

run_stage e43a 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=750" \
    "environment.position_action_scale=[0.00035,0.00035,0.00035]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.142]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e44a 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=800" \
    "environment.position_action_scale=[0.00035,0.00035,0.00035]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.152]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.005" \
    "environment.contact_edge_penalty_weight=0.3" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e44b 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=800" \
    "environment.position_action_scale=[0.00035,0.00035,0.00035]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.152]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.012" \
    "environment.contact_edge_penalty_weight=0.4" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e45a 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=800" \
    "environment.position_action_scale=[0.0004,0.00035,0.0004]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.152]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.012" \
    "environment.contact_edge_penalty_weight=0.4" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e46a 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00045,0.00035,0.00045]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.012" \
    "environment.contact_edge_penalty_weight=0.4" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e48a 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00045,0.00035,0.00045]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-5.0,5.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.012" \
    "environment.contact_edge_penalty_weight=0.4" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e48c 700000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00045,0.00035,0.00045]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.012" \
    "environment.contact_edge_penalty_weight=0.4" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e48c2 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00045,0.00035,0.00045]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.012" \
    "environment.contact_edge_penalty_weight=0.4" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e48d 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00045,0.00035,0.00045]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.016" \
    "environment.contact_edge_penalty_weight=0.6" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e51b 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00055,0.00030,0.00055]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=25.0" \
    "environment.force_penalty_weight=0.12" \
    "environment.contact_edge_margin=0.016" \
    "environment.contact_edge_penalty_weight=0.6" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e51d 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00055,0.00030,0.00055]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=24.0" \
    "environment.force_penalty_weight=0.14" \
    "environment.contact_edge_margin=0.016" \
    "environment.contact_edge_penalty_weight=0.6" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e52a 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.00055,0.00030,0.00055]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.initial_box_wall_gap_range=[0.0,0.01]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=24.0" \
    "environment.force_penalty_weight=0.14" \
    "environment.contact_edge_margin=0.016" \
    "environment.contact_edge_penalty_weight=0.6" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

run_stage e53a 500000 "${COMMON_OBJECT[@]}" \
    "environment.max_episode_steps=900" \
    "environment.position_action_scale=[0.0008,0.00030,0.0008]" \
    "environment.position_action_min=[-0.15,-0.005,-0.04]" \
    "environment.position_action_max=[0.22,0.005,0.2]" \
    "environment.support_friction=0.08" \
    "environment.initial_distance_range=[0.136,0.162]" \
    "environment.initial_height_offset_range=[0.06,0.07]" \
    "environment.initial_lateral_offset_range=[-0.003,0.003]" \
    "environment.initial_pitch_offset_deg=20.0" \
    "environment.initial_box_angle_range_deg=[89.0,90.0]" \
    "environment.initial_box_yaw_range_deg=[-15.0,15.0]" \
    "environment.initial_box_wall_gap_range=[0.0,0.01]" \
    "environment.object_position_noise_std=0.004" \
    "environment.object_position_noise_clip=0.012" \
    "environment.wall_gap_penalty_weight=6.0" \
    "environment.box_y_penalty_weight=3.0" \
    "environment.force_penalty_limit=24.0" \
    "environment.force_penalty_weight=0.14" \
    "environment.contact_edge_margin=0.016" \
    "environment.contact_edge_penalty_weight=0.6" \
    "environment.contact_direction_reward_weight=0.05" \
    "environment.contact_direction_penalty_weight=0.03" \
    "environment.reach_reward_weight=3.0"

echo "suite_complete checkpoint=$PREV_CHECKPOINT time=$(date -u +%FT%TZ)" | tee -a "$STATUS_LOG"
