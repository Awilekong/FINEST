from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.tasks.registry import list_tasks, register_mjlab_task

from envs.rl.mjlab.config import (
    TASK_ID,
    WANDB_PROJECT,
    WANDB_TAGS,
    adaptive_learning_rate_enabled,
    checkpoint_interval_iterations,
    derive_training_plan,
    initial_action_mean,
    initial_action_std,
    initial_actor_output_gain,
    initial_learning_rate,
    task_config,
    training_recipe,
    wandb_product_config,
)
from envs.rl.mjlab.env import make_single_arm_insert_env_cfg
from envs.rl.mjlab.layout import run_dir_from_checkpoint


@dataclass
class ForceBenchModelCfg(RslRlModelCfg):
    layer_norm_enabled: bool = True
    output_init_gain: float = 1.0
    output_init_bias: tuple[float, ...] | None = None


@dataclass
class ContactResidualModelCfg(ForceBenchModelCfg):
    contact_residual_hidden_dim: int = 128
    contact_residual_action_scale: tuple[float, ...] = (
        1.0,
        1.0,
        0.5,
        0.5,
        0.5,
        0.5,
    )
    contact_residual_include_axial_force_in_gate: bool = False
    contact_residual_wrench_tip_offset_m: float = 0.0
    contact_residual_force_threshold_n: float = 1.0
    contact_residual_force_width_n: float = 2.0
    contact_residual_torque_threshold_nm: float = 0.01
    contact_residual_torque_width_nm: float = 0.03
    contact_residual_hold_action_threshold: float = 0.03
    contact_residual_hold_action_width: float = 0.10
    contact_residual_axial_hold_action_threshold: float = 1.0
    contact_residual_axial_hold_action_width: float = 0.10
    contact_residual_blocked_downward_action_threshold: float = -0.25
    contact_residual_blocked_downward_action_width: float = 0.10
    contact_residual_blocked_vertical_velocity_threshold_m_s: float = -0.008
    contact_residual_blocked_vertical_velocity_width_m_s: float = 0.004
    contact_residual_hold_max_relative_z_m: float = 0.065
    contact_residual_analytic_tip_guidance_enabled: bool = False
    contact_residual_analytic_tip_guidance_override_planar: bool = False
    contact_residual_analytic_tip_guidance_offset_m: float = 0.06
    contact_residual_analytic_tip_guidance_threshold_nm: float = 0.005
    contact_residual_analytic_tip_guidance_width_nm: float = 0.01
    contact_residual_analytic_tip_guidance_action_magnitude: float = 0.25
    contact_axial_branch_enabled: bool = False
    contact_axial_branch_hidden_dim: int = 32
    contact_axial_branch_action_scale: float = 2.0


@dataclass
class ForceBenchRunnerCfg(RslRlOnPolicyRunnerCfg):
    forcebench: dict[str, Any] = field(default_factory=dict)


def make_runner_cfg(
    config: Mapping[str, Any],
    *,
    world_size: int = 1,
    max_iterations: int | None = None,
) -> ForceBenchRunnerCfg:
    plan = derive_training_plan(config, world_size=world_size)
    if max_iterations is None:
        max_iterations = plan.max_iterations
    recipe = training_recipe(config)
    init_std = initial_action_std(config)
    residual = dict(config.get("training", {}).get("contact_residual") or {})
    logging = config["logging"]
    resume_checkpoint = config["run"].get("resume_checkpoint")
    if str(logging["mode"]) == "disabled":
        logger: str | dict[str, Any] = {
            "class_name": (
                "envs.rl.mjlab.wandb_logging:"
                "ForceBenchNullLogWriter"
            )
        }
    else:
        logger = {
            "class_name": (
                "envs.rl.mjlab.wandb_logging:"
                "ForceBenchWandbLogWriter"
            ),
            "project_name": WANDB_PROJECT,
            "run_name": str(config["experiment"]["name"]),
            "tags": WANDB_TAGS,
            "global_steps_per_iteration": plan.global_batch_size,
            "num_learning_epochs": plan.num_learning_epochs,
            "product_config": wandb_product_config(config, plan),
            "resume_from": (
                str(run_dir_from_checkpoint(Path(str(resume_checkpoint))))
                if resume_checkpoint
                else None
            ),
        }
    return ForceBenchRunnerCfg(
        seed=int(config["runtime"]["seed"]),
        num_steps_per_env=plan.num_steps_per_env,
        max_iterations=int(max_iterations),
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        save_interval=checkpoint_interval_iterations(config, plan),
        experiment_name=str(config["experiment"]["name"]),
        run_name="",
        logger=logger,
        wandb_project=WANDB_PROJECT,
        wandb_tags=WANDB_TAGS,
        # ForceBench loads the explicit checkpoint in its runner. MJLab's
        # stock regex resolver only searches the run root and cannot resolve
        # the product checkpoints/ layout.
        resume=False,
        load_checkpoint="model_.*.pt",
        clip_actions=1.0,
        upload_model=False,
        actor=(
            ContactResidualModelCfg(
                class_name=(
                    "envs.rl.mjlab.model:ContactGatedResidualRNNModel"
                ),
                hidden_dims=recipe.hidden_dims,
                activation="elu",
                obs_normalization=False,
                rnn_type="lstm",
                rnn_hidden_dim=recipe.rnn_hidden_dim,
                rnn_num_layers=recipe.rnn_num_layers,
                layer_norm_enabled=True,
                output_init_gain=initial_actor_output_gain(config),
                output_init_bias=initial_action_mean(config),
                distribution_cfg={
                    "class_name": "GaussianDistribution",
                    "init_std": init_std,
                    "std_type": "log",
                },
                contact_residual_hidden_dim=int(residual["hidden_dim"]),
                contact_residual_action_scale=tuple(residual["action_scale"]),
                contact_residual_include_axial_force_in_gate=bool(
                    residual.get("include_axial_force_in_gate", False)
                ),
                contact_residual_wrench_tip_offset_m=float(
                    residual.get("wrench_tip_offset_m", 0.0)
                ),
                contact_residual_force_threshold_n=float(
                    residual["lateral_force_threshold_n"]
                ),
                contact_residual_force_width_n=float(
                    residual["lateral_force_width_n"]
                ),
                contact_residual_torque_threshold_nm=float(
                    residual["lateral_torque_threshold_nm"]
                ),
                contact_residual_torque_width_nm=float(
                    residual["lateral_torque_width_nm"]
                ),
                contact_residual_hold_action_threshold=float(
                    residual["hold_action_threshold"]
                ),
                contact_residual_hold_action_width=float(
                    residual["hold_action_width"]
                ),
                contact_residual_axial_hold_action_threshold=float(
                    residual.get("axial_hold_action_threshold", 1.0)
                ),
                contact_residual_axial_hold_action_width=float(
                    residual.get("axial_hold_action_width", 0.10)
                ),
                contact_residual_blocked_downward_action_threshold=float(
                    residual.get("blocked_downward_action_threshold", -0.25)
                ),
                contact_residual_blocked_downward_action_width=float(
                    residual.get("blocked_downward_action_width", 0.10)
                ),
                contact_residual_blocked_vertical_velocity_threshold_m_s=float(
                    residual.get(
                        "blocked_vertical_velocity_threshold_m_s", -0.008
                    )
                ),
                contact_residual_blocked_vertical_velocity_width_m_s=float(
                    residual.get("blocked_vertical_velocity_width_m_s", 0.004)
                ),
                contact_residual_hold_max_relative_z_m=float(
                    residual["hold_max_relative_z_m"]
                ),
                contact_residual_analytic_tip_guidance_enabled=bool(
                    residual.get("analytic_tip_guidance_enabled", False)
                ),
                contact_residual_analytic_tip_guidance_override_planar=bool(
                    residual.get("analytic_tip_guidance_override_planar", False)
                ),
                contact_residual_analytic_tip_guidance_offset_m=float(
                    residual.get("analytic_tip_guidance_offset_m", 0.06)
                ),
                contact_residual_analytic_tip_guidance_threshold_nm=float(
                    residual.get("analytic_tip_guidance_threshold_nm", 0.005)
                ),
                contact_residual_analytic_tip_guidance_width_nm=float(
                    residual.get("analytic_tip_guidance_width_nm", 0.01)
                ),
                contact_residual_analytic_tip_guidance_action_magnitude=float(
                    residual.get("analytic_tip_guidance_action_magnitude", 0.25)
                ),
                contact_axial_branch_enabled=bool(
                    residual.get("axial_branch_enabled", False)
                ),
                contact_axial_branch_hidden_dim=int(
                    residual.get("axial_branch_hidden_dim", 32)
                ),
                contact_axial_branch_action_scale=float(
                    residual.get("axial_branch_action_scale", 2.0)
                ),
            )
            if bool(residual.get("enabled", False))
            else ForceBenchModelCfg(
                class_name="envs.rl.mjlab.model:LayerNormRNNModel",
                hidden_dims=recipe.hidden_dims,
                activation="elu",
                obs_normalization=False,
                rnn_type="lstm",
                rnn_hidden_dim=recipe.rnn_hidden_dim,
                rnn_num_layers=recipe.rnn_num_layers,
                layer_norm_enabled=True,
                output_init_gain=initial_actor_output_gain(config),
                output_init_bias=initial_action_mean(config),
                distribution_cfg={
                    "class_name": "GaussianDistribution",
                    "init_std": init_std,
                    "std_type": "log",
                },
            )
        ),
        critic=ForceBenchModelCfg(
            class_name="envs.rl.mjlab.model:LayerNormRNNModel",
            hidden_dims=recipe.hidden_dims,
            activation="elu",
            obs_normalization=False,
            rnn_type="lstm",
            rnn_hidden_dim=recipe.rnn_hidden_dim,
            rnn_num_layers=recipe.rnn_num_layers,
            layer_norm_enabled=True,
            output_init_gain=1.0,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name="envs.rl.mjlab.algorithm:ForceBenchPPO",
            value_loss_coef=recipe.value_loss_coef,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=recipe.entropy_coef,
            num_learning_epochs=plan.num_learning_epochs,
            num_mini_batches=plan.num_mini_batches,
            learning_rate=initial_learning_rate(
                config, default=recipe.learning_rate
            ),
            schedule=(
                "adaptive"
                if adaptive_learning_rate_enabled(config)
                else "fixed"
            ),
            gamma=0.995,
            lam=0.95,
            desired_kl=recipe.desired_kl,
            max_grad_norm=1.0,
            normalize_advantage_per_mini_batch=False,
            optimizer="adam",
        ),
        forcebench={"config": dict(config), "training_plan": plan.to_dict()},
    )


def register_task(
    config: Mapping[str, Any],
    *,
    world_size: int = 1,
    max_iterations: int | None = None,
) -> str:
    if TASK_ID in list_tasks():
        return TASK_ID
    plan = derive_training_plan(config, world_size=world_size)
    num_envs = plan.num_envs_per_gpu
    seed = int(config["runtime"]["seed"])
    contract = task_config(config, runtime_context=True)
    env_cfg = make_single_arm_insert_env_cfg(contract, num_envs=num_envs, seed=seed)
    play_cfg = make_single_arm_insert_env_cfg(contract, num_envs=1, seed=seed)
    from envs.rl.mjlab.runner import ForceBenchOnPolicyRunner

    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=env_cfg,
        play_env_cfg=play_cfg,
        rl_cfg=make_runner_cfg(
            config,
            world_size=world_size,
            max_iterations=max_iterations,
        ),
        runner_cls=ForceBenchOnPolicyRunner,
    )
    return TASK_ID


def run_registered_training(
    config: Mapping[str, Any],
    task_id: str,
    train_config: Any,
    log_dir: Any,
    max_iterations: int,
    world_size: int,
) -> None:
    """Populate the process-local registry before MJLab's stock worker runs."""
    register_task(
        config,
        world_size=world_size,
        max_iterations=max_iterations,
    )
    # MJLab's current stock worker hard-codes ManagerBasedRlEnv and its task
    # registry has no environment-class hook.  Keep the stock worker for
    # launch, logging, resume, and RSL-RL integration, but install our strict
    # subclass inside this isolated worker so terminal pre-reset observations
    # and ForceBench metrics survive auto-reset.
    import mjlab.scripts.train as mjlab_train

    from envs.rl.mjlab.env import ForceBenchManagerBasedRlEnv

    original_env_cls = mjlab_train.ManagerBasedRlEnv
    mjlab_train.ManagerBasedRlEnv = ForceBenchManagerBasedRlEnv
    try:
        mjlab_train.run_train(task_id, train_config, log_dir)
    finally:
        mjlab_train.ManagerBasedRlEnv = original_env_cls
