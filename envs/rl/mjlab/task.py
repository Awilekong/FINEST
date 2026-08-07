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
    derive_training_plan,
    task_config,
    training_recipe,
    wandb_product_config,
)
from envs.rl.mjlab import wall_pivot_config
from envs.rl.mjlab.env import (
    make_single_arm_insert_env_cfg,
    make_wall_pivot_env_cfg,
)
from envs.rl.mjlab.layout import run_dir_from_checkpoint


@dataclass
class ForceBenchModelCfg(RslRlModelCfg):
    layer_norm_enabled: bool = True
    output_init_gain: float = 1.0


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
        project = (
            wall_pivot_config.WANDB_PROJECT
            if str(config["environment"].get("task_id")) == "wall_pivot"
            else WANDB_PROJECT
        )
        tags = (
            wall_pivot_config.WANDB_TAGS
            if str(config["environment"].get("task_id")) == "wall_pivot"
            else WANDB_TAGS
        )
        logger = {
            "class_name": (
                "envs.rl.mjlab.wandb_logging:"
                "ForceBenchWandbLogWriter"
            ),
            "project_name": project,
            "run_name": str(config["experiment"]["name"]),
            "tags": tags,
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
        save_interval=4,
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
        actor=ForceBenchModelCfg(
            class_name="envs.rl.mjlab.model:LayerNormRNNModel",
            hidden_dims=recipe.hidden_dims,
            activation="elu",
            obs_normalization=False,
            rnn_type="lstm",
            rnn_hidden_dim=recipe.rnn_hidden_dim,
            rnn_num_layers=recipe.rnn_num_layers,
            layer_norm_enabled=True,
            output_init_gain=0.01,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "log",
            },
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
            learning_rate=recipe.learning_rate,
            schedule="adaptive",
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
    task_id = (
        wall_pivot_config.TASK_ID
        if str(config["environment"].get("task_id")) == "wall_pivot"
        else TASK_ID
    )
    if task_id in list_tasks():
        return task_id
    plan = derive_training_plan(config, world_size=world_size)
    num_envs = plan.num_envs_per_gpu
    seed = int(config["runtime"]["seed"])
    contract = task_config(config)
    if str(config["environment"].get("task_id")) == "wall_pivot":
        env_cfg = make_wall_pivot_env_cfg(contract, num_envs=num_envs, seed=seed)
        play_cfg = make_wall_pivot_env_cfg(contract, num_envs=1, seed=seed)
    else:
        env_cfg = make_single_arm_insert_env_cfg(contract, num_envs=num_envs, seed=seed)
        play_cfg = make_single_arm_insert_env_cfg(contract, num_envs=1, seed=seed)
    from envs.rl.mjlab.runner import ForceBenchOnPolicyRunner

    register_mjlab_task(
        task_id=task_id,
        env_cfg=env_cfg,
        play_env_cfg=play_cfg,
        rl_cfg=make_runner_cfg(
            config,
            world_size=world_size,
            max_iterations=max_iterations,
        ),
        runner_cls=ForceBenchOnPolicyRunner,
    )
    return task_id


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
