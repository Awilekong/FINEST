import argparse
from pathlib import Path

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def load_yaml(path: Path) -> dict:
    with path.open("r",encoding="utf-8") as file:
        return yaml.safe_load(file)


def wall_pivot_environment_config(config: dict) -> dict:
    environment = config.get("environment")
    if isinstance(environment, dict):
        wall_pivot = environment.get("wall_pivot")
        if isinstance(wall_pivot, dict):
            return dict(wall_pivot)
    return dict(config)


def wall_pivot_train_config(config: dict) -> dict:
    if "output_dir" in config:
        return dict(config)
    training = dict(config["training"])
    algorithm = dict(config["algorithm"])
    policy = dict(config["policy"])
    normalization = dict(config["normalization"])
    checkpoint = dict(config["checkpoint"])
    run = dict(config["run"])
    return {
        "total_timesteps": int(training["total_timesteps"]),
        "n_envs": int(training["num_envs"]),
        "n_steps": int(algorithm["n_steps"]),
        "batch_size": int(algorithm["batch_size"]),
        "n_epochs": int(algorithm["n_epochs"]),
        "learning_rate": float(algorithm["learning_rate"]),
        "gamma": float(algorithm["gamma"]),
        "gae_lambda": float(algorithm["gae_lambda"]),
        "clip_range": float(algorithm["clip_range"]),
        "ent_coef": float(algorithm["ent_coef"]),
        "vf_coef": float(algorithm["vf_coef"]),
        "max_grad_norm": float(algorithm["max_grad_norm"]),
        "policy_hidden_sizes": list(policy["actor_layers"]),
        "normalize_observations": bool(normalization["norm_obs"]),
        "normalize_rewards": bool(normalization["norm_reward"]),
        "checkpoint_freq": int(checkpoint["every_timesteps"]),
        "progress_bar": bool(training["progress_bar"]),
        "output_dir": str(run["dir"]),
        "device": str(training["device"]),
        "seed": int(training["seed"]),
    }


def make_env(environment_config: dict):
    def factory():
        return Monitor(PandaWallPivotRLEnv(render_mode="rgb_array",**environment_config))
    return factory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-config",type=Path,default=Path("config/wall_pivot/V1/e53a/environment.yaml"))
    parser.add_argument("--train-config",type=Path,default=Path("config/wall_pivot/V1/e53a/train.yaml"))
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--init-from",type=Path)
    parser.add_argument("--reset-reward-normalization",action="store_true")
    args = parser.parse_args()
    if args.resume and args.init_from is not None:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.reset_reward_normalization and args.init_from is None:
        parser.error("--reset-reward-normalization requires --init-from")
    environment_config = wall_pivot_environment_config(load_yaml(args.environment_config))
    train_config = wall_pivot_train_config(load_yaml(args.train_config))
    if "seed" in train_config:
        environment_config.setdefault("seed", int(train_config["seed"]))
    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True,exist_ok=True)
    env_factories = [make_env({**environment_config,"seed":environment_config["seed"] + index}) for index in range(train_config["n_envs"])]
    env = DummyVecEnv(env_factories) if train_config["n_envs"] == 1 else SubprocVecEnv(env_factories,start_method="forkserver")
    if args.resume or args.init_from is not None:
        source_dir = output_dir if args.resume else args.init_from
        env = VecNormalize.load(source_dir / "vecnormalize.pkl",env)
        env.training = True
        env.norm_reward = train_config["normalize_rewards"]
        if args.reset_reward_normalization:
            env.ret_rms = RunningMeanStd(shape=())
            env.returns.fill(0.0)
        model = PPO.load(source_dir / "model.zip",env=env,device=train_config["device"])
        if args.init_from is not None:
            model.learning_rate = train_config["learning_rate"]
            model.lr_schedule = get_schedule_fn(train_config["learning_rate"])
            model.ent_coef = train_config["ent_coef"]
    else:
        env = VecNormalize(env,norm_obs=train_config["normalize_observations"],norm_reward=train_config["normalize_rewards"],clip_obs=10.0)
        model = PPO("MlpPolicy",env,learning_rate=train_config["learning_rate"],n_steps=train_config["n_steps"],batch_size=train_config["batch_size"],n_epochs=train_config["n_epochs"],gamma=train_config["gamma"],gae_lambda=train_config["gae_lambda"],clip_range=train_config["clip_range"],ent_coef=train_config["ent_coef"],vf_coef=train_config["vf_coef"],max_grad_norm=train_config["max_grad_norm"],policy_kwargs={"net_arch":train_config["policy_hidden_sizes"]},verbose=1,device=train_config["device"],seed=environment_config["seed"])
    if args.dry_run:
        observation = env.reset()
        action,_ = model.predict(observation,deterministic=False)
        env.step(action)
        print(f"dry_run_ok observation_shape={observation.shape} action_shape={action.shape}")
        env.close()
        return
    checkpoint_callback = CheckpointCallback(save_freq=max(1,train_config["checkpoint_freq"] // train_config["n_envs"]),save_path=output_dir / "checkpoints",name_prefix="wall_pivot_ppo",save_vecnormalize=True)
    remaining_timesteps = train_config["total_timesteps"] - model.num_timesteps if args.resume else train_config["total_timesteps"]
    if remaining_timesteps <= 0:
        print(f"training_already_complete current_timesteps={model.num_timesteps} target_timesteps={train_config['total_timesteps']}")
        env.close()
        return
    print(f"training_start current_timesteps={model.num_timesteps} target_timesteps={train_config['total_timesteps']} remaining_timesteps={remaining_timesteps}")
    try:
        model.learn(total_timesteps=remaining_timesteps,callback=checkpoint_callback,progress_bar=train_config["progress_bar"],reset_num_timesteps=not args.resume)
        model.save(output_dir / "model")
        env.save(output_dir / "vecnormalize.pkl")
    finally:
        env.close()


if __name__ == "__main__":
    main()
