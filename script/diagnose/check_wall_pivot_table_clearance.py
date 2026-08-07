import argparse
from pathlib import Path

import numpy as np
import yaml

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


def robot_body_ids(env: PandaWallPivotRLEnv) -> set[int]:
    base_id = env.model.body("base").id
    result = set()
    for body_id in range(env.model.nbody):
        ancestor = body_id
        while ancestor:
            if ancestor == base_id:
                result.add(body_id)
                break
            ancestor = int(env.model.body_parentid[ancestor])
    return result


def table_collisions(env: PandaWallPivotRLEnv, body_ids: set[int]) -> list[str]:
    collisions = []
    for contact_id in range(env.data.ncon):
        contact = env.data.contact[contact_id]
        if contact.geom1 == env._table_geom_id:
            other_geom = contact.geom2
        elif contact.geom2 == env._table_geom_id:
            other_geom = contact.geom1
        else:
            continue
        if int(env.model.geom_bodyid[other_geom]) in body_ids:
            collisions.append(env.model.geom(other_geom).name or f"geom_{other_geom}")
    return collisions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment-config",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=140)
    args = parser.parse_args()
    config = wall_pivot_environment_config(load_yaml(args.environment_config))
    env = PandaWallPivotRLEnv(**config)
    body_ids = robot_body_ids(env)
    cases = [("planar_forward",np.array([1.0,0.0],dtype=np.float32)),("planar_backward",np.array([-1.0,0.0],dtype=np.float32)),("planar_up",np.array([0.0,1.0],dtype=np.float32)),("planar_down",np.array([0.0,-1.0],dtype=np.float32)),("planar_forward_up",np.array([1.0,1.0],dtype=np.float32)),("planar_forward_down",np.array([1.0,-1.0],dtype=np.float32)),("planar_backward_down",np.array([-1.0,-1.0],dtype=np.float32))] if env.action_space.shape == (2,) else [("pitch_positive",np.array([0.0,0.0,0.0,0.0,1.0,0.0],dtype=np.float32)),("pitch_negative",np.array([0.0,0.0,0.0,0.0,-1.0,0.0],dtype=np.float32)),("pitch_positive_down",np.array([0.0,0.0,-0.5,0.0,1.0,0.0],dtype=np.float32)),("pitch_negative_down",np.array([0.0,0.0,-0.5,0.0,-1.0,0.0],dtype=np.float32))]
    failures = []
    try:
        for name,action in cases:
            env.reset(seed=0)
            minimum_robot_z = np.inf
            collided_geoms = set()
            for _ in range(args.steps):
                env.step(action)
                robot_geom_ids = np.flatnonzero(np.isin(env.model.geom_bodyid,list(body_ids)))
                minimum_robot_z = min(minimum_robot_z,float(np.min(env.data.geom_xpos[robot_geom_ids,2])))
                collided_geoms.update(table_collisions(env,body_ids))
            print(f"case={name} min_robot_geom_center_z={minimum_robot_z:.4f} table_collisions={sorted(collided_geoms)}")
            if collided_geoms:
                failures.append((name,sorted(collided_geoms)))
    finally:
        env.close()
    if failures:
        raise RuntimeError(f"robot-table collision check failed: {failures}")
    print("table_clearance_check_ok")


if __name__ == "__main__":
    main()
