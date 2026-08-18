"""Initial-state restoration for InsertJoco peg insertion replays."""

import mujoco
import numpy as np


def _split_state_by_proprio(state_vec, proprio_keys, ref_state):
    parts = {}
    offset = 0
    for key in proprio_keys:
        size = max(1, np.asarray(ref_state[key]).ravel().size)
        parts[key] = np.asarray(state_vec[offset : offset + size], dtype=np.float64)
        offset += size
    return parts


def _apply_delta_h(raw_env, delta_h):
    raw_env.delta_h = np.float64(delta_h)
    raw_env._model.body_pos[raw_env._table_body_id, 2] = (
        raw_env._table_z + raw_env.delta_h
    )
    for gid in raw_env._table_leg_geom_ids:
        raw_env._model.geom_size[gid, 1] = (
            raw_env._table_leg_half_len0[gid] + raw_env.delta_h
        )


def _restore_assembly(raw_env, parts):
    _apply_delta_h(raw_env, float(parts["table_delta_height"][0]))

    socket = np.asarray(parts["socket_ori_pose"], dtype=np.float64)
    raw_env._set_socket_pose(socket[:3], socket[3:7])
    raw_env._socket_ori_pose = socket.copy()

    peg = np.asarray(parts["peg_ori_pose"], dtype=np.float64)
    raw_env._set_free_joint_pose(
        raw_env._peg_qpos_adr,
        raw_env._peg_qvel_adr,
        peg[:3],
        peg[3:7],
    )
    raw_env._peg_ori_pose = peg.copy()


_STATE_RESTORERS = {
    "bimanual_assembly": _restore_assembly,
}


def has_restorer(task_id):
    return task_id in _STATE_RESTORERS


def restore_initial_state(env, task_id, state_vec):
    raw_env = env.unwrapped
    ref_state = raw_env._compute_observation()["state"]
    proprio_keys = getattr(env, "proprio_keys", None)
    if proprio_keys is None:
        raise ValueError(
            f"task_id={task_id!r} does not expose replayable named proprioception"
        )
    parts = _split_state_by_proprio(state_vec, proprio_keys, ref_state)
    _STATE_RESTORERS[task_id](raw_env, parts)
    mujoco.mj_forward(raw_env._model, raw_env._data)
    return env.observation(raw_env._compute_observation())
