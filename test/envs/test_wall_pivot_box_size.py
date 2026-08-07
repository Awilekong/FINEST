import numpy as np
import mujoco

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def test_contact_geometry_uses_runtime_box_size():
    box_half_size = np.array([0.06,0.04,0.11],dtype=np.float64)
    env = PandaWallPivotRLEnv(render_mode="rgb_array",box_half_size=box_half_size)
    try:
        box_id = env.model.body("pivot_box").id
        box_pos = env.data.xpos[box_id]
        box_rot = env.data.xmat[box_id].reshape(3,3)
        ee_pos = env.data.site_xpos[env._site_id]
        ee_local = box_rot.T @ (ee_pos - box_pos)
        robot_direction = np.array([-1.0,0.0,0.0],dtype=np.float64)
        face_scores = box_rot.T @ robot_direction
        face_axis = int(np.argmax(np.abs(face_scores)))
        face_sign = 1.0 if face_scores[face_axis] >= 0.0 else -1.0
        face_local = np.clip(ee_local,-box_half_size,box_half_size)
        face_local[face_axis] = face_sign * box_half_size[face_axis]
        expected_distance = np.linalg.norm(ee_pos - (box_pos + box_rot @ face_local))
        actual_distance,_ = env._robot_facing_box_face()
        np.testing.assert_allclose(actual_distance,expected_distance,atol=1.0e-9)
        np.testing.assert_allclose(env.model.geom_size[env._box_geom_id],box_half_size,atol=1.0e-12)
    finally:
        env.close()


def test_vertical_angle_is_axis_direction_invariant():
    env = PandaWallPivotRLEnv(render_mode="rgb_array")
    try:
        box_body_id = env.model.body("pivot_box").id
        box_joint_id = env.model.body_jntadr[box_body_id]
        box_qpos_adr = env.model.jnt_qposadr[box_joint_id]
        for quaternion,expected_deg in [([np.sqrt(0.5),0.0,np.sqrt(0.5),0.0],90.0),([1.0,0.0,0.0,0.0],0.0),([0.0,0.0,1.0,0.0],0.0)]:
            env.data.qpos[box_qpos_adr + 3:box_qpos_adr + 7] = quaternion
            mujoco.mj_forward(env.model,env.data)
            np.testing.assert_allclose(np.rad2deg(env._box_vertical_angle()),expected_deg,atol=1.0e-6)
    finally:
        env.close()
