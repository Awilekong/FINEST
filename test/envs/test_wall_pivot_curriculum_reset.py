import numpy as np

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def test_curriculum_reset_places_box_at_requested_angle():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,include_object_state=True,box_half_size=(0.06,0.04,0.11),initial_box_angle_range_deg=(45.0,45.0),curriculum_reset_probability=1.0,initial_distance_range=(0.098,0.108),initial_height_offset_range=(0.02,0.05),lock_gripper=True)
    try:
        observation,_ = env.reset(seed=0)
        assert observation.shape == (40,)
        assert np.isclose(np.rad2deg(env._box_vertical_angle()),45.0,atol=1.0)
        table_contact,wall_contact = env._pivot_contacts()
        assert table_contact
        assert wall_contact
    finally:
        env.close()


def test_curriculum_reset_supports_box_pose_randomization():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,include_object_state=True,box_half_size=(0.06,0.04,0.11),initial_box_angle_range_deg=(89.0,89.0),initial_box_yaw_range_deg=(5.0,5.0),initial_box_lateral_offset_range=(0.01,0.01),curriculum_reset_probability=1.0,initial_distance_range=(0.12,0.12),initial_height_offset_range=(0.06,0.06),lock_gripper=True)
    env_no_yaw = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,include_object_state=True,box_half_size=(0.06,0.04,0.11),initial_box_angle_range_deg=(89.0,89.0),initial_box_yaw_range_deg=(0.0,0.0),curriculum_reset_probability=1.0,initial_distance_range=(0.12,0.12),initial_height_offset_range=(0.06,0.06),lock_gripper=True)
    try:
        env.reset(seed=0)
        env_no_yaw.reset(seed=0)
        assert np.isclose(np.rad2deg(env._box_vertical_angle()),89.0,atol=1.0)
        table_contact,wall_contact = env._pivot_contacts()
        assert table_contact
        assert wall_contact
        box_id = env.model.body("pivot_box").id
        no_yaw_box_id = env_no_yaw.model.body("pivot_box").id
        assert np.isclose(env.data.xpos[box_id,1],0.01,atol=0.002)
        assert np.linalg.norm(env.data.xmat[box_id] - env_no_yaw.data.xmat[no_yaw_box_id]) > 0.05
    finally:
        env.close()
        env_no_yaw.close()


if __name__ == "__main__":
    test_curriculum_reset_places_box_at_requested_angle()
    test_curriculum_reset_supports_box_pose_randomization()
