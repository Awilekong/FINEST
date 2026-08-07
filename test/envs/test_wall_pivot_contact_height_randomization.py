import numpy as np

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def test_initial_contact_height_randomization_is_safe_and_seeded():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,initial_height_offset_range=(0.02,0.05))
    offsets = []
    try:
        for seed in range(4):
            env.reset(seed=seed)
            box_z = env.data.xpos[env.model.body("pivot_box").id,2]
            offsets.append(float(env._initial_target_pos[2] - box_z))
            assert np.isclose(np.rad2deg(env._box_vertical_angle()),90.0,atol=0.1)
            assert 0.02 <= offsets[-1] <= 0.05
    finally:
        env.close()
    assert np.ptp(offsets) > 0.005


if __name__ == "__main__":
    test_initial_contact_height_randomization_is_safe_and_seeded()
