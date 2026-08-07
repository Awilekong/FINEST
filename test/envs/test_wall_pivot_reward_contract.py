import numpy as np

from envs.tasks.wall_pivot import PandaWallPivotRLEnv


def test_terminal_reward_contract():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,reach_reward_weight=0.0,progress_linear_weight=0.0,progress_quadratic_weight=0.0,success_reward=100.0)
    try:
        env.reset(seed=0)
        env._compute_reward()
        assert np.isclose(env._last_reward_info["reward_progress"],0.0)
        assert np.isclose(env._last_reward_info["reward_reach"],0.0)
        assert env._reach_reward_weight == 0.0
        assert env._success_reward == 100.0
        assert env._progress_linear_weight == 0.0
    finally:
        env.close()


def test_discounted_progress_does_not_reward_stationary_tilt():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,reach_reward_weight=0.0,progress_discount_factor=0.99,progress_linear_weight=0.0,progress_quadratic_weight=0.0)
    try:
        env.reset(seed=0)
        env._set_box_angle(np.deg2rad(80.0))
        env._previous_theta = env._box_vertical_angle()
        env._compute_reward()
        expected = 20.0 * (0.99 - 1.0) * (np.pi / 2 - env._previous_theta)
        assert np.isclose(env._last_reward_info["reward_delta_theta"],expected)
        assert env._last_reward_info["reward_delta_theta"] < 0.0
    finally:
        env.close()


def test_contact_edge_penalty_is_bounded():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,contact_edge_margin=0.008,contact_edge_penalty_weight=0.1)
    try:
        env._finger_box_edge_metrics = lambda: (0.004,0.004,1.0)
        env._compute_reward()
        assert np.isclose(env._last_reward_info["reward_contact_edge"],-0.05)
        env._finger_box_edge_metrics = lambda: (None,None,0.0)
        env._compute_reward()
        assert np.isclose(env._last_reward_info["reward_contact_edge"],0.0)
    finally:
        env.close()


def test_contact_direction_reward_is_bounded_and_signed():
    env = PandaWallPivotRLEnv(render_mode="rgb_array",planar_action=True,contact_direction_reward_weight=0.2,contact_direction_penalty_weight=0.1)
    try:
        env._finger_box_pivot_force_direction_metrics = lambda: (0.5,0.2,2.0)
        env._compute_reward()
        assert np.isclose(env._last_reward_info["reward_contact_direction"],0.1)
        env._finger_box_pivot_force_direction_metrics = lambda: (-0.5,-0.2,2.0)
        env._compute_reward()
        assert np.isclose(env._last_reward_info["reward_contact_direction"],-0.05)
    finally:
        env.close()


if __name__ == "__main__":
    test_terminal_reward_contract()
    test_discounted_progress_does_not_reward_stationary_tilt()
    test_contact_edge_penalty_is_bounded()
    test_contact_direction_reward_is_bounded_and_signed()
