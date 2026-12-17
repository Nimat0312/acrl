import numpy as np
import pytest

from acrl.env import CCPPEnv, baseline_power, power_cost
from acrl.generator import CCPPInstance


def _make_instance(size=64):
    ws = np.ones((size, size), dtype=bool)
    ws[:2] = ws[-2:] = False
    ws[:, :2] = ws[:, -2:] = False
    flow = np.zeros((8, size, size, 2), dtype=np.float32)
    return CCPPInstance(ws, flow, 1.0, 0.0, 1.0, 0.0, 20, 20, 0.0)


def test_baseline_power_matches_zero_current():
    """Fixes the legacy bug where baseline energy included current magnitude."""
    for vel in [0.0, 2.5, 6.93]:
        e_base = baseline_power(vel, 0.5303, -4.4497, 18.4836)
        e_zero_cur = power_cost(vel, 0.7, np.zeros(2), 0.5303, -4.4497, 18.4836)
        assert e_base == pytest.approx(e_zero_cur)


def test_favorable_current_reduces_cost():
    # Heading 0 points along +row, so [u, v] = [0, +2] is a tailwind.
    e_tail = power_cost(4.0, 0.0, np.array([0.0, 2.0]), 0.5303, -4.4497, 18.4836)
    e_head = power_cost(4.0, 0.0, np.array([0.0, -2.0]), 0.5303, -4.4497, 18.4836)
    assert e_tail < e_head


def test_reward_decomposition_and_path_memory_decay():
    inst = _make_instance()
    gamma = 0.95
    env = CCPPEnv([inst], lambda_eff=3.0, path_memory_decay=gamma, constant_lin_vel=True, seed=0)
    obs = env.reset()
    assert obs["hard_maps"].shape == (2, 32, 32)
    assert obs["soft_maps"].shape == (2, 2, 32, 32)
    y_after_reset = env.path_memory.copy()

    _, reward, done, info = env.step(np.array([0.2], dtype=np.float32))
    assert not done
    expected = info["r_cov"] + 3.0 * info["r_eff"]
    assert reward == pytest.approx(expected)
    assert info["r_const"] == -0.1
    assert set(["r_area", "r_tv_global", "r_tv_inc", "r_coll", "r_const"]).issubset(info)
    # Wherever the agent did not revisit at step 1, Y_1 = Gamma * Y_0 exactly (Eq. 24).
    old_disc = env._rasterize_disc(np.array([20.0, 20.0]))
    not_revisited = (old_disc == 0) & (y_after_reset > 0)
    if not_revisited.any():
        assert np.allclose(env.path_memory[not_revisited], gamma * y_after_reset[not_revisited], atol=1e-6)
    assert env.path_memory.max() <= gamma * y_after_reset.max() + 1.0 + 1e-6


def test_stagnation_terminates_after_max_non_new_steps():
    inst = _make_instance()
    # Start right next to the left wall and drive straight into it (heading -pi/2 points along -col).
    inst.start_row, inst.start_col, inst.start_heading = 20, 5, -np.pi / 2
    env = CCPPEnv([inst], max_non_new_steps=5, obstacle_dilation=1, constant_lin_vel=True, seed=0)
    env.reset()
    done = False
    steps = 0
    while not done:
        _, _, done, info = env.step(np.array([0.0], dtype=np.float32))
        steps += 1
        assert steps < 20
    assert steps == 5
    assert info["r_coll"] == -10.0


def test_agent_can_rotate_away_from_wall_after_collision():
    """Heading must update even when position is blocked, so the agent can escape walls."""
    inst = _make_instance()
    inst.start_row, inst.start_col, inst.start_heading = 20, 5, np.pi
    env = CCPPEnv([inst], obstacle_dilation=1, constant_lin_vel=True, seed=0)
    env.reset()
    # Push into the left wall for 10 steps while steering hard left (turns heading toward +row).
    for _ in range(10):
        env.step(np.array([-1.0], dtype=np.float32))
    assert env.heading > np.pi + 1.0  # rotated despite blocked position
    # Now move straight forward: should leave the wall and stop colliding.
    coll_before = env.num_collisions
    env.step(np.array([0.0], dtype=np.float32))
    assert env.num_collisions == coll_before
