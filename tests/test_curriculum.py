import numpy as np
from stable_baselines3 import SAC

from acrl.curriculum import CurriculumConfig, ValidationGatedCurriculumCallback
from acrl.env import CCPPEnv
from acrl.generator import CCPPInstanceGenerator, stage_band
from acrl.network import ContextAwareEncoder
from acrl.policy import ACRLPolicy


def test_stage_bands_cover_unit_diagonal_squares():
    assert stage_band(0) == ((0.0, 1.0), (0.0, 1.0))
    assert stage_band(7) == ((7.0, 8.0), (7.0, 8.0))


def test_ema_relative_improvement_and_buffer_retention(tmp_path):
    rng = np.random.default_rng(0)
    small_gen = CCPPInstanceGenerator(size=48, h_omega=6, calibrate_samples=10)
    env_kwargs = dict(input_size=32, num_maps=2, max_episode_steps=30)

    class Pool:
        def __init__(self, inst):
            self.instances = [inst]

    pool0 = Pool(small_gen.sample((0, 8), (0, 8), rng))
    pool1 = Pool(small_gen.sample((0, 8), (0, 8), rng))
    env = CCPPEnv(pool0.instances, **env_kwargs)

    cfg = CurriculumConfig(n_stages=2, eval_freq=10, n_eval_episodes=1, ema_decay=0.5, delta=0.05, min_stage_steps=0, router_fit_samples=32)
    cb = ValidationGatedCurriculumCallback([pool0, pool1], [pool0, pool1], env_kwargs, cfg, log_dir=tmp_path, verbose=0)
    model = SAC(
        policy=ACRLPolicy,
        env=env,
        learning_starts=0,
        buffer_size=1000,
        batch_size=4,
        policy_kwargs={"features_extractor_class": ContextAwareEncoder, "features_extractor_kwargs": {"features_dim": 16}},
        verbose=0,
    )
    cb.model = model
    cb._on_training_start()
    cb._evaluate_current_stage = lambda: -100.0  # Deterministic plateau -> saturation at 2nd check.
    buf_id = id(model.replay_buffer)
    model.learn(30, callback=cb)
    assert id(model.replay_buffer) == buf_id  # Single FIFO replay buffer never reset.
    assert len(cb.history) >= 2
    # After saturation at stage 1, curriculum advances to stage 2 and switches pool.
    assert any(h["advanced"] for h in cb.history)
    assert model.replay_buffer.size() > 0


def test_non_regression_guard(tmp_path):
    rng = np.random.default_rng(1)
    small_gen = CCPPInstanceGenerator(size=48, h_omega=6, calibrate_samples=8)

    class Pool:
        def __init__(self, inst):
            self.instances = [inst]

    pool = Pool(small_gen.sample((0, 8), (0, 8), rng))
    env_kwargs = dict(input_size=32, num_maps=2, max_episode_steps=10)
    cfg = CurriculumConfig(n_stages=2, eval_freq=5, n_eval_episodes=1, ema_decay=0.5, delta=0.05, min_stage_steps=0)
    cb = ValidationGatedCurriculumCallback([pool, pool], [pool, pool], env_kwargs, cfg, log_dir=tmp_path, verbose=0)
    model = SAC(
        policy=ACRLPolicy,
        env=CCPPEnv(pool.instances, **env_kwargs),
        learning_starts=0,
        buffer_size=100,
        batch_size=4,
        policy_kwargs={"features_extractor_class": ContextAwareEncoder, "features_extractor_kwargs": {"features_dim": 16}},
        verbose=0,
    )
    from stable_baselines3.common.logger import configure

    cb.model = model
    cb.training_env = model.get_env()
    cb.logger = configure(str(tmp_path), [])
    cb._on_training_start()
    model.learn(40)  # Populate replay buffer so recent-tail feature sampling is exercised.
    recent_feats = cb._sample_replay_features(16)
    assert recent_feats.shape == (16, 16)
    cb.ema_return = -100.0
    # Force a degrading validation return (-200 -> EMA -150 -> eta = -0.5 < 0).
    cb._evaluate_current_stage = lambda: -200.0
    cb.last_eval_step = -5
    cb._on_step()
    assert cb.stage == 0 and not cb.history[-1]["advanced"]
    # Now plateau at -100: EMA converges back until relative improvement eta falls below 0.05.
    cb._evaluate_current_stage = lambda: -100.0
    for _ in range(6):
        cb.last_eval_step = -5
        cb._on_step()
    assert cb.stage == 1 and any(h["advanced"] for h in cb.history)
