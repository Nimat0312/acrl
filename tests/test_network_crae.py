import gym
import numpy as np
import torch as th

from acrl.network import ClusterRoutedActionExperts, ContextAwareEncoder
from acrl.policy import ACRLPolicy


def _dummy_obs(batch=3):
    obs_space = gym.spaces.Dict(
        {
            "hard_maps": gym.spaces.Box(0, 1, shape=(2, 32, 32), dtype=np.float32),
            "soft_maps": gym.spaces.Box(0, 1, shape=(2, 2, 32, 32), dtype=np.float32),
            "current_u": gym.spaces.Box(-10, 10, shape=(2, 32, 32), dtype=np.float32),
            "current_v": gym.spaces.Box(-10, 10, shape=(2, 32, 32), dtype=np.float32),
        }
    )
    rng = np.random.default_rng(0)
    obs = {k: th.from_numpy(rng.random((batch,) + s.shape).astype(np.float32)) for k, s in obs_space.spaces.items()}
    return obs_space, obs


def test_context_aware_encoder_shape_and_stochastic_kernel():
    obs_space, obs = _dummy_obs(batch=2)
    ext = ContextAwareEncoder(obs_space, features_dim=64)
    ext.train()
    out1 = ext(obs)
    out2 = ext(obs)
    assert out1.shape == (2, 64)
    assert not th.allclose(out1, out2)  # K_rand = beta * eps active during training

    ext.eval()
    with th.no_grad():
        e1, e2 = ext(obs), ext(obs)
    assert th.allclose(e1, e2)  # K_rand disabled in eval mode


def test_crae_top2_routing_matches_nearest_centroids():
    th.manual_seed(0)
    crae = ClusterRoutedActionExperts(features_dim=8, num_experts=4, top_k=2, expert_hidden_dim=16, expert_out_dim=6)
    rng = np.random.default_rng(1)
    # 4 well-separated orthogonal clusters in 8D so PCA whitening preserves identity.
    means = np.zeros((4, 8))
    means[0, 0], means[1, 1], means[2, 2], means[3, 3] = 10.0, 10.0, -10.0, -10.0
    data = np.concatenate([rng.normal(loc=means[i], scale=0.1, size=(40, 8)) for i in range(4)], axis=0)
    crae.fit_router(data, seed=0)
    assert bool(crae.router_fitted.item())

    centers_orig = data.reshape(4, 40, 8).mean(axis=1)
    feats = th.from_numpy(centers_orig.astype(np.float32))
    with th.no_grad():
        logits = crae.routing_logits(feats)
        nearest = logits.argmax(dim=-1)
        # K-means label order is arbitrary; the 4 clusters must map to 4 distinct experts.
        assert len(set(nearest.tolist())) == 4
        h = crae(feats)
        assert h.shape == (4, 6)
        assert crae.last_topk_indices.shape == (4, 2)
        assert not th.any(crae.last_topk_indices[:, 0] == crae.last_topk_indices[:, 1])


def test_sac_policy_forward_backward_with_crae():
    obs_space, obs = _dummy_obs(batch=4)
    act_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    policy = ACRLPolicy(obs_space, act_space, lambda _: 2e-5, features_extractor_kwargs={"features_dim": 32})
    actions, log_prob = policy.actor.action_log_prob(obs)
    assert actions.shape == (4, 2)
    assert log_prob.shape in [(4,), (4, 1)]
    loss = (actions ** 2).mean() - 0.1 * log_prob.mean()
    loss.backward()
    grads = [p.grad for p in policy.actor.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_actor_constructor_roundtrip_has_no_dead_heads():
    obs_space, _ = _dummy_obs(batch=2)
    act_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    policy = ACRLPolicy(obs_space, act_space, lambda _: 2e-5, features_extractor_kwargs={"features_dim": 32})
    actor = policy.actor
    assert not hasattr(actor, "mu") and not hasattr(actor, "log_std")
    rebuilt = type(actor)(**actor._get_constructor_parameters())
    assert rebuilt.action_head.out_features == 4
