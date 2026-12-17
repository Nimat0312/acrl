"""Context-aware policy components: PAR, EAFE, and CRAE (Section 4.3)."""

from __future__ import annotations

from typing import Dict, Optional

import gym
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


def numpy_kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 30) -> np.ndarray:
    """Small dependency-free K-means++ implementation for non-parametric CRAE centers."""
    n = X.shape[0]
    if n == 0:
        raise ValueError("Cannot fit K-means on an empty feature array.")
    k = min(k, n)
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, n))
    centers[0] = X[first]
    closest_sq = np.sum((X - centers[0]) ** 2, axis=1)
    for j in range(1, k):
        total = float(closest_sq.sum())
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=closest_sq / total))
        centers[j] = X[idx]
        dist_sq = np.sum((X - centers[j]) ** 2, axis=1)
        closest_sq = np.minimum(closest_sq, dist_sq)

    min_dist_sq = np.min(np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=-1), axis=1)
    for _ in range(n_iter):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)
        min_dist_sq = dists[np.arange(n), labels]
        new_centers = centers.copy()
        for j in range(k):
            mask = labels == j
            if mask.any():
                new_centers[j] = X[mask].mean(axis=0)
            else:
                # Reseed dead clusters with the point farthest from its assigned center.
                new_centers[j] = X[int(np.argmax(min_dist_sq))]
        if np.allclose(new_centers, centers, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers
    return centers


class ContextAwareEncoder(BaseFeaturesExtractor):
    """Path-Aware Representation (PAR) + Environment-Aware Feature Extraction (EAFE).

    Per scale z:
      - PAR group: Concat(X_Hard,z, X_Soft,z) = [obstacles, coverage, path_memory].
      - EAFE kernel: K_dyn,z = f_ker(AvgPool(sigma(Conv2(sigma(Conv1(Omega_z))))))
        plus shared stochastic kernel K_rand = beta * eps, eps ~ N(0, I) in train mode.
      - F_z^0 = sigma(Conv2D(PAR_group; K_env,z)) with a 2x2 kernel and stride 2,
        followed by scale-grouped 3x3 convolutions and an FFN projection f_t.
    """

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 256,
        dyn_channels: int = 16,
        conv_channels: int = 32,
        kernel_size: int = 2,
        kernel_noise_init: float = 0.01,
    ):
        super().__init__(observation_space, features_dim=features_dim)
        self.num_scales = int(observation_space["hard_maps"].shape[0])
        self.map_size = int(observation_space["hard_maps"].shape[-1])
        self.in_channels = 3  # [obstacles, coverage, path_memory]
        self.dyn_channels = int(dyn_channels)
        self.conv_channels = int(conv_channels)
        self.kernel_size = int(kernel_size)
        self.kernel_noise_active = True

        # Eq. (9): environment kernel generator (no terminal ReLU so K_dyn is signed).
        self.env_encoder = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.kernel_proj = nn.Linear(16, self.dyn_channels * self.in_channels * self.kernel_size**2)

        # Eq. (10): learnable stochastic kernel scaling beta, shared across scales.
        self.beta = nn.Parameter(th.full((self.dyn_channels, self.in_channels, self.kernel_size, self.kernel_size), kernel_noise_init))

        # Eq. (11): 2x2 dynamic modulation followed by Eq. (12) scale-grouped convs.
        size_after_dyn = (self.map_size - self.kernel_size) // 2 + 1  # 32 -> 16 (k=2, stride=2, pad=0)
        if size_after_dyn < 7:
            raise ValueError(f"map_size={self.map_size} is too small for the 3x(3x3) convolution stack.")
        self.scale_convs = nn.Sequential(
            nn.Conv2d(self.dyn_channels, self.conv_channels, kernel_size=3, stride=1, padding=0, groups=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.conv_channels, self.conv_channels, kernel_size=3, stride=1, padding=0, groups=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.conv_channels, self.conv_channels, kernel_size=3, stride=1, padding=0, groups=1),
            nn.ReLU(inplace=True),
        )
        flat_dim = self.num_scales * self.conv_channels * (size_after_dyn - 6) ** 2
        self.fusion_ffn = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, features_dim),
            nn.ReLU(inplace=True),
        )

    def _dynamic_modulate(self, par_group: th.Tensor, k_env: th.Tensor) -> th.Tensor:
        """Apply per-sample, per-scale kernels K_env,z via grouped convolution."""
        b, z, c_in, h, w = par_group.shape
        _, _, c_out, _, k_h, k_w = k_env.shape
        x = par_group.reshape(1, b * z * c_in, h, w)
        weight = k_env.reshape(b * z * c_out, c_in, k_h, k_w)
        out = F.conv2d(x, weight, stride=2, padding=0, groups=b * z)
        out = out.reshape(b, z * c_out, out.shape[-2], out.shape[-1])
        return F.relu(out, inplace=True)

    def forward(self, observations: Dict[str, th.Tensor]) -> th.Tensor:
        hard = observations["hard_maps"]
        soft = observations["soft_maps"]
        cur_u = observations["current_u"]
        cur_v = observations["current_v"]
        b, z = hard.shape[0], self.num_scales

        # Concat(X_Hard,z, X_Soft,z) -> (B, Z, 3, H, W).
        par_group = th.stack([hard, soft[:, :, 0], soft[:, :, 1]], dim=2)
        omega = th.stack([cur_u, cur_v], dim=2).reshape(b * z, 2, hard.shape[-2], hard.shape[-1])

        # Eq. (9): K_dyn,z.
        env_emb = self.env_encoder(omega)
        k_dyn = self.kernel_proj(env_emb).reshape(b, z, self.dyn_channels, self.in_channels, self.kernel_size, self.kernel_size)

        # Eq. (10): K_env,z = K_dyn,z + K_rand (K_rand shared across scales, active in training).
        if self.training and self.kernel_noise_active:
            k_rand = self.beta * th.randn_like(self.beta)
            k_env = k_dyn + k_rand.unsqueeze(0).unsqueeze(0)
        else:
            k_env = k_dyn

        f0 = self._dynamic_modulate(par_group, k_env)
        # Eq. (12): scale-grouped conventional convolutions.
        f_z = self.scale_convs(f0.reshape(b * z, self.dyn_channels, f0.shape[-2], f0.shape[-1]))
        # Eq. (13): flatten and project to f_t.
        return self.fusion_ffn(f_z.reshape(b, z * self.conv_channels, f_z.shape[-2], f_z.shape[-1]))


class ClusterRoutedActionExperts(nn.Module):
    """CRAE: PCA whitening + 4-center K-means routing with Top-K sparse aggregation.

    Eq. (14): f_tilde = P (f_t - mu_bar)
    Eq. (15): g_{t,m} = -||f_tilde - nu_m||_2^2
    Eq. (16): h_t = sum_{m in TopK(g)} softmax(g)_m * E_m(f_t)
    """

    def __init__(
        self,
        features_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 256,
        expert_out_dim: int = 128,
    ):
        super().__init__()
        self.features_dim = int(features_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_out_dim = int(expert_out_dim)

        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(features_dim, expert_hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(expert_hidden_dim, expert_out_dim),
                )
                for _ in range(self.num_experts)
            ]
        )

        self.register_buffer("whiten_mean", th.zeros(features_dim))
        self.register_buffer("whiten_matrix", th.eye(features_dim))
        self.register_buffer("cluster_centers", th.zeros(self.num_experts, features_dim))
        self.register_buffer("router_fitted", th.zeros(1, dtype=th.bool))
        self.register_buffer("expert_counts", th.zeros(self.num_experts, dtype=th.long))
        self.last_topk_indices: Optional[th.Tensor] = None

    def fit_router(self, features: np.ndarray, seed: int = 0, reg: float = 1e-4) -> None:
        """Fit PCA whitening and K-means centers from replay/fresh features (no SAC grads)."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            return
        mu = x.mean(axis=0)
        xc = x - mu
        cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, reg)
        whiten = (eigvecs * (eigvals ** -0.5)) @ eigvecs.T
        xw = xc @ whiten.T

        rng = np.random.default_rng(seed)
        centers = numpy_kmeanspp(xw, self.num_experts, rng=rng)

        with th.no_grad():
            self.whiten_mean.copy_(th.from_numpy(mu).float())
            self.whiten_matrix.copy_(th.from_numpy(whiten).float())
            self.cluster_centers.copy_(th.from_numpy(centers).float())
            self.router_fitted.fill_(True)

    def routing_logits(self, features: th.Tensor) -> th.Tensor:
        xw = (features - self.whiten_mean) @ self.whiten_matrix.T
        return -th.cdist(xw, self.cluster_centers, p=2).pow(2)

    def forward(self, features: th.Tensor) -> th.Tensor:
        if not bool(self.router_fitted.item()):
            weights = th.full((features.shape[0], self.top_k), 1.0 / self.top_k, device=features.device, dtype=features.dtype)
            indices = th.arange(self.top_k, device=features.device).unsqueeze(0).expand(features.shape[0], -1)
        else:
            logits = self.routing_logits(features)
            top_logits, indices = th.topk(logits, k=self.top_k, dim=-1)
            weights = F.softmax(top_logits, dim=-1)

        self.last_topk_indices = indices.detach()
        if self.training:
            with th.no_grad():
                self.expert_counts += th.bincount(indices.reshape(-1), minlength=self.num_experts)

        # Only the selected Top-K experts are evaluated.
        h_t = th.zeros(features.shape[0], self.expert_out_dim, device=features.device, dtype=features.dtype)
        for slot in range(self.top_k):
            expert_idx = indices[:, slot]
            slot_weight = weights[:, slot].unsqueeze(-1)
            for m in range(self.num_experts):
                mask = expert_idx == m
                if mask.any():
                    h_t[mask] += slot_weight[mask] * self.experts[m](features[mask])
        return h_t
