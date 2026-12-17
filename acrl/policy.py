"""SAC policy integration for ACRL with Cluster-Routed Action Experts (CRAE)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

import gym
import numpy as np
import torch as th
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.sac.policies import Actor, SACPolicy
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, create_mlp
from stable_baselines3.common.type_aliases import Schedule
from torch import nn

from .network import ClusterRoutedActionExperts, ContextAwareEncoder

LOG_STD_MAX = 2.0
LOG_STD_MIN = -20.0


class ACRLActor(Actor):
    """Stochastic tanh-Gaussian actor parameterized by CRAE over fused features f_t (Eq. 16-17)."""

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        net_arch: List[int],
        features_extractor: nn.Module,
        features_dim: int,
        activation_fn: Type[nn.Module] = nn.ReLU,
        log_std_init: float = -3.0,
        clip_mean: float = 2.0,
        normalize_images: bool = True,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 256,
        expert_out_dim: int = 128,
        use_crae: bool = True,
    ):
        super().__init__(
            observation_space,
            action_space,
            net_arch=net_arch,
            features_extractor=features_extractor,
            features_dim=features_dim,
            log_std_init=log_std_init,
            clip_mean=clip_mean,
            normalize_images=normalize_images,
        )
        # Discard the default Gaussian heads built by Actor.__init__ (Eq. 17 uses a single head).
        for attr in ("latent_pi", "mu", "log_std"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.net_arch = net_arch
        self.features_dim = features_dim
        self.use_crae = bool(use_crae)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_hidden_dim = int(expert_hidden_dim)
        self.expert_out_dim = int(expert_out_dim)
        self.log_std_init = float(log_std_init)
        self.clip_mean = float(clip_mean)

        action_dim = get_action_dim(self.action_space)
        self.action_dim = action_dim
        self.action_dist = SquashedDiagGaussianDistribution(action_dim)

        if self.use_crae:
            self.crae = ClusterRoutedActionExperts(
                features_dim=features_dim,
                num_experts=self.num_experts,
                top_k=self.top_k,
                expert_hidden_dim=self.expert_hidden_dim,
                expert_out_dim=self.expert_out_dim,
            )
            head_dim = self.expert_out_dim
        else:
            latent_layers = create_mlp(features_dim, -1, net_arch, activation_fn)
            self.latent_pi = nn.Sequential(*latent_layers)
            head_dim = net_arch[-1] if net_arch else features_dim

        # Eq. (17): [psi_t, log_std_t] = W_a h_t + b_a.
        self.action_head = nn.Linear(head_dim, 2 * action_dim)
        with th.no_grad():
            self.action_head.bias[action_dim:] = th.full((action_dim,), log_std_init)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        for key in ("use_sde", "sde_net_arch", "use_expln", "full_std"):
            data.pop(key, None)
        data.update(
            dict(
                net_arch=self.net_arch,
                features_dim=self.features_dim,
                log_std_init=self.log_std_init,
                clip_mean=self.clip_mean,
                features_extractor=self.features_extractor,
                num_experts=self.num_experts,
                top_k=self.top_k,
                expert_hidden_dim=self.expert_hidden_dim,
                expert_out_dim=self.expert_out_dim,
                use_crae=self.use_crae,
            )
        )
        return data

    def get_action_dist_params(self, obs: Dict[str, th.Tensor]) -> Tuple[th.Tensor, th.Tensor, Dict[str, Any]]:
        f_t = self.extract_features(obs)
        if self.use_crae:
            h_t = self.crae(f_t)
        else:
            h_t = self.latent_pi(f_t)
        params = self.action_head(h_t)
        mean_actions, log_std = th.split(params, self.action_dim, dim=-1)
        if self.clip_mean > 0.0:
            mean_actions = th.clamp(mean_actions, -self.clip_mean, self.clip_mean)
        log_std = th.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mean_actions, log_std, {}

    def forward(self, obs: Dict[str, th.Tensor], deterministic: bool = False) -> th.Tensor:
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
        return self.action_dist.actions_from_params(mean_actions, log_std, deterministic=deterministic, **kwargs)

    def action_log_prob(self, obs: Dict[str, th.Tensor]) -> Tuple[th.Tensor, th.Tensor]:
        mean_actions, log_std, kwargs = self.get_action_dist_params(obs)
        return self.action_dist.log_prob_from_params(mean_actions, log_std, **kwargs)

    def _predict(self, observation: Dict[str, th.Tensor], deterministic: bool = False) -> th.Tensor:
        return self(observation, deterministic)


class ACRLPolicy(SACPolicy):
    """SAC policy using ContextAwareEncoder for both actor and critic and CRAE in the actor."""

    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[Any] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        use_sde: bool = False,
        log_std_init: float = -3.0,
        clip_mean: float = 2.0,
        features_extractor_class: Type[BaseFeaturesExtractor] = ContextAwareEncoder,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: Type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        n_critics: int = 2,
        share_features_extractor: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 256,
        expert_out_dim: int = 128,
        use_crae: bool = True,
    ):
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_hidden_dim = int(expert_hidden_dim)
        self.expert_out_dim = int(expert_out_dim)
        self.use_crae = bool(use_crae)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            use_sde=use_sde,
            log_std_init=log_std_init,
            clip_mean=clip_mean,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            n_critics=n_critics,
            share_features_extractor=share_features_extractor,
        )

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        actor_kwargs.pop("use_sde", None)
        actor_kwargs.pop("sde_net_arch", None)
        actor_kwargs.pop("use_expln", None)
        actor_kwargs.pop("full_std", None)
        actor_kwargs.update(
            num_experts=self.num_experts,
            top_k=self.top_k,
            expert_hidden_dim=self.expert_hidden_dim,
            expert_out_dim=self.expert_out_dim,
            use_crae=self.use_crae,
        )
        return ACRLActor(**actor_kwargs).to(self.device)

    def _get_constructor_parameters(self) -> Dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            dict(
                num_experts=self.num_experts,
                top_k=self.top_k,
                expert_hidden_dim=self.expert_hidden_dim,
                expert_out_dim=self.expert_out_dim,
                use_crae=self.use_crae,
            )
        )
        return data
