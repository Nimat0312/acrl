"""Validation-gated adaptive curriculum training (Section 4.2, Appendix D & E.1)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback

from .complexity import ComplexityNormalizer
from .env import CCPPEnv
from .generator import CCPPInstance, CCPPInstanceGenerator, stage_band


class InstancePool:
    """Pre-generated pool of CCPP instances for a curriculum region B_n."""

    def __init__(self, instances: List[CCPPInstance], tbc_band: Tuple[float, float], shc_band: Tuple[float, float]):
        self.instances = list(instances)
        self.tbc_band = tbc_band
        self.shc_band = shc_band

    def __len__(self) -> int:
        return len(self.instances)

    def save(self, path: str | Path, normalizer: ComplexityNormalizer) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tbc_band": self.tbc_band,
            "shc_band": self.shc_band,
            "normalizer": normalizer.to_dict(),
            "instances": [
                {
                    "workspace": inst.workspace,
                    "flow": inst.flow,
                    "tbc_raw": inst.tbc_raw,
                    "shc_raw": inst.shc_raw,
                    "tbc": inst.tbc,
                    "shc": inst.shc,
                    "start_row": inst.start_row,
                    "start_col": inst.start_col,
                    "start_heading": inst.start_heading,
                    "meta": inst.meta,
                }
                for inst in self.instances
            ],
        }
        with open(path, "wb") as f:
            np.save(f, payload, allow_pickle=True)

    @classmethod
    def load(cls, path: str | Path) -> Tuple["InstancePool", ComplexityNormalizer]:
        with open(path, "rb") as f:
            payload = np.load(f, allow_pickle=True).item()
        instances = [CCPPInstance(**d) for d in payload["instances"]]
        pool = cls(instances, tuple(payload["tbc_band"]), tuple(payload["shc_band"]))
        return pool, ComplexityNormalizer.from_dict(payload["normalizer"])


def build_stage_pools(
    generator: CCPPInstanceGenerator,
    n_stages: int = 8,
    train_per_stage: int = 32,
    val_per_stage: int = 8,
    seed: int = 42,
    cache_dir: Optional[str | Path] = None,
    workers: int = 1,
    tol: float = 0.10,
) -> Tuple[List[InstancePool], List[InstancePool]]:
    """Build disjoint training and validation pools for B_n = [n, n+1] x [n, n+1]."""
    def _cache_path(stage_idx: int, val: bool) -> Optional[Path]:
        if cache_dir is None:
            return None
        suffix = "_val" if val else ""
        return Path(cache_dir) / f"stage_{stage_idx+1}_train{train_per_stage}_val{val_per_stage}_seed{seed}{suffix}.npz"

    def _make_one(stage_idx: int, count: int, base_seed: int) -> InstancePool:
        tbc_band, shc_band = stage_band(stage_idx, n_stages=n_stages, max_level=generator.normalizer.max_level)
        rng = np.random.default_rng(base_seed)
        instances = [generator.sample(tbc_band=tbc_band, shc_band=shc_band, rng=rng, tol=tol) for _ in range(count)]
        return InstancePool(instances, tbc_band, shc_band)

    def _gen(stage: int) -> Tuple[InstancePool, InstancePool]:
        tp = _make_one(stage, train_per_stage, seed + 10_000 * (stage + 1))
        vp = _make_one(stage, val_per_stage, seed + 100_000 + 10_000 * (stage + 1))
        return tp, vp

    missing = [s for s in range(n_stages) if not (_cache_path(s, False) and _cache_path(s, False).exists())]
    generated: Dict[int, Tuple[InstancePool, InstancePool]] = {}
    if missing:
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_gen, missing))
        else:
            results = [_gen(s) for s in missing]
        for s, (tp, vp) in zip(missing, results):
            generated[s] = (tp, vp)
            if cache_dir is not None:
                tp.save(_cache_path(s, False), generator.normalizer)
                vp.save(_cache_path(s, True), generator.normalizer)

    train_pools, val_pools = [], []
    for s in range(n_stages):
        if s in generated:
            tp, vp = generated[s]
        else:
            tp, _ = InstancePool.load(_cache_path(s, False))
            vp, _ = InstancePool.load(_cache_path(s, True))
        train_pools.append(tp)
        val_pools.append(vp)
    return train_pools, val_pools


@dataclass
class CurriculumConfig:
    n_stages: int = 8
    eval_freq: int = 5_000
    n_eval_episodes: int = 5
    ema_decay: float = 0.50
    delta: float = 0.05
    eps_prog: float = 1e-8
    min_stage_steps: int = 10_000
    router_fit_samples: int = 2048
    router_recent_ratio: float = 0.5


class ValidationGatedCurriculumCallback(BaseCallback):
    """Implements Eq. (6) and Algorithm 1: EMA validation-gated progression + CRAE refresh."""

    def __init__(
        self,
        train_pools: Sequence[InstancePool],
        val_pools: Sequence[InstancePool],
        env_kwargs: Dict,
        config: CurriculumConfig,
        log_dir: Optional[str | Path] = None,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.train_pools = list(train_pools)
        self.val_pools = list(val_pools)
        self.env_kwargs = dict(env_kwargs)
        self.config = config
        self.log_dir = Path(log_dir) if log_dir else None

        self.stage = 0
        self.ema_return: Optional[float] = None
        self.prev_ema_return: Optional[float] = None
        self.stage_start_steps = 0
        self.last_eval_step = 0
        self.history: List[Dict] = []
        self.val_env: Optional[CCPPEnv] = None

    def _on_training_start(self) -> None:
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self.val_env = CCPPEnv(
            instance_source=self.val_pools[0].instances,
            deterministic=True,
            **self.env_kwargs,
        )
        # Warm-up router fit on features from the initial region B_1 (Algorithm 1, line 2).
        self._refresh_router(new_stage_idx=0, initial=True)

    def _collect_features(self, instances: Sequence[CCPPInstance], n_samples: int) -> np.ndarray:
        """Collect fused features f_t from fresh interactions in the given region."""
        env = CCPPEnv(instance_source=instances, deterministic=False, seed=int(self.model.num_timesteps + 7), **self.env_kwargs)
        feats: List[np.ndarray] = []
        obs = env.reset()
        max_steps = max(200, n_samples // 2)
        with th.no_grad():
            for step in range(max_steps):
                action, _ = self.model.predict(obs, deterministic=False)
                obs, _, done, _ = env.step(action)
                f_t = self.model.policy.actor.features_extractor(
                    {k: th.as_tensor(v[None], device=self.model.device) for k, v in obs.items()}
                )
                feats.append(f_t.cpu().numpy()[0])
                if len(feats) >= n_samples:
                    break
                if done:
                    obs = env.reset()
        env.close()
        return np.asarray(feats, dtype=np.float32)

    def _sample_replay_features(self, n_samples: int) -> np.ndarray:
        """Sample fused features from the *most recent* transitions in the shared FIFO buffer."""
        rb = self.model.replay_buffer
        if rb is None or rb.size() < 32:
            return np.empty((0, self.model.policy.actor.features_dim), dtype=np.float32)
        n = min(n_samples, rb.size())
        recent_idx = (rb.pos - 1 - np.arange(n)) % rb.buffer_size
        obs_batch = {k: rb.to_torch(v[recent_idx, 0]) for k, v in rb.observations.items()}
        with th.no_grad():
            f_t = self.model.policy.actor.features_extractor(obs_batch)
        return f_t.cpu().numpy()

    def _refresh_router(self, new_stage_idx: int, initial: bool = False) -> None:
        if not self.model.policy.actor.use_crae:
            return
        cfg = self.config
        n_new = int(cfg.router_fit_samples * (1.0 if initial else 1.0 - cfg.router_recent_ratio))
        n_old = 0 if initial else cfg.router_fit_samples - n_new
        fresh = self._collect_features(self.train_pools[new_stage_idx].instances, max(n_new, 64))
        recent = self._sample_replay_features(n_old) if n_old > 0 else np.empty((0, fresh.shape[1]), dtype=np.float32)
        all_feats = np.concatenate([fresh, recent], axis=0)
        self.model.policy.actor.crae.fit_router(all_feats, seed=1000 + new_stage_idx)

    def _evaluate_current_stage(self) -> float:
        assert self.val_env is not None
        self.val_env.set_instances(self.val_pools[self.stage].instances)
        returns = []
        n_episodes = min(self.config.n_eval_episodes, len(self.val_pools[self.stage].instances))
        for _ in range(n_episodes):
            obs = self.val_env.reset()
            done = False
            ep_ret = 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, _ = self.val_env.step(action)
                ep_ret += float(reward)
            returns.append(ep_ret)
        return float(np.mean(returns))

    def _advance_stage(self, next_stage: int) -> None:
        self.stage = next_stage
        setattr(self.model, "acrl_stage", next_stage + 1)
        self.training_env.env_method("set_instances", self.train_pools[next_stage].instances)
        self._refresh_router(new_stage_idx=next_stage, initial=False)
        self.ema_return = None
        self.prev_ema_return = None
        self.stage_start_steps = int(self.model.num_timesteps)
        if self.verbose > 0:
            print(f"[ACRL] Advanced to stage {next_stage + 1}/{self.config.n_stages} at step {self.model.num_timesteps}; CRAE router refreshed.")

    def _on_step(self) -> bool:
        step = int(self.model.num_timesteps)
        if step - self.last_eval_step < self.config.eval_freq:
            return True
        self.last_eval_step = step

        val_return = self._evaluate_current_stage()
        if self.ema_return is None:
            ema = val_return
            eta = float("inf")  # First evaluation: not yet saturated.
        else:
            prev = self.ema_return
            ema = self.config.ema_decay * prev + (1.0 - self.config.ema_decay) * val_return
            eta = (ema - prev) / (abs(prev) + self.config.eps_prog)

        self.prev_ema_return = self.ema_return
        self.ema_return = ema
        steps_in_stage = step - self.stage_start_steps
        # Eq. (6) with a non-regression guard: do not advance while validation performance is degrading.
        saturated = bool(0.0 <= eta < self.config.delta)
        can_advance = steps_in_stage >= self.config.min_stage_steps and self.stage < self.config.n_stages - 1
        advanced = False
        if saturated and can_advance:
            self._advance_stage(self.stage + 1)
            advanced = True

        counts = self.model.policy.actor.crae.expert_counts.detach().cpu().numpy().tolist()
        record = {
            "timestep": step,
            "stage": self.stage + 1,
            "val_return": val_return,
            "ema_return": ema,
            "eta": None if not np.isfinite(eta) else eta,
            "saturated": bool(saturated),
            "advanced": advanced,
            "steps_in_stage": steps_in_stage,
            "expert_counts": counts,
        }
        self.history.append(record)
        if self.log_dir:
            with (self.log_dir / "curriculum_history.json").open("w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)
        if self.verbose > 0:
            eta_str = "init" if not np.isfinite(eta) else f"{eta:+.4f}"
            print(f"[ACRL] step={step} stage={self.stage+1} val_R={val_return:.2f} ema_R={ema:.2f} eta={eta_str}")

        self.logger.record("acrl/stage", self.stage + 1)
        self.logger.record("acrl/val_return", val_return)
        self.logger.record("acrl/ema_return", ema)
        return True

    def save_state(self, path: str | Path) -> None:
        state = {
            "stage": self.stage,
            "ema_return": self.ema_return,
            "prev_ema_return": self.prev_ema_return,
            "stage_start_steps": self.stage_start_steps,
            "last_eval_step": self.last_eval_step,
            "history": self.history,
        }
        Path(path).write_text(json.dumps(state, indent=2), encoding="utf-8")
