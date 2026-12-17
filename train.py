"""ACRL training entry point (with --smoke verification mode).

Examples
--------
Full 8M-step training (8 curriculum stages, run from inside acrl/):
    python train.py --logdir runs/acrl_full

Fast end-to-end verification (smoke run):
    python train.py --smoke --logdir runs/smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acrl.curriculum import CurriculumConfig, ValidationGatedCurriculumCallback, build_stage_pools
from acrl.env import CCPPEnv
from acrl.generator import CCPPInstanceGenerator
from acrl.network import ContextAwareEncoder
from acrl.policy import ACRLPolicy


class EpisodeStatsCallback(BaseCallback):
    """Logs episode returns, coverage, energy, and SAC losses to CSV."""

    def __init__(self, log_dir: Path, log_freq: int = 100):
        super().__init__(verbose=0)
        self.log_dir = log_dir
        self.log_freq = log_freq
        self.episodes_path = log_dir / "episodes.csv"
        self.metrics_path = log_dir / "metrics.csv"
        self.ep_f = None
        self.ep_writer = None
        self.metrics_f = None
        self.metrics_writer = None

    def _on_training_start(self) -> None:
        self.ep_f = self.episodes_path.open("w", newline="", encoding="utf-8")
        self.ep_writer = csv.writer(self.ep_f)
        self.ep_writer.writerow(["timestep", "stage", "episode_return", "coverage", "energy", "length", "collisions"])
        self.metrics_f = self.metrics_path.open("w", newline="", encoding="utf-8")
        self.metrics_writer = csv.writer(self.metrics_f)
        self.metrics_writer.writerow(["timestep", "actor_loss", "critic_loss", "ent_coef", "ent_coef_loss"])

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.ep_writer.writerow(
                    [
                        int(self.model.num_timesteps),
                        getattr(self.model, "acrl_stage", 1),
                        float(ep["r"]),
                        float(info.get("coverage_ratio", np.nan)),
                        float(info.get("total_energy", np.nan)),
                        int(ep["l"]),
                        int(info.get("num_collisions", 0)),
                    ]
                )
        if int(self.model.num_timesteps) % self.log_freq == 0:
            rec = self.logger.name_to_value
            self.metrics_writer.writerow(
                [
                    int(self.model.num_timesteps),
                    rec.get("train/actor_loss", np.nan),
                    rec.get("train/critic_loss", np.nan),
                    rec.get("train/ent_coef", np.nan),
                    rec.get("train/ent_coef_loss", np.nan),
                ]
            )
            self.ep_f.flush()
            self.metrics_f.flush()
        return True

    def _on_training_end(self) -> None:
        if self.ep_f:
            self.ep_f.close()
        if self.metrics_f:
            self.metrics_f.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ACRL (PAR + EAFE + CRAE + 2D Curriculum).")
    p.add_argument("--logdir", type=str, default=str(ROOT / "runs" / "acrl_default"))
    p.add_argument("--steps", type=int, default=None, help="Training steps (default: 8M, or 8k with --smoke).")
    p.add_argument("--learning_rate", type=float, default=None, help="Default: 2e-5 (paper), or 1e-4 with --smoke.")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--buffer_size", type=int, default=500_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--learning_starts", type=int, default=1_000)
    p.add_argument("--train_freq", type=int, default=1)
    p.add_argument("--gradient_steps", type=int, default=1)
    p.add_argument("--features_dim", type=int, default=256)
    p.add_argument("--num_experts", type=int, default=4)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--expert_out_dim", type=int, default=128)
    p.add_argument("--use_crae", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--map_size", type=int, default=128)
    p.add_argument("--h_omega", type=int, default=16)
    p.add_argument("--n_stages", type=int, default=8)
    p.add_argument("--train_per_stage", type=int, default=32)
    p.add_argument("--val_per_stage", type=int, default=8)
    p.add_argument("--pool_workers", type=int, default=4)
    p.add_argument("--pool_cache", type=str, default=str(ROOT / "configs" / "pools"))
    p.add_argument("--dataset_dir", type=str, default=None, help="Load pre-generated train/test pools from generate_datasets.py.")
    p.add_argument("--tol", type=float, default=0.10, help="Relative complexity matching tolerance (paper: 10%%).")
    p.add_argument("--eval_freq", type=int, default=5_000)
    p.add_argument("--n_eval_episodes", type=int, default=5)
    p.add_argument("--ema_decay", type=float, default=0.50)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--min_stage_steps", type=int, default=10_000)
    p.add_argument("--router_fit_samples", type=int, default=2048)
    p.add_argument("--goal_coverage", type=float, default=0.90)
    p.add_argument("--max_episode_steps", type=int, default=None)
    p.add_argument("--lambda_eff", type=float, default=3.0)
    p.add_argument("--reward_scale", type=float, default=None)
    p.add_argument("--path_memory_decay", type=float, default=0.95)
    p.add_argument("--obstacle_dilation", type=int, default=9)
    p.add_argument("--constant_lin_vel", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--checkpoint_freq", type=int, default=100_000)
    p.add_argument("--smoke", action="store_true", help="Fast end-to-end verification configuration.")
    return p.parse_args()


def plot_curves(log_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        return

    ep_path = log_dir / "episodes.csv"
    if not ep_path.exists():
        return
    df = pd.read_csv(ep_path)
    if len(df) < 5:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    window = min(20, max(3, len(df) // 5))
    axes[0].plot(df["timestep"], df["episode_return"].rolling(window, min_periods=1).mean(), label=f"MA{window}")
    axes[0].set_title("Episode Return")
    axes[0].set_xlabel("Steps")
    axes[1].plot(df["timestep"], df["coverage"].rolling(window, min_periods=1).mean(), color="tab:green")
    axes[1].set_title("Coverage Ratio")
    axes[1].set_xlabel("Steps")
    axes[2].plot(df["timestep"], df["energy"].rolling(window, min_periods=1).mean(), color="tab:orange")
    axes[2].set_title("Episode Energy")
    axes[2].set_xlabel("Steps")
    fig.tight_layout()
    fig.savefig(log_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.steps is None:
        args.steps = 8_000 if args.smoke else 8_000_000
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.smoke else 2e-5
    if args.constant_lin_vel is None:
        args.constant_lin_vel = True if args.smoke else False
    if args.reward_scale is None:
        args.reward_scale = 0.1 if args.smoke else 1.0
    if args.smoke:
        args.train_per_stage = 8
        args.val_per_stage = 4
        args.map_size = 96
        args.h_omega = 12
        args.eval_freq = 1_000
        args.min_stage_steps = 2_000
        args.buffer_size = 50_000
        args.learning_starts = 500
        args.checkpoint_freq = 4_000
        args.obstacle_dilation = 5
        args.router_fit_samples = 512
        if args.max_episode_steps is None:
            args.max_episode_steps = 2_000
        args.pool_cache = str(ROOT / "configs" / "pools_smoke_v2")

    log_dir = Path(args.logdir)
    log_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[ACRL] Preparing curriculum instance pools (cached on disk)...")
    from acrl.complexity import ComplexityNormalizer
    from acrl.curriculum import InstancePool

    ds_dir = Path(args.dataset_dir) if args.dataset_dir else None
    if ds_dir and (ds_dir / "stage_1_train.npz").exists():
        _, normalizer = InstancePool.load(ds_dir / "stage_1_train.npz")
        train_pools = [InstancePool.load(ds_dir / f"stage_{s}_train.npz")[0] for s in range(1, args.n_stages + 1)]
        val_pools = []
        for s in range(1, args.n_stages + 1):
            val_path = ds_dir / f"stage_{s}_val.npz"
            if val_path.exists():
                val_pools.append(InstancePool.load(val_path)[0])
            else:
                # Backward-compatible split from train pool (never leaks the held-out test pool).
                insts = train_pools[s - 1].instances
                n_val = max(1, len(insts) // 5)
                val_pools.append(InstancePool(insts[-n_val:], train_pools[s - 1].tbc_band, train_pools[s - 1].shc_band))
                train_pools[s - 1].instances = insts[:-n_val]
        args.map_size = int(train_pools[0].instances[0].workspace.shape[0])
        args.h_omega = int(train_pools[0].instances[0].flow.shape[0])
        generator = CCPPInstanceGenerator(size=args.map_size, h_omega=args.h_omega, coverage_radius_px=4.0, normalizer=normalizer)
        print(f"[ACRL] Loaded pre-generated dataset from {ds_dir} (map_size={args.map_size}, h_omega={args.h_omega})")
    else:
        generator = CCPPInstanceGenerator(size=args.map_size, h_omega=args.h_omega, coverage_radius_px=4.0)
        train_pools, val_pools = build_stage_pools(
            generator,
            n_stages=args.n_stages,
            train_per_stage=args.train_per_stage,
            val_per_stage=args.val_per_stage,
            seed=args.seed,
            cache_dir=args.pool_cache,
            workers=args.pool_workers,
            tol=args.tol,
        )
    generator.normalizer.save(log_dir / "normalizer.json")
    print(f"[ACRL] Pools ready in {time.time() - t0:.1f}s. Normalizer: {generator.normalizer}")

    for name, group in [
        ("agent_parameters.json", {k: getattr(args, k) for k in ["learning_rate", "batch_size", "buffer_size", "gamma", "features_dim", "num_experts", "top_k", "expert_out_dim", "use_crae"]}),
        ("train_parameters.json", vars(args)),
        ("acrl_parameters.json", {k: getattr(args, k) for k in ["n_stages", "eval_freq", "n_eval_episodes", "ema_decay", "delta", "min_stage_steps", "router_fit_samples"]}),
        ("env_parameters.json", {k: getattr(args, k) for k in ["map_size", "h_omega", "goal_coverage", "max_episode_steps", "lambda_eff", "path_memory_decay", "constant_lin_vel", "obstacle_dilation", "reward_scale"]}),
    ]:
        (log_dir / name).write_text(json.dumps(group, indent=2), encoding="utf-8")

    env_kwargs = dict(
        input_size=32,
        num_maps=2,
        scale_factor=4,
        meters_per_pixel=1.0,
        coverage_radius=4.0,
        goal_coverage=args.goal_coverage,
        max_non_new_steps=1000,
        max_episode_steps=args.max_episode_steps,
        obstacle_dilation=args.obstacle_dilation,
        path_memory_decay=args.path_memory_decay,
        lambda_eff=args.lambda_eff,
        constant_lin_vel=args.constant_lin_vel,
        reward_scale=args.reward_scale,
    )
    train_env = CCPPEnv(instance_source=train_pools[0].instances, seed=args.seed, **env_kwargs)
    vec_env = DummyVecEnv([lambda: Monitor(train_env)])

    policy_kwargs = dict(
        features_extractor_class=ContextAwareEncoder,
        features_extractor_kwargs=dict(features_dim=args.features_dim),
        net_arch=[256, 256],
        num_experts=args.num_experts,
        top_k=args.top_k,
        expert_out_dim=args.expert_out_dim,
        use_crae=args.use_crae,
    )
    model = SAC(
        policy=ACRLPolicy,
        env=vec_env,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        gamma=args.gamma,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir / "tb"),
        verbose=1,
        seed=args.seed,
        device=args.device,
    )

    curr_cfg = CurriculumConfig(
        n_stages=args.n_stages,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        ema_decay=args.ema_decay,
        delta=args.delta,
        min_stage_steps=args.min_stage_steps,
        router_fit_samples=args.router_fit_samples,
    )
    curr_cb = ValidationGatedCurriculumCallback(
        train_pools=train_pools,
        val_pools=val_pools,
        env_kwargs=env_kwargs,
        config=curr_cfg,
        log_dir=log_dir,
    )
    stats_cb = EpisodeStatsCallback(log_dir)
    ckpt_cb = CheckpointCallback(save_freq=args.checkpoint_freq, save_path=str(log_dir / "checkpoints"), name_prefix="agent")
    callbacks = CallbackList([curr_cb, stats_cb, ckpt_cb])

    try:
        model.learn(total_timesteps=args.steps, callback=callbacks, log_interval=10)
    finally:
        model.save(str(log_dir / "agent"))
        curr_cb.save_state(log_dir / "acrl_curriculum_state.json")
        vec_env.close()
        plot_curves(log_dir)
        print(f"[ACRL] Finished at {model.num_timesteps} steps. Saved model and reports to {log_dir}")


if __name__ == "__main__":
    main()
