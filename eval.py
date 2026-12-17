"""Evaluate an ACRL checkpoint on held-out context regions (C90, C95, failure rate, CRAE load).

Example (run from inside acrl/)
--------------------------------
    python eval.py --load runs/smoke --regions 2,5,8 --n_test 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acrl.env import CCPPEnv
from acrl.generator import CCPPInstanceGenerator, stage_band


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ACRL on held-out context regions.")
    p.add_argument("--load", type=str, required=True, help="Run directory containing agent.zip.")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--regions", type=str, default="2,5,8", help="Comma-separated 1-based stage indices (e.g. 2,5,8).")
    p.add_argument("--n_test", type=int, default=10, help="Held-out instances per region.")
    p.add_argument("--test_seed", type=int, default=98765)
    p.add_argument("--dataset_dir", type=str, default=None, help="Evaluate on pre-generated stage_*_test.npz pools.")
    p.add_argument("--max_steps", type=int, default=10_000)
    p.add_argument("--save_trajectories", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.load)
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = json.loads((run_dir / "env_parameters.json").read_text(encoding="utf-8"))
    normalizer = None
    norm_path = run_dir / "normalizer.json"
    if norm_path.exists():
        from acrl.complexity import ComplexityNormalizer

        normalizer = ComplexityNormalizer.load(norm_path)
    generator = CCPPInstanceGenerator(
        size=env_cfg.get("map_size", 128),
        h_omega=env_cfg.get("h_omega", 16),
        coverage_radius_px=4.0,
        normalizer=normalizer,
    )

    model = SAC.load(str(run_dir / "agent.zip"), device="cpu", buffer_size=1_000)
    model.policy.set_training_mode(False)

    env_kwargs = dict(
        input_size=32,
        num_maps=2,
        scale_factor=4,
        meters_per_pixel=1.0,
        coverage_radius=4.0,
        goal_coverage=0.95,  # Roll out to 95% so both C90 and C95 are captured in one episode.
        max_non_new_steps=1000,
        max_episode_steps=args.max_steps,
        obstacle_dilation=env_cfg.get("obstacle_dilation", 9),
        path_memory_decay=env_cfg.get("path_memory_decay", 0.95),
        lambda_eff=env_cfg.get("lambda_eff", 3.0),
        constant_lin_vel=env_cfg.get("constant_lin_vel", False),
        reward_scale=env_cfg.get("reward_scale", 1.0),
    )

    rows = []
    region_summaries = []
    for stage in [int(x) for x in args.regions.split(",")]:
        tbc_band, shc_band = stage_band(stage - 1)
        if args.dataset_dir:
            from acrl.curriculum import InstancePool

            pool, _ = InstancePool.load(Path(args.dataset_dir) / f"stage_{stage}_test.npz")
            instances = pool.instances[: args.n_test]
        else:
            rng = np.random.default_rng(args.test_seed + stage)
            instances = [generator.sample(tbc_band=tbc_band, shc_band=shc_band, rng=rng) for _ in range(args.n_test)]
        env = CCPPEnv(instance_source=instances, deterministic=True, seed=args.test_seed + stage, **env_kwargs)
        c90_list, c95_list, fails90, fails95, counts = [], [], 0, 0, np.zeros(4, dtype=np.int64)
        for idx in range(args.n_test):
            obs = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, info = env.step(action)
                if model.policy.actor.use_crae and model.policy.actor.crae.last_topk_indices is not None:
                    top_idx = model.policy.actor.crae.last_topk_indices.detach().cpu().numpy().reshape(-1)
                    counts += np.bincount(top_idx, minlength=4)
            if info["cost_to_90"] is not None:
                c90_list.append(info["cost_to_90"])
            else:
                fails90 += 1
            if info["cost_to_95"] is not None:
                c95_list.append(info["cost_to_95"])
            else:
                fails95 += 1
            rows.append(
                {
                    "stage": stage,
                    "instance": idx,
                    "tbc": round(env.instance.tbc, 3),
                    "shc": round(env.instance.shc, 3),
                    "C90": info["cost_to_90"],
                    "C95": info["cost_to_95"],
                    "final_coverage": round(info["coverage_ratio"], 4),
                }
            )
            if args.save_trajectories and idx < 2:
                from PIL import Image

                Image.fromarray(env.render()).save(out_dir / f"stage{stage}_inst{idx}.png")
        summary = {
            "stage": stage,
            "band": [stage - 1, stage],
            "n_test": args.n_test,
            "C90_mean": float(np.mean(c90_list)) if c90_list else None,
            "C90_std": float(np.std(c90_list)) if c90_list else None,
            "fail90_rate": fails90 / args.n_test,
            "C95_mean": float(np.mean(c95_list)) if c95_list else None,
            "C95_std": float(np.std(c95_list)) if c95_list else None,
            "fail95_rate": fails95 / args.n_test,
            "expert_utilization": (counts / max(counts.sum(), 1)).tolist(),
        }
        region_summaries.append(summary)
        c90_str = f"{summary['C90_mean']:.2f} ± {summary['C90_std']:.2f}" if c90_list else "N/A"
        c95_str = f"{summary['C95_mean']:.2f} ± {summary['C95_std']:.2f}" if c95_list else "N/A"
        print(f"[T{stage}S{stage}] C90={c90_str} (fail={fails90/args.n_test:.0%}) | C95={c95_str} (fail={fails95/args.n_test:.0%})")
        env.close()

    with (out_dir / "eval_instances.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "eval_summary.json").write_text(json.dumps(region_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
