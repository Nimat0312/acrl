"""Convergence verification for ACRL training runs.

Usage (run from inside acrl/)
------------------------------
    python verify_convergence.py --run_dir runs/acrl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def analyze_run(run_dir: Path) -> dict:
    ep = pd.read_csv(run_dir / "episodes.csv")
    metrics = pd.read_csv(run_dir / "metrics.csv") if (run_dir / "metrics.csv").exists() else pd.DataFrame()
    hist_path = run_dir / "curriculum_history.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []

    n = len(ep)
    if n == 0:
        raise ValueError(f"No completed episodes found in {run_dir / 'episodes.csv'} yet.")
    split = max(1, int(n * 0.25))
    tail = max(1, int(n * 0.75))
    early, late = ep.iloc[:split], ep.iloc[tail:]

    # Linear slope of episode return in the last 25% of episodes (per 1k steps).
    tail_df = ep.iloc[tail:]
    if len(tail_df) >= 5:
        x = tail_df["timestep"].to_numpy(dtype=float) / 1000.0
        y = tail_df["episode_return"].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        rel_slope = float(abs(slope) / max(abs(np.mean(y)), 1e-6))
    else:
        slope, rel_slope = 0.0, 0.0

    summary = {
        "total_steps": int(ep["timestep"].max()) if n else 0,
        "n_episodes": n,
        "early_window": [int(early["timestep"].min()), int(early["timestep"].max())],
        "late_window": [int(late["timestep"].min()), int(late["timestep"].max())],
        "early_reward_mean": float(early["episode_return"].mean()),
        "late_reward_mean": float(late["episode_return"].mean()),
        "reward_improvement_pct": float(100.0 * (late["episode_return"].mean() - early["episode_return"].mean()) / max(abs(early["episode_return"].mean()), 1e-6)),
        "early_energy_mean": float(early["energy"].mean()),
        "late_energy_mean": float(late["energy"].mean()),
        "early_coverage_mean": float(early["coverage"].mean()),
        "late_coverage_mean": float(late["coverage"].mean()),
        "late_return_slope_per_1k": slope,
        "late_return_rel_slope_per_1k": rel_slope,
        "stage_transitions": [h for h in history if h.get("advanced")],
        "n_router_refreshes": sum(1 for h in history if h.get("advanced")) + (1 if history else 0),
        "final_expert_counts": history[-1]["expert_counts"] if history else None,
    }
    if not metrics.empty and "critic_loss" in metrics:
        m_valid = metrics.dropna(subset=["critic_loss"])
        if len(m_valid) >= 4:
            summary["early_critic_loss"] = float(m_valid["critic_loss"].iloc[: max(1, len(m_valid) // 4)].mean())
            summary["late_critic_loss"] = float(m_valid["critic_loss"].iloc[-max(1, len(m_valid) // 4) :].mean())

    (run_dir / "convergence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_run(run_dir, ep, metrics, history)
    return summary


def _plot_run(run_dir: Path, ep: pd.DataFrame, metrics: pd.DataFrame, history: list) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if ep.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    w = min(20, max(3, len(ep) // 6))
    axes[0, 0].plot(ep["timestep"], ep["episode_return"], alpha=0.2, color="tab:blue")
    axes[0, 0].plot(ep["timestep"], ep["episode_return"].rolling(w, min_periods=1).mean(), color="tab:blue", label=f"MA{w}")
    axes[0, 0].set_title("Episode Return (convergence curve)")
    axes[0, 0].set_xlabel("Steps")
    axes[0, 0].legend()

    axes[0, 1].plot(ep["timestep"], ep["energy"].rolling(w, min_periods=1).mean(), color="tab:orange", label="Energy")
    axes[0, 1].set_title("Episode Traversal Cost / Energy")
    axes[0, 1].set_xlabel("Steps")

    if not metrics.empty and metrics["critic_loss"].notna().any():
        axes[1, 0].plot(metrics["timestep"], metrics["critic_loss"].abs(), label="Critic Loss", color="tab:red")
        axes[1, 0].set_yscale("log")
        axes[1, 0].set_title("SAC Critic Loss (log scale)")
        axes[1, 0].set_xlabel("Steps")
    if history:
        steps = [h["timestep"] for h in history]
        stages = [h["stage"] for h in history]
        axes[1, 1].step(steps, stages, where="post", label="Curriculum Stage", color="tab:green")
        axes[1, 1].set_ylim(0.5, max(stages) + 0.5)
        axes[1, 1].set_title("Validation-Gated Curriculum Progression")
        axes[1, 1].set_xlabel("Steps")
    fig.tight_layout()
    fig.savefig(run_dir / "convergence_report.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Verify ACRL convergence metrics and plots.")
    p.add_argument("--run_dir", type=str, default=str(ROOT / "runs" / "smoke12k_final"))
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    summary = analyze_run(run_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
