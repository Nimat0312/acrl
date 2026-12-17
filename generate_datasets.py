"""Generate disjoint train/test CCPP datasets via joint (TBC*, SHC*) rejection sampling.

Method (Appendix E.1):
  1. Geometry: multi-octave Perlin base boundary -> iterative opening (erosion then
     dilation) to create narrow passages / raise TBC, or closing (dilation then
     erosion) to connect regions / lower TBC, until TBC(W) matches the target
     within 10% relative error (or lies in the stage band).
  2. Dynamics: with W fixed, 3D Perlin (space + time) flow with random phase offsets;
     spatial frequency controls vorticity and amplitude scales SHC to match SHC*.
  3. Diversity at fixed complexity comes from random Perlin seeds/phases, random
     morphology sequences, and random flow phase offsets.

Example (run from inside acrl/)
--------------------------------
    python generate_datasets.py --output_dir configs/paper_dataset --train_n 16 --val_n 8 --test_n 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acrl.complexity import ComplexityNormalizer
from acrl.curriculum import InstancePool
from acrl.generator import CCPPInstance, CCPPInstanceGenerator, pairwise_iou, stage_band


def summarize_split(instances: list[CCPPInstance], band: tuple[float, float], tol: float = 0.10) -> dict:
    mid = 0.5 * (band[0] + band[1])
    tbc = np.array([x.tbc for x in instances])
    shc = np.array([x.shc for x in instances])
    t_rel = np.abs(tbc - mid) / max(mid, 1e-3)
    s_rel = np.abs(shc - mid) / max(mid, 1e-3)
    in_t_band = (tbc >= band[0]) & (tbc <= band[1])
    in_s_band = (shc >= band[0]) & (shc <= band[1])
    morph_steps = [int(x.meta.get("morph_steps", 0)) for x in instances if x.meta]
    return {
        "band": list(band),
        "target_midpoint": mid,
        "n_instances": len(instances),
        "tbc_mean": float(tbc.mean()),
        "tbc_std": float(tbc.std()),
        "shc_mean": float(shc.mean()),
        "shc_std": float(shc.std()),
        "tbc_within_10pct_or_band": float(np.mean((t_rel <= tol) | in_t_band)),
        "shc_within_10pct_or_band": float(np.mean((s_rel <= tol) | in_s_band)),
        "mean_morph_steps": float(np.mean(morph_steps)) if morph_steps else 0.0,
        "mean_pairwise_workspace_iou": pairwise_iou(instances),
    }


def plot_overview(out_path: Path, train_pools, test_pools, generator: CCPPInstanceGenerator) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0])
    ax = fig.add_subplot(gs[0, :])
    for s in range(len(train_pools)):
        lo, hi = s, s + 1
        ax.add_patch(plt.Rectangle((lo, lo), 1, 1, facecolor="tab:blue", alpha=0.08, edgecolor="tab:blue", linestyle="--"))
        tp = np.array([[x.tbc, x.shc] for x in train_pools[s].instances])
        vp = np.array([[x.tbc, x.shc] for x in test_pools[s].instances])
        ax.scatter(tp[:, 0], tp[:, 1], s=18, alpha=0.7, color="tab:blue", label="Train" if s == 0 else None)
        ax.scatter(vp[:, 0], vp[:, 1], s=26, marker="x", color="tab:red", label="Test" if s == 0 else None)
    ax.set_xlim(-0.2, 8.2)
    ax.set_ylim(-0.2, 8.2)
    ax.set_xlabel("Normalized TBC")
    ax.set_ylabel("Normalized SHC")
    ax.set_title("Disjoint Train / Test Instances in the 2D Complexity Space")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    picks = [train_pools[0].instances[0], train_pools[len(train_pools) // 2].instances[0], train_pools[-1].instances[0]]
    titles = ["Low complexity", "Medium complexity", "High complexity"]
    for idx, (inst, title) in enumerate(zip(picks, titles)):
        ax_m = fig.add_subplot(gs[1, idx])
        ax_m.imshow(~inst.workspace, cmap="gray_r", vmin=0, vmax=1)
        t = inst.flow.shape[0] // 2
        u, v = inst.flow[t, ..., 0], inst.flow[t, ..., 1]
        yy, xx = np.mgrid[0 : inst.size : 4, 0 : inst.size : 4]
        spd = np.hypot(u[::4, ::4], v[::4, ::4]).max()
        norm_u, norm_v = u[::4, ::4] / max(spd, 1e-6), v[::4, ::4] / max(spd, 1e-6)
        ax_m.quiver(xx, yy, norm_u, norm_v, color="tab:red", scale=18, width=0.003, alpha=0.85)
        ax_m.plot(inst.start_col, inst.start_row, "b*", markersize=8)
        ax_m.set_title(f"{title}\nTBC={inst.tbc:.2f}, SHC={inst.shc:.2f}, free={inst.meta.get('free_ratio', 0):.2f}")
        ax_m.set_xticks([])
        ax_m.set_yticks([])

    # Diversity panel: three distinct instances from the SAME medium-complexity band.
    ax_d = fig.add_subplot(gs[1, 3])
    mid_pool = train_pools[len(train_pools) // 2].instances[:4]
    canvas = np.zeros((inst.size * 2, inst.size * 2, 3), dtype=np.uint8) + 255
    h = inst.size
    for k, sub in enumerate(mid_pool):
        rgb = np.zeros((h, h, 3), dtype=np.uint8) + 235
        rgb[~sub.workspace] = (80, 80, 80)
        rgb[sub.workspace] = (120, 190, 240)
        r0, c0 = (k // 2) * h, (k % 2) * h
        canvas[r0 : r0 + h, c0 : c0 + h] = rgb
    ax_d.imshow(canvas)
    ax_d.set_title(f"Within-band diversity (T{len(train_pools)//2+1}S{len(train_pools)//2+1})\nPairwise IoU={pairwise_iou(mid_pool):.2f}")
    ax_d.set_xticks([])
    ax_d.set_yticks([])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate ACRL train/test instance datasets.")
    p.add_argument("--output_dir", type=str, default=str(ROOT / "configs" / "paper_dataset"))
    p.add_argument("--map_size", type=int, default=96)
    p.add_argument("--h_omega", type=int, default=12)
    p.add_argument("--n_stages", type=int, default=8)
    p.add_argument("--train_n", type=int, default=16)
    p.add_argument("--val_n", type=int, default=8)
    p.add_argument("--test_n", type=int, default=8)
    p.add_argument("--tol", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--calibrate_samples", type=int, default=60)
    p.add_argument("--normalizer", type=str, default=None, help="Optional path to normalizer.json to reuse calibration.")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    normalizer = ComplexityNormalizer.load(args.normalizer) if args.normalizer else None
    t0 = time.time()
    gen = CCPPInstanceGenerator(
        size=args.map_size,
        h_omega=args.h_omega,
        coverage_radius_px=4.0,
        normalizer=normalizer,
        calibrate_samples=args.calibrate_samples,
    )
    gen.normalizer.save(out_dir / "normalizer.json")

    def _build(stage: int):
        tb, sb = stage_band(stage, n_stages=args.n_stages, max_level=gen.normalizer.max_level)
        tr_rng = np.random.default_rng(args.seed + 10_000 * (stage + 1))
        va_rng = np.random.default_rng(args.seed + 100_000 + 10_000 * (stage + 1))
        te_rng = np.random.default_rng(args.seed + 500_000 + 10_000 * (stage + 1))
        tr = [gen.sample(tb, sb, rng=tr_rng, tol=args.tol, max_geom_tries=14) for _ in range(args.train_n)]
        va = [gen.sample(tb, sb, rng=va_rng, tol=args.tol, max_geom_tries=14) for _ in range(args.val_n)]
        te = [gen.sample(tb, sb, rng=te_rng, tol=args.tol, max_geom_tries=14) for _ in range(args.test_n)]
        return stage, InstancePool(tr, tb, sb), InstancePool(va, tb, sb), InstancePool(te, tb, sb)

    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_build, range(args.n_stages)))
    else:
        results = [_build(s) for s in range(args.n_stages)]

    train_pools, test_pools = [], []
    manifest = {"config": vars(args), "normalizer": gen.normalizer.to_dict(), "stages": []}
    for s, tr_pool, va_pool, te_pool in results:
        tr_pool.save(out_dir / f"stage_{s+1}_train.npz", gen.normalizer)
        va_pool.save(out_dir / f"stage_{s+1}_val.npz", gen.normalizer)
        te_pool.save(out_dir / f"stage_{s+1}_test.npz", gen.normalizer)
        train_pools.append(tr_pool)
        test_pools.append(te_pool)
        manifest["stages"].append(
            {
                "stage": s + 1,
                "train": summarize_split(tr_pool.instances, tr_pool.tbc_band, args.tol),
                "val": summarize_split(va_pool.instances, va_pool.tbc_band, args.tol),
                "test": summarize_split(te_pool.instances, te_pool.tbc_band, args.tol),
            }
        )
        st = manifest["stages"][-1]
        print(
            f"[Stage {s+1}] T{tr_pool.tbc_band} train_n={len(tr_pool)} "
            f"TBC={st['train']['tbc_mean']:.2f}±{st['train']['tbc_std']:.2f} "
            f"SHC={st['train']['shc_mean']:.2f}±{st['train']['shc_std']:.2f} "
            f"IoU={st['train']['mean_pairwise_workspace_iou']:.2f} | "
            f"test_n={len(te_pool)} TBC={st['test']['tbc_mean']:.2f} SHC={st['test']['shc_mean']:.2f}"
        )

    manifest["generation_time_sec"] = time.time() - t0
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_overview(out_dir / "dataset_overview.png", train_pools, test_pools, gen)
    print(f"Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
