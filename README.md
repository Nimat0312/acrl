# ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning

**Authors:** Jingwen Li, Yizhou Liu, Yining Ma, Jianan Zhou, Qinmin Zheng, Zhiguang Cao  
**Venue:** SIGKDD 2027 Research Track, Cycle 1

[中文说明](README_zh.md)

> **Repository Layout Note:** This release package lives under `acrl/` in the repository root. Unless noted otherwise, run all commands below from inside `acrl/` (`cd acrl`).

## Abstract

Reinforcement learning (RL) has shown promise for Coverage Path Planning (CPP), yet existing methods often rely on manually designed or unstructured task distributions, limiting efficient learning under structured, multi-dimensional task variation. This challenge is central to real-world CPP, where irregular workspace geometry and dynamic environmental influences jointly affect task difficulty and effective coverage behavior. We study Complex Coverage Path Planning (CCPP) as a structured task family and formulate it as a Contextual Markov Decision Process (CMDP). We introduce Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC) to organize geometry- and dynamics-induced variation into a two-dimensional context space. Based on this space, we propose Adaptive Curriculum Reinforcement Learning (ACRL), a structured multi-context RL framework that trains a unified policy via validation-gated curriculum progression. ACRL combines coverage- and environment-aware representations with Cluster-Routed Action Experts (CRAE) for adaptive behavior across contexts. Experiments show that ACRL outperforms strong heuristic and RL baselines across complexity regions. Further analyses reveal adaptive coverage behaviors across the context space. Our study suggests that task factors shaping learning difficulty and effective solution strategies can provide inductive biases for RL over complex tasks, guiding both curriculum design and policy adaptation.

## Files

| File | Description |
|---|---|
| `acrl/complexity.py` | Computes Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC), and normalizes them to `[0, 8]`. |
| `acrl/generator.py` | Generates CCPP instances via multi-octave Perlin noise, iterative morphology for TBC matching, and 3D Perlin flow for SHC matching. |
| `acrl/env.py` | `CCPPEnv`: Gym environment with PAR observations, recursive path memory, reward shaping, and energy cost model. |
| `acrl/network.py` | `ContextAwareEncoder` (PAR + EAFE) and `ClusterRoutedActionExperts` (CRAE). |
| `acrl/policy.py` | `ACRLPolicy` and `ACRLActor` for Soft Actor-Critic (SAC). |
| `acrl/curriculum.py` | Instance pools (`InstancePool`) and validation-gated 8-stage curriculum callback with stage-wise CRAE router refresh. |
| `generate_datasets.py` | Generates disjoint train / validation / test synthetic CCPP instance pools. |
| `train.py` | SAC + ACRL training entry point (supports `--smoke` mode and `--dataset_dir`). |
| `eval.py` | Evaluates a trained checkpoint directory (`C90`, `C95`, failure rates, CRAE expert utilization). |
| `verify_convergence.py` | Plots training curves and summarizes convergence metrics from `episodes.csv` / `metrics.csv`. |
| `tests/` | Unit tests (`pytest`). |
| `configs/paper_dataset/` | Calibration metadata (`normalizer.json`, `dataset_manifest.json`) and `dataset_overview.png` for the synthetic dataset (binary `.npz` pools excluded from git; see below). |
| `requirements.txt` | Python dependencies (`gym==0.21.0`, `stable-baselines3==1.6.2`, `torch>=1.13.1`, `numpy<2.0`). |

## Availability of Datasets, Checkpoints, and Paper Results

- **Pre-generated dataset pools (`configs/paper_dataset/*.npz`) are excluded from git:** The 24 stage files (`stage_{1..8}_{train,val,test}.npz`, ~219 MB total) are omitted from version control. Note that `InstancePool.save` stores pickled Python dictionaries inside `.npy` object arrays with a `.npz` filename extension (`allow_pickle=True`). These files are **synthetic input CCPP instance pools** (workspace masks and flow fields), **not** trained weights or experimental results.
- **How to regenerate the dataset locally:** Only `normalizer.json`, `dataset_manifest.json`, and `dataset_overview.png` are included in git. Once dependencies are installed, regenerate the `96x96` pools matching `dataset_manifest.json` via:
  ```bash
  python generate_datasets.py \
    --output_dir configs/paper_dataset \
    --map_size 96 --h_omega 12 \
    --train_n 16 --val_n 8 --test_n 8 \
    --seed 42 --normalizer configs/paper_dataset/normalizer.json
  ```
  For paper-resolution `128x128` instances, pass `--map_size 128 --h_omega 16`.
- **Unavailable artifacts in this release:** Pre-trained model checkpoints (`agent.zip`), full 8M-step training logs, baseline implementations (`BCD`, `BCD-A`, `TSP`, `RL-CPP`, `RL-CPP-A`, `MHA-CPP-A`), and raw paper rollout tables are **not included / currently unavailable** in this repository.

## Actual Usage

Python 3.9 or 3.10 is recommended (required for `gym==0.21.0`, `stable-baselines3==1.6.2`, and `numpy<2.0`).

```bash
cd acrl

# 1. Install dependencies (in a Python 3.9 / 3.10 environment)
pip install -r requirements.txt

# 2. Run unit tests (or from repo root: pytest acrl/tests)
pytest

# 3. Quick end-to-end smoke run (8,000 steps, 96x96 maps, online pools)
python train.py --smoke --logdir runs/smoke

# 4. (Optional) Regenerate dataset pools and train on them
python generate_datasets.py --output_dir configs/paper_dataset --map_size 96 --h_omega 12 --train_n 16 --val_n 8 --test_n 8 --seed 42 --normalizer configs/paper_dataset/normalizer.json
python train.py --dataset_dir configs/paper_dataset --logdir runs/acrl_dataset

# 5. Full-scale online training (8M steps, 128x128 maps)
python train.py --logdir runs/acrl_full

# 6. Evaluate a run directory (must contain agent.zip and env_parameters.json)
python eval.py --load runs/acrl_dataset --dataset_dir configs/paper_dataset --regions 2,5,8 --n_test 8

# 7. Summarize and plot convergence curves
python verify_convergence.py --run_dir runs/acrl_dataset
```

## Known Differences vs. Paper (`ACRL_Arxiv.pdf`)

Users reproducing results from the paper should note the following differences in this standalone codebase:

1. **Resolution & split sizes:** `generate_datasets.py` defaults to `--map_size 96 --h_omega 12` (`train_n=16, val_n=8, test_n=8`, matching `configs/paper_dataset/dataset_manifest.json`). Passing `--dataset_dir configs/paper_dataset` to `train.py` trains at `96x96` on those fixed pools. The paper runs at `128x128` (`train.py` default without `--dataset_dir`), samples training/validation instances online (`10` validation instances in Table 11), and evaluates `50` held-out test instances per region across `5` independent seeds (Section 5.1).
2. **Curriculum progression & rollback:** Paper Table 11 and Eq. (6) specify `E_val=20,000` steps, `10` validation instances, EMA decay `beta=0.9`, plateau patience `k=5` consecutive validations (`|eta| < delta`), stage validation limit `J_max=50`, `delta_rb=10%` rollback to the stage-best checkpoint, and warm-started K-means refitting. In `train.py` and `acrl/curriculum.py`, defaults are `eval_freq=5,000`, `n_eval_episodes=5`, `ema_decay=0.50`, `min_stage_steps=10,000`, using a single-check non-regression gate (`0 <= eta < delta`) without patience `k`, `J_max`, rollback, or K-means warm-start.
3. **Evaluation scope:** `eval.py` reports `C90`, `C95`, failure rates, and CRAE expert utilization; `C99`, failure-penalized `C90`, and heuristic/RL baselines are not implemented in this package.

## Verification Status

Before publishing this repository, only static validation was possible in the preparation environment (macOS without `torch`, `stable-baselines3`, `gym`, `opencv-python`, `scikit-image`, `matplotlib`, or `Pillow`):
- **Verified:** Python syntax parsing across all `.py` files, JSON validity of metadata files, Linux case-sensitive test import paths (`from acrl...` via `tests/conftest.py`), and git ignore rules excluding legacy files and `.npz` binary datasets.
- **Not executed in the preparation environment:** `pytest` suite, `generate_datasets.py`, `train.py` (`--smoke` or 8M), `eval.py`, and `verify_convergence.py` require installing `requirements.txt` in a Python 3.9/3.10 runtime.

## Citation

```bibtex
@inproceedings{li2027acrl,
  title     = {ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning},
  author    = {Li, Jingwen and Liu, Yizhou and Ma, Yining and Zhou, Jianan and Zheng, Qinmin and Cao, Zhiguang},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027},
  note      = {Research Track, Cycle 1}
}
```
