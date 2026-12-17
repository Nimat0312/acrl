# ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning

**作者**：Jingwen Li, Yizhou Liu, Yining Ma, Jianan Zhou, Qinmin Zheng, Zhiguang Cao  
**会议**：SIGKDD 2027 Research Track, Cycle 1

[English README](README.md)

> **目录说明**：当前代码发布包位于仓库根目录的 `acrl/` 子目录下。除非特别说明，以下命令均在 `acrl/` 目录内执行（`cd acrl`）。

## 论文摘要（Abstract）

Reinforcement learning (RL) has shown promise for Coverage Path Planning (CPP), yet existing methods often rely on manually designed or unstructured task distributions, limiting efficient learning under structured, multi-dimensional task variation. This challenge is central to real-world CPP, where irregular workspace geometry and dynamic environmental influences jointly affect task difficulty and effective coverage behavior. We study Complex Coverage Path Planning (CCPP) as a structured task family and formulate it as a Contextual Markov Decision Process (CMDP). We introduce Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC) to organize geometry- and dynamics-induced variation into a two-dimensional context space. Based on this space, we propose Adaptive Curriculum Reinforcement Learning (ACRL), a structured multi-context RL framework that trains a unified policy via validation-gated curriculum progression. ACRL combines coverage- and environment-aware representations with Cluster-Routed Action Experts (CRAE) for adaptive behavior across contexts. Experiments show that ACRL outperforms strong heuristic and RL baselines across complexity regions. Further analyses reveal adaptive coverage behaviors across the context space. Our study suggests that task factors shaping learning difficulty and effective solution strategies can provide inductive biases for RL over complex tasks, guiding both curriculum design and policy adaptation.

## 文件说明

| 文件 | 作用 |
|---|---|
| `acrl/complexity.py` | 计算拓扑分支复杂度（TBC）与时空异构复杂度（SHC），并归一化到 `[0, 8]`。 |
| `acrl/generator.py` | 基于多倍频 Perlin 噪声生成工作区，通过开/闭运算迭代匹配 TBC，并通过 3D Perlin 流场匹配 SHC。 |
| `acrl/env.py` | `CCPPEnv`：Gym 环境，提供 PAR 观测、递归路径记忆、奖励塑形与能耗模型。 |
| `acrl/network.py` | `ContextAwareEncoder`（PAR + EAFE）与 `ClusterRoutedActionExperts`（CRAE）。 |
| `acrl/policy.py` | 用于 Soft Actor-Critic（SAC）的 `ACRLPolicy` 与 `ACRLActor`。 |
| `acrl/curriculum.py` | 实例池（`InstancePool`）与 8 阶段验证门控课程回调，支持阶段切换时的 CRAE 路由刷新。 |
| `generate_datasets.py` | 生成互不重叠的合成训练集、验证集与测试集实例池。 |
| `train.py` | SAC + ACRL 训练入口脚本（支持 `--smoke` 与 `--dataset_dir`）。 |
| `eval.py` | 评估训练目录（需含 `agent.zip` 与 `env_parameters.json`），输出 $C_{90}$、$C_{95}$、失败率与专家利用率。 |
| `verify_convergence.py` | 从 `episodes.csv` / `metrics.csv` 绘制训练曲线并汇总收敛指标。 |
| `tests/` | 单元测试（`pytest`）。 |
| `configs/paper_dataset/` | 合成数据集的归一化参数（`normalizer.json`）、统计清单（`dataset_manifest.json`）与总览图（`dataset_overview.png`）；二进制 `.npz` 文件已从 Git 排除。 |
| `requirements.txt` | Python 依赖清单（需 Python 3.9/3.10 配合 `gym==0.21.0`、`stable-baselines3==1.6.2`、`numpy<2.0`）。 |

## 数据与产物可用性说明

- **预生成 `.npz` 数据池已排除出 Git**：`configs/paper_dataset/stage_{1..8}_{train,val,test}.npz`（共 24 个文件，约 219 MB）未纳入版本控制。注意 `InstancePool.save` 实际通过 `np.save(..., allow_pickle=True)` 将 Python 字典以 pickle 对象数组形式写入 `.npz` 文件；这些文件属于**合成任务输入实例池**（地图与流场），**不是**模型权重或论文实验结果。
- **本地重新生成数据集**：仓库保留了 `normalizer.json`、`dataset_manifest.json` 与 `dataset_overview.png`。安装依赖后可按清单参数重新生成：
  ```bash
  python generate_datasets.py \
    --output_dir configs/paper_dataset \
    --map_size 96 --h_omega 12 \
    --train_n 16 --val_n 8 --test_n 8 \
    --seed 42 --normalizer configs/paper_dataset/normalizer.json
  ```
  如需论文默认的 `128x128` 分辨率，请传 `--map_size 128 --h_omega 16`。
- **当前不可用的内容**：预训练权重（`agent.zip`）、完整 800 万步训练日志、对比基线（`BCD`、`BCD-A`、`TSP`、`RL-CPP`、`RL-CPP-A`、`MHA-CPP-A`）及论文原始评测数据表均**未包含在当前仓库中**。

## 使用方法

推荐使用 Python 3.9 或 3.10：

```bash
cd acrl

# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行单元测试（或在仓库根目录执行 pytest acrl/tests）
pytest

# 3. 快速冒烟训练（8,000 步，96x96 地图）
python train.py --smoke --logdir runs/smoke

# 4. 生成数据集并训练（或直接不带 --dataset_dir 进行 128x128 在线训练）
python generate_datasets.py --output_dir configs/paper_dataset --map_size 96 --h_omega 12 --train_n 16 --val_n 8 --test_n 8 --seed 42 --normalizer configs/paper_dataset/normalizer.json
python train.py --dataset_dir configs/paper_dataset --logdir runs/acrl_dataset

# 5. 评估（目录内需含 agent.zip 与 env_parameters.json）
python eval.py --load runs/acrl_dataset --dataset_dir configs/paper_dataset --regions 2,5,8 --n_test 8

# 6. 绘制收敛曲线
python verify_convergence.py --run_dir runs/acrl_dataset
```

## 与论文（`ACRL_Arxiv.pdf`）的已知差异与验证边界

- **分辨率与样本规模**：`generate_datasets.py` 与 `dataset_manifest.json` 默认 `map_size=96, h_omega=12, train_n=16, val_n=8, test_n=8`；论文实验采用 `128x128` 分辨率、在线生成训练实例、10 个验证实例与每区 50 个测试实例（5 个独立随机种子）。
- **课程推进与回滚机制**：论文 Table 11 / Eq. (6) 为 `E_val=20,000`、`10` 验证实例、`beta=0.9`、`k=5` 连续平台期计数、`J_max=50`、`delta_rb=10%` 回滚与 K-means 热启动；当前 `train.py` / `acrl/curriculum.py` 默认 `eval_freq=5,000`、`n_eval_episodes=5`、`ema_decay=0.50`、`min_stage_steps=10,000`，且采用单步非退化判据（`0 <= eta < delta`），未实现 `k` 计数、`J_max`、权重回滚与中心热启动。
- **验证边界**：在当前准备环境（macOS，未安装 `torch`、`stable-baselines3`、`gym`、`opencv-python`、`scikit-image`、`matplotlib`、`Pillow`）中仅完成了代码语法检查、JSON 校验、Linux 大小写导入路径修复及 Git 忽略规则验证；`pytest`、数据集生成、训练与评估尚未在本地运行验证。

## 引用

```bibtex
@inproceedings{li2027acrl,
  title     = {ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning},
  author    = {Li, Jingwen and Liu, Yizhou and Ma, Yining and Zhou, Jianan and Zheng, Qinmin and Cao, Zhiguang},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027},
  note      = {Research Track, Cycle 1}
}
```
