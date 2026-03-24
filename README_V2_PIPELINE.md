# AnimalCLEF 2026 Re-ID: Prototype-EMA + Constrained Hierarchical Clustering (V2)

本仓库已新增模块路径 `AnimalCLEF/v2/`，将原始 `train_common_v2.py` 逻辑封装为模块化包，并新增独立 CLI 脚本 `AnimalCLEF/v2/cli.py`。

当前 V2 工程拆分（便于后续模型融合/外源模型接入）：

- `v2/config.py`: 训练参数定义与数据集级配置常量
- `v2/utils.py`: 参数解析、JSON dump、eps 选择等通用工具
- `v2/models.py`: 编码器构建与 backbone freeze/lazy-proj 逻辑
- `v2/datasets.py`: 数据集封装、采样器、数据划分与 embedding 抽取
- `v2/memory.py`: PrototypeMemory（原型 EMA）
- `v2/losses.py`: ProtoNCE 损失
- `v2/clustering.py`: 受约束层次聚类与 Query Expansion
- `v2/validation.py`: 统一验证指标、eps/k 调参
- `v2/training.py`: 训练主流程与 test clustering 产出
- `v2/pipeline.py`: 兼容入口（仅重导出，保持调用方式稳定）

新训练入口（推荐）：
```bash
bash scripts/train_v2.sh SalamanderID2025 /data2/CL/AnimalCLEF/animal-clef-2026 /data2/CL/AnimalCLEF/experiment_v2
```

旧路径兼容入口：`train_salamander_v2.py` 等

这是一个基于 `Prototype-EMA` 训练与 `受约束层次聚类` 推理的二代 (V2) 实验流水线。相比于 V1 的 `Supervised-Contrastive + Pool` 方案，V2 旨在解决大规模单样本 ID 导致的训练不稳定问题，并统一了 "Lookup" (已知类识别) 与 "Discovery" (新个体发现) 的逻辑框架。

---

## 一、 算法核心思想 (The "Unified" Paradigm)

V2 不再将任务机械地分为“先匹配、后聚类”两个阶段。
*   **训练侧**：利用 **Prototype (原型)** 作为所有已知个体的“质心”，通过 EMA 动态更新，保证即使是只有一个样本的 ID 也能获得稳定的监督信号。
*   **推理侧**：将“已知类原型”与“测试样本”视为平等的图节点，执行**受约束的层次聚类 (Constrained Hierarchical Clustering)**。只有当两个簇包含不同的已知类原型时，才禁止合并；否则，根据余弦相似度由高到低自动聚合。

---

## 二、 训练阶段实现 (Training Strategy)

### 2.1 原型更新 (Prototype EMA)
放弃了维护昂贵的负样本池 (`EmbeddingPool`)，转而使用 `PrototypeMemory`：
- **动态维护**：对 batch 内的特征 $f_i$，利用其标签 $y_i$ 对应的内存位置进行 EMA 更新：
  $p_y \leftarrow m \cdot p_y + (1 - m) \cdot \text{batch\_mean}(f_i)$
- **稳定性**：通过 $L_2$ 归一化确保所有原型在超球面上均匀分布。

### 2.2 损失函数 (Loss Functions)
- **ProtoNCE (Primary)**：样本与所有已知类原型进行对比。
  $L = -\log \frac{\exp(\text{sim}(f_j, p_{y_j}) / \tau)}{\sum_{k} \exp(\text{sim}(f_j, p_k) / \tau)}$
- **优势**：
  1. 解决了 V1 中单样本 ID 在 batch 内找不到正样本对 (`pos_count=0`) 导致损失失效的问题。
  2. 原型作为“锚点”，天然提供了全局对比。

---

## 三、 推理与聚类 (Inference & Clustering)

### 3.1 受约束层次聚类 (Constrained HC)
实现了一个基于 **Union-Find** 的单连接 (Single-Link) 近似算法，核心逻辑位于 `run_constrained_hclust`：
1.  **相似度排序**：计算 `[Prototypes, Test_Features]` 的全量相似度矩阵，将所有边按相似度 from 高 to 低排序。
2.  **受限合并 (Cannot-Link)**：
    - 遍历排序后的边：如果边连接的两个簇 A 和 B 分别属于两个**不同**的已知 ID 原型，则拦截 (Skip) 合并。
    - 否则执行 `union`。
3.  **就近分配**：由于排序的存在，测试样本会优先合并到与之最相似的已知类原型所在的簇中。

### 3.2 发现模式 (Discovery Mode)
- 如果一个最终聚类簇不包含任何已知类原型，则将其分配为一个新的 **Discovery ID**。
- 支持 **Query Expansion (QE)**：在聚类前对特征进行 K-NN 邻域平滑，增强特征在流形空间的一致性。

---

## 四、 调优与评估逻辑 (V2 Tuning)

### 4.1 训练中验证 (Val-Gap)
- 计算验证集样本在不同 `eps` 下的 **Adjusted Rand Index (ARI)**。
- 采用 **Mean@3eps**：取候选 `eps` 列表的 1/4, 2/4, 3/4 三个分位点的 ARI 平均值，作为模型选择的指标，防止过拟合于某一个特定阈值。

### 4.2 最终调参：20% Masking 策略
为了在全是已知 ID 的采样集中模拟测试集的“发现新类”环境：
1.  随机**抹除**训练集中 20% 个体的 Prototype ID 约束（使其看起来像未知个体）。
2.  在这种环境下搜索最佳 `eps`。
3.  **原理**：如果 `eps` 设置过大，这些被掩膜 ID 样本会错误地合并到邻近的 anchor 簇或互相合并，导致 ARI 骤降。这能帮助我们选出保护“个体独立性”的最佳阈值。

---

## 五、 代码映射手册

| 模块 | 对应函数/类 |
| :--- | :--- |
| **原型管理** | `PrototypeMemory` (EMA 更新逻辑) |
| **训练损失** | `proto_nce_loss` |
| **聚类引擎** | `run_constrained_hclust` & `_constrained_union_find_clustering` |
| **阈值映射** | `eps_to_similarity_threshold` (Mapping: `1.0 - eps`) |
| **多点验证** | `compute_unified_val_gap_multi` |
| **伪发现搜索**| `tune_eps_from_validation` (支持 `mask_ratio=0.2`) |

---

## 六、 快速启动 (Usage)

```bash
# 执行 V2 训练 (以 Lynx 为例)
python train_lynx_v2.py \
    --lr 1e-4 \
    --ema-momentum 0.95 \
    --eps-candidates "0.1,0.15,0.2,0.25,0.3" \
    --qe-k-candidates "3,5,10" \
    --out-dir ./experiment_v2
```

> **Note for Team**: V2 的 `eps` 语义与 DBSCAN 保持一致：`eps` 越大，聚类越激进（合并越多）。通常最佳 `eps` 落在 `0.15~0.25` 范围内。
