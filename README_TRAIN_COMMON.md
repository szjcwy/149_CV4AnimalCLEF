# train_common.py 概览

此文件为 AnimalCLEF 项目的训练与评估共用工具集，提供模型构建、训练循环、评估指标、以及 lookup（检索）与 discovery（聚类）两阶段推断流程。

## 核心职责
- 创建并配置编码器（`create_encoder_for_name`）
- 训练相关工具：`EmbeddingPool`（负样本池）、`supervised_nce_loss`（对比损失）
- 验证与选择策略：`compute_lookup_results`, `compute_validation_metric`（val_gap）
- Discovery 流程：Query Expansion + DBSCAN （`generate_test_clusters`）

## 三个附属训练脚本
- `train_lynx.py`：针对 LynxID2025 数据集的训练入口，使用 `train_common.py` 提供的工具与默认超参。
- `train_salamander.py`：针对 SalamanderID2025（使用 MegaDescriptor）的训练入口，包含针对 backbone lr scaling 的特殊处理。
- `train_sea_turtle.py`：针对 SeaTurtleID2022 的训练脚本，流程与其他脚本类似但可能对输入大小和 GeM pooling 参数有不同配置。

## 关键评价与选择策略（简述）
- Lookup 阶段使用阈值 `lookup_threshold` 判断是否将样本匹配到已知 ID；统计 Precision/Recall/F1 与 accept_rate。
- Discovery 阶段使用 `val_gap = mean_pos - mean_hard_neg` 作为特征表示区分度代理指标。
- 最终选择最佳模型的策略：先按 `accept_rate >= 0.05` 过滤，再按 F1 取 Top-N（N = 5 * |lookup_grid|），在这些候选中选择 gap 最大者。

## 运行建议
- 先在一个短周期上跑一次训练并观察日志中的 `Val Gap`, `F1`, `Prec`, `Rec`，确认 `accept_rate` 与候选阈值分布合理后，再进行完整训练。

## 扩展与注意点
- `compute_validation_metric` 不会将单样本 ID 计入 `mean_pos`（因为没有同类的非自身对），若验证集中单样本占比较高，`val_gap` 的方差会增大，请参考项目 README 中的评估建议。
- 可考虑并列记录 class-wise median(mean_pos)、silhouette 或 ARI 以获得更全面的聚类质量视角。
