# 项目总览总结（截至 2026-04-25）

## 1. 项目任务与最终状态

这是一个 `AnimalCLEF 2026` 细粒度野生动物个体重识别 / 个体发现项目。核心任务不是简单分类，而是：

- 对测试集图片按“个体”进行聚类。
- 对已知个体与未知新个体同时处理。
- 最终输出四个物种的统一 submission：
  - `LynxID2025`
  - `SalamanderID2025`
  - `SeaTurtleID2022`
  - `TexasHornedLizards`

比赛评价指标是 `ARI`，因此项目的根本目标一直不是单张图检索分数，而是：

- 减少过并：不同个体被合在一起。
- 减少过切：同一个体被拆成多个簇。
- 控制 `singleton_ratio / largest_ratio / giant_component_ratio`。

截至当前，项目的最终线上最好分数为：

- `0.40539`
- 文件：[submission_lynx_louvainsplit_mid_excltop5.csv](/root/autodl-tmp/wild/runs/candidates/lynx_louvainsplit_mid_excltop5/submission_lynx_louvainsplit_mid_excltop5.csv:1)

最后一次 `PairMatchNet v2` 校准修补实验已经失败，项目目前冻结在 `0.40539`。

---

## 2. 数据、输入与竞赛设定

数据与竞赛说明来自：

- [Overview.md](/root/autodl-tmp/wild/Overview.md:1)
- [Dataset.md](/root/autodl-tmp/wild/Dataset.md:1)

数据特点：

- `Lynx / Salamander / SeaTurtle` 有训练身份库，但测试集包含已知个体和未知新个体。
- `TexasHornedLizards` 更偏 discovery 场景。
- metadata 包含：
  - `image_id`
  - `identity`
  - `path`
  - `date`
  - `orientation`
  - `species`
  - `split`
  - `dataset`

任务本质是：

- `lookup + discovery` 混合问题。
- 不是闭集分类。
- 不是单纯 re-ranking。
- 最终必须输出 per-image cluster label。

---

## 3. 代码主线的演化

### 3.1 早期通用训练线

来自：

- [README_TRAIN_COMMON.md](/root/autodl-tmp/wild/README_TRAIN_COMMON.md:1)
- [README_V2_PIPELINE.md](/root/autodl-tmp/wild/README_V2_PIPELINE.md:1)

早期主线经历了：

1. `train_common.py`
   - 以 lookup / discovery 两步法为核心。
   - 强调 `val_gap`、lookup F1 等训练期指标。
2. `v2`
   - 核心是 `Prototype EMA + Constrained Hierarchical Clustering`
   - 训练侧用 prototype memory
   - 推理侧用受约束层次聚类
3. `v3 / v3_new`
   - 引入更灵活的 encoder / ArcFace / Triplet / 多种训练辅助
4. `v4`
   - 项目主工作阶段
   - 重点从“统一 similarity + 一个聚类阈值”转向
     - edge evidence
     - graph gating
     - graph diagnostics
     - species-specific inference

### 3.2 v4 的核心思想

来自：

- [V4_TASK_ABSTRACT.md](/root/autodl-tmp/wild/V4_TASK_ABSTRACT.md:1)

`v4` 不再把问题看成“直接聚类 embedding”，而是：

1. 提取全局 embedding。
2. 可选加入 local rerank。
3. 构造 edge-level evidence。
4. 通过 graph gating 抑制坏边。
5. 再做 clustering、split、rescue、merge。

它试图优化的不是单一分数，而是一组结构量：

- `ARI_all`
- `singleton_ratio`
- `largest_cluster_ratio`
- `giant_component_ratio`
- `cluster_confidence`
- `cluster_margin`
- `nearest_other_centroid_sim_mean`
- `high_bridge_cluster_ratio_sim080`

---

## 4. 当前项目里实际用过的模型族

### 4.1 单图 encoder / backbone

从 [train_common_v3_new.py](/root/autodl-tmp/wild/train_common_v3_new.py:1162) 和 [train_common_v4.py](/root/autodl-tmp/wild/train_common_v4.py:1) 看，项目里实际使用过的主干包括：

- `BVRA/MegaDescriptor-L-384`
  - 主要用于 `Salamander / SeaTurtle`
- `conservationxlabs/miewid-msv3`
  - 主要用于 `Lynx / Texas`
- `miewid_msv3_multibranch`
  - Lynx 多分支版
- `miewid_msv3_partaware`
  - Lynx body-mid / part attention 版
- `miewid_msv3_flankpatch`
  - Lynx flank patch 分支版
- `efficientnetv2_rw_s.ra2_in1k`
  - 做过 A/B 替换和 feasibility test
- `efficientnetv2_rw_m`
  - 在 pair / verifier 相关路线中作为底层 backbone 形态出现

### 4.2 特殊结构

项目还做过以下更上游变体：

- `Salamander multi-branch encoder`
- `Salamander auxiliary attention`
- `orientation canonicalization`
- `preserve aspect ratio + pad-to-square`
- `Lynx part-aware encoder`
- `Lynx flank-patch encoder`
- `Lynx sidepair / side-specific graph pipeline`
- `Lynx PairMatchNet`
- `Salamander GeoAlign`
- `Salamander GeoMask 5-channel input`

### 4.3 Pair 模型

专门为 `Lynx` 做过两条 pair 线：

1. `lynx_pair_classifier_pipeline.py`
   - 用单图 encoder 抽特征
   - 构建 pair feature
   - 用 pair classifier 出 pair 概率图
2. `LynxPairMatchNet`
   - 文件：[models/lynx_pairmatch_net.py](/root/autodl-tmp/wild/models/lynx_pairmatch_net.py:1)
   - 双输入端到端结构
   - 含：
     - global branch
     - flank crop branch
     - cross attention
     - orientation token
     - diff / abs diff / product 融合头

---

## 5. 项目中实际用过的 loss

### 5.1 主线 metric losses

从 [train_common_v4.py](/root/autodl-tmp/wild/train_common_v4.py:1001) 和 [train_common_v3_new.py](/root/autodl-tmp/wild/train_common_v3_new.py:2646) 看，主要用过：

- `ProtoNCE`
  - 主损失
- `Supervised Contrastive Loss (SupCon)`
  - 辅助损失
- `Batch-hard Triplet Loss`
  - 可选辅助损失
- `ArcFace / SubCenterArcFace`
  - 更早期训练线上使用

项目后期 `v4` 的主公式基本是：

- `proto_weight * ProtoNCE`
- `+ supcon_weight * SupCon`
- `+ triplet_weight * Triplet`
- `+ salamander_orientation_align_weight * orientation alignment`

### 5.2 特定辅助项

还试过：

- `Salamander cross-orientation alignment loss`
- `patch consistency`
- `pair BCE / focal BCE`
- `margin ranking`（pair 方向）

### 5.3 对 loss 的最终结论

来自：

- [20260423_Lynx_loss归档与上游切换.md](/root/autodl-tmp/wild/20260423_Lynx_loss归档与上游切换.md:1)

对 `Lynx` 的明确结论是：

- `SupCon` 权重过大可能伤性能
- 小权重 `SupCon` / `Triplet` 在 scout 上有信号
- 但正式 `v4` 并没有把 `Lynx` 拉回旧 baseline
- 所以 loss 权重不是主瓶颈

项目后来不再把主要精力放在：

- 单独扫 `SupCon`
- 单独扫 `Triplet`
- 单独试 `head_only / last_stage / full_backbone`

---

## 6. 项目里实际用过的聚类与图后处理

### 6.1 基础 clustering backend

来自：

- [V4_TASK_ABSTRACT.md](/root/autodl-tmp/wild/V4_TASK_ABSTRACT.md:1)
- [train_common_v4.py](/root/autodl-tmp/wild/train_common_v4.py:2757)

实际用过：

- `hclust`
- `connected_components`
- `average_link`
- `hdbscan`
- `louvain`
- `leiden`

### 6.2 图后处理

项目实现并长期使用过：

- local rerank：`ALIKED + LightGlue`
- learned edge scorer
- graph gating
- large-cluster splitting
- small-cluster rescue
- micro-cluster merge
- hybrid prototype route
- prototype rescue
- pair-seed attach
- louvain split cc
- giant-cluster refine
- selective rewrite
- singleton attach
- small-cluster merge
- teacher pseudomix
- surrogate-guided candidate ranking

### 6.3 当前对聚类的最终认识

整个项目后期已经基本验证：

- 纯调 `eps / proto / rescue / split_large` 只能在局部微调
- 很难再给 `+0.02` 级别提升
- 线上收益更多取决于 embedding / pair score 的结构可用性

---

## 7. 当前最强线上方案到底是什么

从这些文档串起来看：

- [20260420计划.md](/root/autodl-tmp/wild/20260420计划.md:1)
- [20260424_Lynx_pairclassifier_cluster重构归档.md](/root/autodl-tmp/wild/20260424_Lynx_pairclassifier_cluster重构归档.md:1)
- [final_major_upgrade_summary.md](/root/autodl-tmp/wild/final_major_upgrade_summary.md:1)

项目的最终高分不是“一次端到端训练直接出的全新 submission”，而是一个逐步叠加的混合结果：

1. `Sea` 强基线先把全提交通道抬到 `0.40486`
   - 文件：`submission_sea_fusion_concat_w050_v2mix.csv`
2. `Lynx pair-classifier teacher` 小步替换到 `0.40497`
3. `Lynx louvainsplit teacher` 再到 `0.40499`
4. `Lynx louvainsplit_mid_excltop5` 中强度替换把分数推到 `0.40539`

所以项目最后的实际策略是：

- `Sea` 作为稳定底盘
- `Lynx` 作为主要增益来源
- `Salamander` 多轮尝试未形成新的线上主线
- `Texas` 主要作为 discovery-only 补全物种

---

## 8. 按物种总结当前做法

## 8.1 Lynx

### 现行主逻辑

- backbone 以 `miewid-msv3` 系列为核心
- 训练主线是 `ProtoNCE + SupCon (+ 可选 Triplet)`
- 推理主线一度是 `v4 graph pipeline`
- 后来最有效的是 `pair-classifier + louvain split + 中强度替换`

### 尝试过的上游方向

- gentler preprocessing
- metadata-aware sampling
- same-side / orientation-aware positive sampling
- multibranch
- partaware
- flankpatch
- patch verifier
- teacher pseudomix
- pair-classifier
- sidepair graph
- PairMatchNet
- adaptive graph from pairmatch
- isotonic calibrated tiny repair

### 最终结论

- `Lynx` 是整个项目里最能提供线上增益的物种
- 真正有效的是：
  - pair graph 更强
  - 中强度替换
  - 避开巨簇
- 但所有进一步的大改都没能超过 `0.40539`

## 8.2 Salamander

### 现行主逻辑

- backbone 以 `MegaDescriptor-L-384` 为主
- 强调：
  - orientation canonicalization
  - preserve aspect ratio
  - light augmentation
- `qe=1, no rerank` 一度是更稳的 inference-only 方向

### 尝试过的方向

- local matcher
- EfficientLoFTR
- foreground mask
- hand-crafted blotch descriptor
- DINO foreground
- EfficientNet backbone 替换
- multi-branch
- aux attention
- pair verifier
- learned edge scorer
- pseudo-label refine
- retrieval / QE sweep
- trainable fusion
- fused selective rewrite
- GeoAlign
- GeoMask

### 最终结论

- Salamander 的主矛盾不是单纯 backbone 不够强
- 而是：
  - 非刚体形变
  - 细长身体结构
  - 花纹空间对齐难
  - test 上极易过切或过并
- 后期的所有更激进上游改法都没有形成可替代主线

## 8.3 SeaTurtle

### 现行主逻辑

- `Sea` 是项目里最稳的物种
- 强线来自 fusion 路线
- 线上 `0.40486` 的主要底盘就是 Sea 强基线

### 尝试过的方向

- dual fusion
- concat fusion
- trainable fusion
- test-data aware calibration
- pair merge / attach / subset 搜索

### 最终结论

- `Sea` 不是后期主要增益瓶颈
- 项目后期策略一直是：
  - 尽量别破坏 Sea 强线
  - 用 Lynx 做增量冲分

## 8.4 TexasHornedLizards

### 现行主逻辑

- 主要作为 pure discovery baseline
- 使用：
  - `miewid-msv3`
  - `average_link`
  - 无 prototype route
  - 无 learned scorer

### 角色定位

- 不是主要冲分物种
- 更多是：
  - submission 补全物种
  - discovery-only 实验床

---

## 9. 所有 md 文档中的尝试方向与结论总表

下面按文件逐一归纳。

### 9.1 [20260417改进方向.md](/root/autodl-tmp/wild/20260417改进方向.md:1)

覆盖方向：

- `ALIKED + LightGlue`
- `EfficientLoFTR`
- `Salamander foreground + handmade descriptor`
- `Salamander foreground + local matcher`
- `DINO foreground`
- frozen backbone feasibility
- `Salamander orientation canonicalization`
- `preserve aspect ratio`
- `Salamander multi-branch`
- `aux attention`
- `pair verifier`
- pseudo refine
- retrieval benchmark
- QE sweep
- cluster-prototype rescue

关键结论：

- `ALIKED / LoFTR / DINO` 都没有成为主线
- `orientation canonicalization + aspect ratio` 是安全改动
- `Salamander multi-branch + aux attention` 激进版不稳
- `qe=1` 对 Salamander 比 `qe=2/3` 更稳
- pseudo refine 在 benchmark 有信号，但真实正式链路不承接
- `v2_all_mix_besthist = 0.38421` 是当时需要回归的强基线

### 9.2 [20260419_test_data_plan.md](/root/autodl-tmp/wild/20260419_test_data_plan.md:1)

覆盖方向：

- test-data-aware 评估
- Sea 双 backbone / fusion
- Salamander trainable fusion
- 图结构诊断

关键结论：

- `Sea` 离线提升明显，可支撑线上冲分
- `Salamander trainable fusion` 有方向信号，但 test 结构仍不稳
- 项目开始从“只看 held-out ARI”转向“同时看 test-aware 结构指标”

### 9.3 [20260420计划.md](/root/autodl-tmp/wild/20260420计划.md:1)

覆盖方向：

- 在 `0.40486` 强基线后重新排优先级
- 明确把主要火力转到 `Lynx`
- Sea 保守维护
- Salamander 不再重投入

关键结论：

- `0.40486` 已是强线
- `Lynx` 是最可能继续贡献主要增益的物种
- 项目目标从“乱试新 recipe”转为“稳底盘 + 定点突破”

### 9.4 [20260421归档与后续方向.md](/root/autodl-tmp/wild/20260421归档与后续方向.md:1)

覆盖方向：

- `Lynx` 微调线止损
- 切到更根本的改进层级
- selective rewrite / intersection-consensus refine 等

关键结论：

- 小参数和小微调边际收益已明显不够
- `Lynx` 必须做更上游改动

### 9.5 [20260422_Lynx更根本改进归档与新主线.md](/root/autodl-tmp/wild/20260422_Lynx更根本改进归档与新主线.md:1)

覆盖方向：

- `Lynx` 更根本改法
- orientation / flip / aspect
- teacher 覆盖
- ALIKED 恢复
- 上游建模重构

关键结论：

- `flip_left_to_right` 基本无效
- 需要更侧重真正的纹理 / 部件 / teacher 结构

### 9.6 [20260423_Lynx_loss归档与上游切换.md](/root/autodl-tmp/wild/20260423_Lynx_loss归档与上游切换.md:1)

覆盖方向：

- `ProtoNCE / SupCon / Triplet`
- `head_only / last_stage / full_backbone`

关键结论：

- loss 不是主瓶颈
- 后续切到 metadata-aware preprocessing / orientation-aware sampling

### 9.7 [20260423_Lynx_pairfirst方向归档.md](/root/autodl-tmp/wild/20260423_Lynx_pairfirst方向归档.md:1)

覆盖方向：

- pair-first 路线
- teacher pseudomix
- attachment stability

关键结论：

- pair-first 是真实正方向
- 但直接全替换结构风险很大

### 9.8 [20260423_Lynx_partaware上游scout归档.md](/root/autodl-tmp/wild/20260423_Lynx_partaware上游scout归档.md:1)

覆盖方向：

- `partaware` 上游 scout

关键结论：

- 相比旧 baseline 有小幅正信号
- 值得继续推进，但不是大突破

### 9.9 [20260424_Lynx_flankpatch_patchverifier归档.md](/root/autodl-tmp/wild/20260424_Lynx_flankpatch_patchverifier归档.md:1)

覆盖方向：

- flank patch
- patch verifier

关键结论：

- held-out `ARI` 能提升
- 但图容易压成 giant component
- verifier 太重，不适合直接成为主线

### 9.10 [20260424_Lynx_pair_classifier_pipeline归档.md](/root/autodl-tmp/wild/20260424_Lynx_pair_classifier_pipeline归档.md:1)

覆盖方向：

- `lynx_pair_classifier_pipeline.py`

关键结论：

- `ARI_all` 从 `0.2741` 到 `0.33196`
- `pair-classifier` 成为 Lynx 最强新主线

### 9.11 [20260424_Lynx_pairclassifier_cluster重构归档.md](/root/autodl-tmp/wild/20260424_Lynx_pairclassifier_cluster重构归档.md:1)

覆盖方向：

- pair-classifier 后的聚类重构
- `pair_seed_attach`
- `louvain_split_cc`
- teacher pseudomix
- 中强度替换

关键结果：

- `pair_seed_attach` 失败
- `louvain_split_cc` held-out 从 `0.33196 -> 0.35705`
- `submission_lynx_pairclassifier_teacher_b2_t25_top01.csv = 0.40497`
- `submission_lynx_louvainsplit_teacher_b4_t28_top10best.csv = 0.40499`
- `submission_lynx_louvainsplit_mid_excltop5.csv = 0.40539`

这是项目最终线上突破的关键归档。

### 9.12 [20260424_Lynx_sidepair_backbone升级归档.md](/root/autodl-tmp/wild/20260424_Lynx_sidepair_backbone升级归档.md:1)

覆盖方向：

- sidepair / backbone 升级

关键结论：

- 三项 backbone 改动整体正向，但提升很小
- 不足以替代 pair-classifier 主线

### 9.13 [20260424_Lynx激进整替换提交通道归档.md](/root/autodl-tmp/wild/20260424_Lynx激进整替换提交通道归档.md:1)

覆盖方向：

- 激进整替换提交

关键结论：

- 激进整替换和大强度替换都显著掉分
- 说明 pair 线当前不能直接整条替掉线上主线

### 9.14 [20260425_Lynx_adaptive_graph_from_pairmatch归档.md](/root/autodl-tmp/wild/20260425_Lynx_adaptive_graph_from_pairmatch归档.md:1)

覆盖方向：

- 冻结 `PairMatchNet v2`
- adaptive graph reconstruction

关键结论：

- 修复了“全 singleton / 巨簇塌缩”
- 但 surrogate 明确为负
- 不建议提交

### 9.15 [final_major_upgrade_summary.md](/root/autodl-tmp/wild/final_major_upgrade_summary.md:1)

覆盖方向：

- Lynx PairMatchNet v1/v2
- Salamander GeoAlign
- Salamander GeoMask
- surrogate
- final calibrated repair

关键结论：

- `Lynx PairMatchNet v2` 有高 `AUC` 但低 `AP`
- `Salamander GeoAlign` 不可用
- `Salamander GeoMask` 只形成保守 side branch
- final calibrated repair `FAILED`

### 9.16 [pipeline_evolution_suggestions.md](/root/autodl-tmp/wild/pipeline_evolution_suggestions.md:1)

覆盖方向：

- 更合理的 validation metrics
- lookup + discovery 两步法建议
- workflow 建议

这是方法论文档，不是实验归档。

### 9.17 [README_TRAIN_COMMON.md](/root/autodl-tmp/wild/README_TRAIN_COMMON.md:1)、[README_V2_PIPELINE.md](/root/autodl-tmp/wild/README_V2_PIPELINE.md:1)、[V4_TASK_ABSTRACT.md](/root/autodl-tmp/wild/V4_TASK_ABSTRACT.md:1)

覆盖方向：

- 不同代 pipeline 的原理与代码映射

它们提供的是框架定义，不是实验结果。

---

## 10. 项目里明确停止推进的方向

综合所有归档，已经被明确判死或降级的方向包括：

- `ALIKED + LightGlue` 作为主局部匹配改进方向
- `EfficientLoFTR`
- `DINO foreground`
- `Salamander foreground + handmade descriptor`
- `foreground black-out + generic local matcher`
- `EfficientNet` 直接替换成 Salamander 主线 backbone
- `Lynx` 上单独扫 `SupCon / Triplet / freeze depth`
- 继续做 `pair_seed_attach` 这类硬规则聚类器
- `PairMatchNet v2` 直接全替换提交
- `Salamander GeoAlign` 端到端主线
- 在现有特征空间继续无止境扫 `eps/proto/rescue`

---

## 11. 整个项目最核心的经验教训

1. 线上增益不来自“单个 fancy 模块”，而来自稳底盘后做可控替换。
2. `Sea` 是底盘，`Lynx` 是增量来源，`Salamander` 是长期难点。
3. `Lynx` 的关键不在单图 embedding，而在 pair 结构与 cluster replacement。
4. `Salamander` 的关键不在 generic backbone，而在几何与花纹结构对齐，但这条线本次竞赛没有做成。
5. 高 offline 检索分数、甚至更高的 pair `AUC`，都不自动等价于线上更高 `ARI`。
6. 项目后期最有价值的能力不是再加一个模型，而是：
   - surrogate 排序
   - 结构指标诊断
   - 小规模可控替换

---

## 12. 最终结论

这个项目最终形成了非常清晰的结构：

- 任务：多物种动物个体发现式重识别聚类
- 目标：最大化 Kaggle `ARI`
- 主方法：从单图 embedding 逐步进化到 graph pipeline，再到 pair-classifier 驱动的 Lynx 局部替换
- 当前最强线上方案：`0.40539`
- 最终失败方向：
  - `PairMatchNet` 全替换
  - adaptive graph from pairmatch
  - calibrated repair
  - Salamander GeoAlign

项目的最终停止点可以概括为：

- `Sea` 已稳定
- `Lynx` 已被挖到当前最有效的 pair-classifier + 中强度替换方案
- `Salamander` 的更深层几何改革没有在竞赛窗口内落地成功
- 最后一轮校准修补仍然失败
- 因此项目冻结在 `0.40539`
