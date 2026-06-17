"""Train the LynxID2025 encoder with the v4 edge-wise fusion pipeline."""
# nohup python -u train_lynx_v4.py > ./log/lynx_v4_1.log 2>&1 &

import argparse

from train_common_v4 import add_common_args, run_dataset_training


def main() -> None:
    parser = argparse.ArgumentParser(description='Train LynxID2025 encoder (v4 discovery)')
    add_common_args(parser)
    default_lr_grid = [1e-4, 5e-4, 1e-3]
    default_eps = [0.30, 0.40, 0.50]
    parser.set_defaults(
        batch_size=16,
        epochs=80,
        lr=1e-4,
        lr_grid=','.join(str(v) for v in default_lr_grid),
        eps_candidates=','.join(str(v) for v in default_eps),
        temperature=0.08,
        proto_weight=1.0,
        supcon_weight=0.35,
        ema_momentum=0.95,
        weight_decay=1e-4,
        embedding_dim=512,
        gem_p=1.0,
        eval_batch_size=256,
        val_every=10,
        log_every=5,
        k=2,
        device='cuda:0',
        backbone_freeze_epochs=10,
        encoder_backbone='miewid_msv3_multibranch',
        qe_k_candidates='2,3',
        qe_alpha=0.5,
        num_workers=8,
        aug_grayscale_prob=0.35,
        aug_blur_prob=0.25,
        aug_blur_kernel_size=5,
        aug_downsample_prob=0.35,
        aug_downsample_min_scale=0.45,
        aug_jpeg_prob=0.25,
        aug_jpeg_quality_min=30,
        aug_jpeg_quality_max=80,
        rerank_backend='aliked_lightglue',
        rerank_topk=20,
        rerank_alpha_ss=0.05,
        rerank_min_matches=12,
        rerank_image_size=512,
        residual_mutual_topk=0,
        residual_min_sim=0.10,
        graph_min_confidence=0.10,
        learn_edge_scorer=False,
        edge_scorer_max_pairs=60000,
        edge_scorer_min_positive_pairs=64,
        edge_scorer_blend=0.65,
        recip_only_threshold_bonus=0.10,
        recip_no_local_threshold_bonus=0.03,
        bridge_suppression_giant_ratio=0.28,
        bridge_suppression_threshold_penalty=0.08,
        bridge_suppression_overlap_max=0.18,
        small_cluster_rescue=True,
        small_cluster_rescue_max_size=1,
        small_cluster_rescue_min_support_pairs=1,
        small_cluster_rescue_topk_pairs=4,
        small_cluster_rescue_threshold_delta=0.02,
        small_cluster_rescue_target_max_size=32,
        small_cluster_rescue_forbid_topk_largest=3,
        small_cluster_rescue_margin=0.03,
        small_cluster_rescue_conf_min=0.60,
        small_cluster_rescue_min_distinct_target_members=2,
        hybrid_prototype_route=True,
        hybrid_prototype_threshold=0.74,
        hybrid_prototype_margin=0.14,
        hybrid_prototype_rescue_threshold=0.82,
        hybrid_prototype_rescue_margin=0.18,
        hybrid_prototype_rescue_max_size=3,
        v4_edge_debug_json=True,
        log_val_edge_detail=False,
        discovery_cluster_backend='louvain',
        discovery_cluster_backend_grid='louvain,leiden,hclust,connected_components',
        discovery_hdbscan_min_cluster_size=2,
        discovery_hdbscan_min_samples=1,
        discovery_max_largest_cluster_ratio=0.25,
        discovery_max_giant_component_ratio=0.25,
        discovery_warn_largest_cluster_ratio=0.15,
        disable_tqdm=False,
    )
    args = parser.parse_args()
    run_dataset_training(
        args,
        dataset_name='LynxID2025',
        input_size=512,
        lr_defaults=default_lr_grid,
        eps_defaults=default_eps,
    )


if __name__ == '__main__':
    main()
