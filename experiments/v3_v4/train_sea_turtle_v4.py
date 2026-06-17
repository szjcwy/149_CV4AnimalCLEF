"""Train the SeaTurtleID2022 encoder with the v4 discovery pipeline."""
# nohup python -u train_sea_turtle_v4.py > ./log/sea_turtle_v4_1.log 2>&1 &

import argparse

from train_common_v4 import add_common_args, run_dataset_training


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SeaTurtleID2022 encoder (v4 discovery)')
    add_common_args(parser)
    default_lr_grid = [1e-5, 5e-5, 1e-4]
    default_eps = [0.20, 0.25, 0.30, 0.35, 0.40]
    parser.set_defaults(
        batch_size=16,
        epochs=40,
        lr=5e-5,
        lr_grid=','.join(str(v) for v in default_lr_grid),
        eps_candidates=','.join(str(v) for v in default_eps),
        temperature=0.1,
        ema_momentum=0.95,
        weight_decay=1e-4,
        embedding_dim=256,
        gem_p=1.0,
        eval_batch_size=64,
        val_every=10,
        log_every=5,
        k=2,
        device='cuda:0',
        backbone_freeze_epochs=10,
        qe_k_candidates='0,2',
        qe_alpha=0.5,
        rerank_backend='aliked_lightglue',
        rerank_topk=20,
        rerank_alpha_ss=0.08,
        rerank_min_matches=12,
        rerank_image_size=512,
        residual_mutual_topk=10,
        residual_min_sim=0.04,
        graph_min_confidence=0.16,
        learn_edge_scorer=True,
        edge_scorer_max_pairs=60000,
        edge_scorer_min_positive_pairs=64,
        edge_scorer_blend=0.50,
        recip_only_threshold_bonus=0.08,
        hybrid_prototype_route=True,
        hybrid_prototype_threshold=0.72,
        hybrid_prototype_margin=0.10,
        hybrid_prototype_rescue_threshold=0.76,
        hybrid_prototype_rescue_margin=0.12,
        hybrid_prototype_rescue_max_size=3,
        v4_edge_debug_json=True,
        log_val_edge_detail=False,
        discovery_cluster_backend='hclust',
        discovery_cluster_backend_grid='hclust,connected_components',
        discovery_max_largest_cluster_ratio=0.25,
        discovery_max_giant_component_ratio=0.35,
        discovery_warn_largest_cluster_ratio=0.15,
        disable_tqdm=False,
    )
    args = parser.parse_args()
    run_dataset_training(
        args,
        dataset_name='SeaTurtleID2022',
        input_size=384,
        lr_defaults=default_lr_grid,
        eps_defaults=default_eps,
    )


if __name__ == '__main__':
    main()
