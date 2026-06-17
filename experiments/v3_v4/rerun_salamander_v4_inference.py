"""Inference-only rerun for Salamander v4 from an existing checkpoint."""

from __future__ import annotations

import argparse
import os
from typing import Any, Mapping

import torch
from wildlife_datasets.datasets import AnimalCLEF2026

from local_rerank_v3 import LocalFeatureReranker
from train_common_v3_new import (
    PrototypeMemory,
    _ensure_lazy_projection,
    IdentityLabelEncoder,
    build_record_image_preprocess,
    configure_hf_endpoint,
    get_encoder_config_for_name,
    seed_everything,
)
from train_common_v4 import (
    _build_runtime_transform,
    _create_encoder_bundle,
    add_common_args,
    build_prototype_memory_from_cache,
    fit_embedding_fusion_state_from_cache,
    fit_linear_edge_scorer_from_cache,
    generate_test_clusters_pure_discovery,
    prepare_discovery_cache_from_dataset,
    split_train_cluster_val,
)


def _extract_state_dict(payload: Any) -> Mapping[str, Any]:
    if isinstance(payload, dict):
        if isinstance(payload.get('state_dict'), dict):
            return payload['state_dict']
        if isinstance(payload.get('state'), dict):
            return payload['state']
    return payload


def _candidate_run_dirs(source_run_dir: str) -> list[str]:
    source_run_dir = os.path.abspath(source_run_dir)
    preferred: list[str] = []
    try:
        entries = sorted(os.listdir(source_run_dir), reverse=True)
    except OSError:
        entries = []
    for entry in entries:
        run_dir = os.path.join(source_run_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        if os.path.isdir(os.path.join(run_dir, 'SalamanderID2025')):
            preferred.append(run_dir)
    preferred.append(source_run_dir)
    return preferred


def _resolve_source_checkpoint(source_run_dir: str, explicit_ckpt: str) -> str:
    if explicit_ckpt.strip():
        return explicit_ckpt.strip()
    for run_dir in _candidate_run_dirs(source_run_dir):
        dataset_dir = os.path.join(run_dir, 'SalamanderID2025')
        preferred = [
            os.path.join(dataset_dir, 'encoder_SalamanderID2025_discovery_fulltrain.pth'),
            os.path.join(dataset_dir, 'encoder_SalamanderID2025_discovery_bestsplit.pth'),
        ]
        for path in preferred:
            if os.path.exists(path):
                return path
    raise FileNotFoundError(f'No Salamander checkpoint found under {dataset_dir}')


def _resolve_source_proto(source_run_dir: str, explicit_proto: str) -> str:
    if explicit_proto.strip():
        return explicit_proto.strip()
    for run_dir in _candidate_run_dirs(source_run_dir):
        path = os.path.join(run_dir, 'SalamanderID2025', 'prototype_memory_SalamanderID2025_discovery_fulltrain.pth')
        if os.path.exists(path):
            return path
    return ''


def main() -> None:
    parser = argparse.ArgumentParser(description='Rerun Salamander v4 inference from an existing checkpoint')
    add_common_args(parser)
    parser.add_argument('--source-run-dir', type=str, default='./runs/v4')
    parser.add_argument('--source-ckpt', type=str, default='')
    parser.add_argument('--source-proto', type=str, default='')
    parser.add_argument('--qe-k', type=int, default=1)
    parser.add_argument('--eps', type=float, default=0.35)
    parser.add_argument('--cluster-backend', type=str, default='hclust', choices=['hclust', 'connected_components', 'average_link', 'hdbscan', 'louvain', 'leiden'])
    parser.set_defaults(
        root='./animal-clef-2026',
        out_dir='./runs/salamander_v4_inference_rerun',
        device='cuda:0',
        embedding_dim=256,
        encoder_backbone='megadescriptor_l_384',
        gem_p=1.0,
        canonicalize_orientation=True,
        preserve_aspect_ratio=True,
        salamander_multibranch=False,
        salamander_aux_attention=False,
        eval_batch_size=64,
        qe_alpha=0.5,
        rerank_backend='none',
        rerank_topk=20,
        rerank_alpha_ss=0.15,
        rerank_min_matches=16,
        rerank_image_size=512,
        residual_mutual_topk=20,
        residual_min_sim=0.05,
        graph_min_confidence=0.12,
        edge_feature_normalization='robust_quantile',
        edge_weight_global_strength=0.35,
        edge_weight_global_margin=0.25,
        edge_weight_reciprocal=0.20,
        edge_weight_local=0.20,
        local_gate_threshold=0.60,
        recip_only_threshold_bonus=0.08,
        recip_no_local_threshold_bonus=0.0,
        learn_edge_scorer=True,
        edge_scorer_max_pairs=60000,
        edge_scorer_min_positive_pairs=64,
        edge_scorer_blend=0.35,
        secondary_backbone='miewid_msv3',
        secondary_backbone_topk=20,
        secondary_backbone_batch_size=16,
        secondary_backbone_apply_preprocess=False,
        eval_hflip_tta=False,
        small_cluster_rescue=True,
        small_cluster_rescue_max_size=3,
        small_cluster_rescue_min_support_pairs=2,
        small_cluster_rescue_topk_pairs=6,
        small_cluster_rescue_threshold_delta=0.03,
        small_cluster_rescue_target_max_size=24,
        small_cluster_rescue_forbid_topk_largest=3,
        small_cluster_rescue_margin=0.02,
        small_cluster_rescue_conf_min=0.55,
        small_cluster_rescue_min_distinct_target_members=2,
        small_cluster_rescue_centroid_weight=0.22,
        small_cluster_rescue_centroid_min_sim=0.48,
        cluster_merge_average_link=True,
        cluster_merge_max_size=24,
        cluster_merge_min_support_pairs=2,
        cluster_merge_topk_pairs=6,
        cluster_merge_threshold_delta=0.03,
        split_large_clusters=True,
        split_large_cluster_ratio=0.12,
        split_large_cluster_min_size=64,
        split_large_cluster_threshold_delta=0.04,
        split_large_cluster_max_rounds=2,
        split_large_cluster_backend='louvain',
        discovery_hdbscan_min_cluster_size=2,
        discovery_hdbscan_min_samples=1,
        hybrid_prototype_route=True,
        hybrid_prototype_threshold=0.72,
        hybrid_prototype_margin=0.10,
        hybrid_prototype_rescue_threshold=0.76,
        hybrid_prototype_rescue_margin=0.12,
        hybrid_prototype_rescue_max_size=3,
        save_submission=True,
        export_large_clusters=True,
        export_large_cluster_min_size=20,
        export_large_cluster_topk=20,
        export_large_cluster_copy_images=True,
        v4_edge_debug_json=True,
        log_val_edge_detail=False,
    )
    args = parser.parse_args()

    args.device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    configure_hf_endpoint(getattr(args, 'hf_endpoint', None))
    seed_everything(int(args.seed))
    os.makedirs(args.out_dir, exist_ok=True)

    dataset_name = 'SalamanderID2025'
    dataset_dir = os.path.join(args.out_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)

    source_ckpt = _resolve_source_checkpoint(str(args.source_run_dir), str(args.source_ckpt))
    source_proto = _resolve_source_proto(str(args.source_run_dir), str(args.source_proto))

    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    input_size, preprocess = get_encoder_config_for_name(dataset_name, backbone_variant=str(args.encoder_backbone))
    eval_transform = _build_runtime_transform(
        args,
        int(input_size),
        is_training=False,
        mean=tuple(float(x) for x in preprocess.get('mean', (0.485, 0.456, 0.406))),
        std=tuple(float(x) for x in preprocess.get('std', (0.229, 0.224, 0.225))),
    )
    image_preprocess = build_record_image_preprocess(
        dataset_name,
        canonicalize_orientation=bool(getattr(args, 'canonicalize_orientation', True)),
        preserve_aspect_ratio=bool(getattr(args, 'preserve_aspect_ratio', True)),
    )

    encoder, encoder_input_size, _ = _create_encoder_bundle(
        dataset_name,
        embedding_dim=int(args.embedding_dim),
        device='cpu',
        gem_p=float(args.gem_p),
        backbone_variant=str(args.encoder_backbone),
        salamander_multibranch=bool(getattr(args, 'salamander_multibranch', False)),
        salamander_aux_attention=bool(getattr(args, 'salamander_aux_attention', False)),
        salamander_aux_attention_weight=float(getattr(args, 'salamander_aux_attention_weight', 0.35)),
        salamander_stripe_parts=[2, 3, 4],
    )
    encoder.to(args.device)
    _ensure_lazy_projection(encoder, int(encoder_input_size), args.device)
    payload = torch.load(source_ckpt, map_location='cpu')
    encoder.load_state_dict(_extract_state_dict(payload), strict=True)
    encoder.eval()

    identity_encoder = IdentityLabelEncoder(dataset_full.metadata['identity'])
    train_split = dataset_full.get_subset(dataset_full.df['split'] == 'train')
    full_train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    embedding_fusion_state = None
    prototype_memory = None
    prototype_memory_fused = False
    if str(getattr(args, 'embedding_fusion_mode', 'none')).startswith('trainable_'):
        fusion_train_cache = prepare_discovery_cache_from_dataset(
            encoder=encoder,
            wl_dataset=full_train_ds,
            transform=eval_transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
            device=args.device,
            eval_batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            seed=int(args.seed),
            eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
            enable_salamander_pair_verifier=bool(getattr(args, 'salamander_pair_verifier', False)),
            salamander_pair_image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
            secondary_backbone=str(getattr(args, 'secondary_backbone', 'none')),
            secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
            secondary_backbone_batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
            secondary_backbone_apply_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
        )
        embedding_fusion_state = fit_embedding_fusion_state_from_cache(
            fusion_train_cache,
            mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
            secondary_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
            output_dim=int(args.embedding_dim),
            device=str(args.device),
            seed=int(args.seed),
            epochs=int(getattr(args, 'embedding_fusion_train_epochs', 40)),
            batch_size=int(getattr(args, 'embedding_fusion_train_batch_size', 256)),
            lr=float(getattr(args, 'embedding_fusion_train_lr', 5e-3)),
            weight_decay=float(getattr(args, 'embedding_fusion_train_weight_decay', 1e-4)),
            hidden_dim=int(getattr(args, 'embedding_fusion_hidden_dim', 512)),
            dropout=float(getattr(args, 'embedding_fusion_dropout', 0.0)),
            proto_weight=float(getattr(args, 'embedding_fusion_proto_weight', 1.0)),
            supcon_weight=float(getattr(args, 'embedding_fusion_supcon_weight', 0.25)),
            temperature=float(getattr(args, 'temperature', 0.1)),
            supcon_temperature=float(getattr(args, 'supcon_temperature', 0.1)),
            momentum=float(getattr(args, 'ema_momentum', 0.95)),
        )
        if embedding_fusion_state is None:
            raise RuntimeError('Failed to fit trainable Salamander embedding fusion state')
        prototype_memory = build_prototype_memory_from_cache(
            fusion_train_cache,
            device=str(args.device),
            momentum=float(getattr(args, 'ema_momentum', 0.95)),
            embedding_fusion_state=embedding_fusion_state,
            embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
            embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
        )
        prototype_memory_fused = prototype_memory is not None
        print(
            'Salamander inference rerun: fitted trainable fusion head'
            f' | mode={str(getattr(args, "embedding_fusion_mode", "none"))}'
            f' | weight={float(getattr(args, "embedding_fusion_weight", 0.5)):.2f}'
        )
    elif source_proto:
        prototype_memory = PrototypeMemory.from_state_dict(torch.load(source_proto, map_location='cpu'), device=args.device)
        print(f'Loaded prototype memory from {source_proto}')
    else:
        print('No saved Salamander prototype memory found; prototype route will remain inactive')

    learned_edge_scorer = None
    if bool(getattr(args, 'learn_edge_scorer', False)):
        _, val_ds, split_info = split_train_cluster_val(
            full_train_ds,
            float(args.val_frac),
            seed=int(args.seed),
            cap_per_identity=int(args.val_cluster_cap_per_identity),
            min_per_identity=int(args.val_cluster_min_per_identity),
        )
        scorer_cache = prepare_discovery_cache_from_dataset(
            encoder=encoder,
            wl_dataset=val_ds,
            transform=eval_transform,
            identity_encoder=identity_encoder,
            image_preprocess=image_preprocess,
            device=args.device,
            eval_batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            seed=int(args.seed),
            eval_hflip_tta=bool(getattr(args, 'eval_hflip_tta', False)),
            enable_salamander_pair_verifier=bool(getattr(args, 'salamander_pair_verifier', False)),
            salamander_pair_image_size=int(getattr(args, 'salamander_pair_image_size', 96)),
            secondary_backbone=str(getattr(args, 'secondary_backbone', 'none')),
            secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
            secondary_backbone_batch_size=int(getattr(args, 'secondary_backbone_batch_size', 16)),
            secondary_backbone_apply_preprocess=bool(getattr(args, 'secondary_backbone_apply_preprocess', False)),
        )
        if scorer_cache is not None:
            reranker = LocalFeatureReranker(
                root=args.root,
                device=args.device,
                backend=args.rerank_backend,
                image_size=int(args.rerank_image_size),
                min_matches=int(args.rerank_min_matches),
                disable_cache=bool(args.rerank_disable_cache),
            )
            learned_edge_scorer = fit_linear_edge_scorer_from_cache(
                cache=scorer_cache,
                qe_k=int(args.qe_k),
                qe_alpha=float(args.qe_alpha),
                reranker=reranker,
                rerank_topk=int(args.rerank_topk),
                rerank_alpha_ss=float(args.rerank_alpha_ss),
                residual_mutual_topk=int(args.residual_mutual_topk),
                graph_min_confidence=float(args.graph_min_confidence),
                edge_feature_normalization=str(args.edge_feature_normalization),
                edge_weight_global_strength=float(args.edge_weight_global_strength),
                edge_weight_global_margin=float(args.edge_weight_global_margin),
                edge_weight_reciprocal=float(args.edge_weight_reciprocal),
                edge_weight_local=float(args.edge_weight_local),
                local_gate_threshold=float(getattr(args, 'local_gate_threshold', 0.50)),
                recip_only_threshold_bonus=float(args.recip_only_threshold_bonus),
                recip_no_local_threshold_bonus=float(getattr(args, 'recip_no_local_threshold_bonus', 0.0)),
                edge_scorer_max_pairs=int(args.edge_scorer_max_pairs),
                edge_scorer_min_positive_pairs=int(args.edge_scorer_min_positive_pairs),
                salamander_pair_topk=int(getattr(args, 'salamander_pair_topk', 12)),
                secondary_backbone_topk=int(getattr(args, 'secondary_backbone_topk', 20)),
                embedding_postprocess=str(getattr(args, 'embedding_postprocess', 'none')),
                embedding_postprocess_dim=int(getattr(args, 'embedding_postprocess_dim', 0)),
                embedding_postprocess_reg=float(getattr(args, 'embedding_postprocess_reg', 1e-4)),
                embedding_fusion_mode=str(getattr(args, 'embedding_fusion_mode', 'none')),
                embedding_fusion_weight=float(getattr(args, 'embedding_fusion_weight', 0.5)),
                embedding_fusion_state=embedding_fusion_state,
            )
            print(
                f'Salamander inference rerun: fitted edge scorer on held-out train split '
                f'| target_samples={int(split_info.get("target_samples", 0))} '
                f'| pairs={int(learned_edge_scorer.get("train_pairs", 0)) if learned_edge_scorer is not None else 0}'
            )
        if learned_edge_scorer is None:
            print('Salamander inference rerun: failed to fit learned edge scorer; continuing without it')

    print(f'Salamander inference rerun: source_ckpt={source_ckpt}')
    print(
        f'Salamander inference rerun: qe_k={int(args.qe_k)} '
        f'| eps={float(args.eps):.3f} '
        f'| backend={args.cluster_backend} '
        f'| rerank_backend={args.rerank_backend}'
    )
    generate_test_clusters_pure_discovery(
        encoder=encoder,
        dataset_full=dataset_full,
        dataset_name=dataset_name,
        transform=eval_transform,
        args=args,
        cluster_eps=float(args.eps),
        qe_k=int(args.qe_k),
        cluster_backend=str(args.cluster_backend),
        learned_edge_scorer=learned_edge_scorer,
        prototype_memory=prototype_memory,
        embedding_fusion_state=embedding_fusion_state,
        prototype_memory_fused=bool(prototype_memory_fused),
        image_preprocess=image_preprocess,
    )


if __name__ == '__main__':
    main()
