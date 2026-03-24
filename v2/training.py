import gc
import os
import random
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch import amp
from torch.utils.data import ConcatDataset, DataLoader
from wildlife_datasets.datasets import AnimalCLEF2026

from .clustering import run_constrained_hclust
from .config import MEGADESCRIPTOR_DATASETS
from .datasets import (
    IdentityLabelEncoder,
    WildlifeTorchDataset,
    build_transform,
    extract_embeddings,
    make_loader,
    make_train_loader,
    split_train_val,
)
from .losses import proto_nce_loss
from .memory import PrototypeMemory
from .models import (
    _ensure_lazy_projection,
    _extract_backbone_module,
    _set_requires_grad,
    create_encoder_for_name,
)
from .utils import (
    dump_training_args,
    eps_to_similarity_threshold,
    parse_float_list,
    select_eval_eps_triplet,
)
from .validation import (
    compute_unified_val_gap_multi,
    compute_val_known_proto_nce,
    tune_eps_from_validation,
)


def generate_test_clusters(
    encoder,
    dataset_full,
    dataset_name: str,
    transform,
    args,
    cluster_eps: float,
    k: int = 5,
    alpha: float = 0.5,
    prototype_memory: Optional[PrototypeMemory] = None,
) -> None:
    from .clustering import query_expansion

    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    if len(test_ds) == 0:
        print(f'  No test samples for {dataset_name}, skipping test clustering')
        return

    if prototype_memory is None:
        raise ValueError('generate_test_clusters requires prototype_memory in v2')
    proto, proto_labels = prototype_memory.normalized_prototypes()
    if proto.shape[0] == 0:
        print(f'  Warning: no initialized prototypes for {dataset_name}, all samples go discovery.')

    loader = make_loader(test_ds, transform, args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    test_feats_raw = extract_embeddings(encoder, loader, args.device)
    test_feats_qe = query_expansion(test_feats_raw, k=k, alpha=alpha)

    proto_np = proto.detach().cpu().numpy()
    n_proto = int(proto_np.shape[0])
    if n_proto > 0:
        all_nodes = np.vstack([proto_np, test_feats_qe])
        anchor_ids = np.concatenate([
            proto_labels.detach().cpu().numpy().astype(int),
            -np.ones((test_feats_qe.shape[0],), dtype=int),
        ])
    else:
        all_nodes = test_feats_qe
        anchor_ids = -np.ones((test_feats_qe.shape[0],), dtype=int)

    sim_all = all_nodes.dot(all_nodes.T)
    cluster_labels_all = run_constrained_hclust(
        sim_all,
        threshold=eps_to_similarity_threshold(cluster_eps),
        anchor_ids=anchor_ids,
    )
    sample_cluster_labels = cluster_labels_all[n_proto:] if n_proto > 0 else cluster_labels_all

    final_labels = [None] * len(test_ds)
    cluster_to_submission_id: Dict[int, int] = {}
    next_new_id = int(proto_labels.max().item()) + 1 if n_proto > 0 else 0
    unique_sample_clusters = np.unique(sample_cluster_labels)

    for c in unique_sample_clusters:
        c_int = int(c)
        if n_proto > 0:
            anchor_members = np.where(cluster_labels_all[:n_proto] == c_int)[0]
            if anchor_members.size > 0:
                anchor_label = int(proto_labels[int(anchor_members[0])].item())
                cluster_to_submission_id[c_int] = anchor_label
                continue
        cluster_to_submission_id[c_int] = next_new_id
        next_new_id += 1

    for i in range(len(test_ds)):
        cid = cluster_to_submission_id[int(sample_cluster_labels[i])]
        final_labels[i] = f'cluster_{dataset_name}_{cid}'

    print(
        f'  Unified constrained clustering: {len(test_ds)} samples -> '
        f'{len(unique_sample_clusters)} clusters (eps={cluster_eps:.3f}, qe_k={k}, qe_alpha={alpha})'
    )

    if args.save_submission:
        df = pd.DataFrame({'image_id': test_ds.metadata['image_id'].values, 'cluster': final_labels})
        fn = os.path.join(args.out_dir, f'submission_{dataset_name}_unified_hclust.csv')
        df.to_csv(fn, index=False)
        print(f'   Saved hybrid submission to {fn}')


def run_dataset_training(args, dataset_name: str, input_size: int, lr_defaults: Sequence[float], eps_defaults: Sequence[float]) -> None:
    device = args.device if args.device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.device = device
    os.makedirs(args.out_dir, exist_ok=True)
    dataset_dir = os.path.join(args.out_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)
    args.dataset_dir = dataset_dir
    argsdump_path = dump_training_args(args, dataset_dir, dataset_name, input_size, lr_defaults, eps_defaults)

    use_scaled_backbone_lr = dataset_name in MEGADESCRIPTOR_DATASETS
    print(f'Training {dataset_name} with device {device}')
    print(f'  Saved training args -> {argsdump_path}')
    dataset_full = AnimalCLEF2026(args.root, transform=None, load_label=True, factorize_label=True, check_files=False)
    identity_encoder = IdentityLabelEncoder(dataset_full.metadata['identity'])
    train_split = dataset_full.get_subset(dataset_full.df['split'] == 'train')
    train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    if len(train_ds) == 0:
        print(f'No training samples for {dataset_name}; aborting')
        return
    train_ds, val_known_ds, val_unknown_ds = split_train_val(train_ds, args.val_frac)

    lr_values = parse_float_list(args.lr_grid)
    if not lr_values:
        lr_values = [args.lr] if args.lr else []
    if not lr_values:
        lr_values = list(lr_defaults)

    eps_values = parse_float_list(args.eps_candidates)
    if not eps_values:
        eps_values = [float(v) for v in eps_defaults]
    eps_values = sorted(set(float(v) for v in eps_values))
    args.eps_candidates = ','.join(str(v) for v in eps_values)
    eval_eps_triplet = select_eval_eps_triplet(eps_values)
    eval_cluster_eps = eval_eps_triplet[len(eval_eps_triplet) // 2]
    print(f'  Eval eps triplet for model selection: {[round(x, 4) for x in eval_eps_triplet]}')
    qe_k_candidates = [int(x) for x in str(args.qe_k_candidates).split(',') if x.strip()]
    if not qe_k_candidates:
        qe_k_candidates = [0]
    eval_qe_k = int(qe_k_candidates[0])

    train_transform = build_transform(input_size, is_training=True)
    eval_transform = build_transform(input_size, is_training=False)
    val_known_loader = None
    val_unknown_loader = None
    val_all_loader = None
    val_known_torch = None
    val_unknown_torch = None
    if val_known_ds is not None and len(val_known_ds) > 0:
        val_known_ds.set_transform(None)
        val_known_torch = WildlifeTorchDataset(val_known_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_known_loader = DataLoader(val_known_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    if val_unknown_ds is not None and len(val_unknown_ds) > 0:
        val_unknown_ds.set_transform(None)
        val_unknown_torch = WildlifeTorchDataset(val_unknown_ds, transform=eval_transform, identity_encoder=identity_encoder)
        val_unknown_loader = DataLoader(val_unknown_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
    if val_known_torch is not None and val_unknown_torch is not None:
        val_all_loader = DataLoader(
            ConcatDataset([val_known_torch, val_unknown_torch]),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
    elif val_known_loader is not None:
        val_all_loader = val_known_loader
    elif val_unknown_loader is not None:
        val_all_loader = val_unknown_loader

    train_labels_for_proto = identity_encoder.encode_series(train_ds.metadata['identity'].fillna('').astype(str).tolist())
    active_train_labels = sorted(set(int(x) for x in train_labels_for_proto.tolist() if int(x) >= 0))

    best_lr: Optional[float] = None
    best_state_overall: Optional[dict] = None
    best_proto_state_overall: Optional[dict] = None
    best_epoch_overall: Optional[int] = None
    eval_records = []

    for lr in lr_values:
        print(f'Running epoch grid for lr={lr:.1e}')
        K = args.k
        P = max(1, args.batch_size // K)
        train_loader = make_train_loader(
            train_ds,
            train_transform,
            p=P,
            k=K,
            num_workers=args.num_workers,
            identity_encoder=identity_encoder,
        )
        encoder, encoder_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device='cpu', gem_p=args.gem_p)
        encoder.to(device)
        _ensure_lazy_projection(encoder, encoder_input_size, device)
        backbone_module = _extract_backbone_module(encoder)
        backbone_frozen = False
        if backbone_module is not None:
            _set_requires_grad(backbone_module, False)
            backbone_frozen = True
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, encoder.parameters()), lr=lr, weight_decay=args.weight_decay)
        scaler = amp.GradScaler(enabled=('cuda' in device and torch.cuda.is_available()))
        prototype_memory = PrototypeMemory(
            active_labels=active_train_labels,
            embedding_dim=args.embedding_dim,
            momentum=args.ema_momentum,
            device=device,
        )

        for epoch in range(1, args.epochs + 1):
            encoder.train()
            total_loss = 0.0
            total_proto_nce = 0.0
            n_batches = 0
            for imgs, labels in train_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                if scaler is not None:
                    with amp.autocast(device_type='cuda'):
                        emb = encoder(imgs)
                        prototype_memory.update(emb.detach(), labels)
                        loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory, temperature=args.temperature)
                        loss = loss_proto_nce
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    emb = encoder(imgs)
                    prototype_memory.update(emb.detach(), labels)
                    loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory, temperature=args.temperature)
                    loss = loss_proto_nce
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item()
                total_proto_nce += float(loss_proto_nce.item())
                n_batches += 1
            if epoch % args.log_every == 0 or epoch == args.epochs:
                avg_loss = total_loss / max(1, n_batches)
                avg_proto_nce = total_proto_nce / max(1, n_batches)
                print(f'  lr={lr:.1e} epoch {epoch}/{args.epochs} loss={avg_loss:.4f} ProtoNCE={avg_proto_nce:.4f}')
                if epoch % 5 == 0 or epoch == args.epochs:
                    val_gap, val_gap_per_eps = compute_unified_val_gap_multi(
                        encoder,
                        val_all_loader,
                        prototype_memory,
                        device,
                        cluster_eps_values=eval_eps_triplet,
                        qe_k=eval_qe_k,
                        qe_alpha=args.qe_alpha,
                    )
                    val_known_proto_nce = compute_val_known_proto_nce(
                        encoder,
                        val_known_loader,
                        prototype_memory,
                        device,
                        temperature=args.temperature,
                    )
                    if val_gap is not None:
                        state_cpu = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
                        proto_state_cpu = prototype_memory.state_dict()
                        print(
                            f'   ValGapMean@3eps(ARI): {val_gap:.4f} '
                            f'| valKnown ProtoNCE: {val_known_proto_nce if val_known_proto_nce is not None else float("nan"):.4f} '
                            f'| eval_eps_set: {[round(x, 3) for x in eval_eps_triplet]} '
                            f'| per_eps: {[round(val_gap_per_eps.get(float(x), float("nan")), 4) for x in eval_eps_triplet]} '
                            f'| eval_qe_k: {eval_qe_k} '
                            f'| Epoch {epoch}'
                        )
                        eval_records.append({
                            'lr': lr,
                            'epoch': epoch,
                            'val_gap': float(val_gap),
                            'val_gap_per_eps': {float(k): float(v) for k, v in val_gap_per_eps.items()},
                            'val_known_proto_nce': float(val_known_proto_nce if val_known_proto_nce is not None else np.nan),
                            'state': state_cpu,
                            'proto_state': proto_state_cpu,
                        })
            BACKBONE_FREEZE_EPOCHS = args.backbone_freeze_epochs
            if backbone_frozen and epoch == BACKBONE_FREEZE_EPOCHS:
                backbone_lr = 0.0
                if backbone_module is not None:
                    _set_requires_grad(backbone_module, True)
                    backbone_lr = 0.2 * lr if use_scaled_backbone_lr else lr
                    optimizer.add_param_group({'params': backbone_module.parameters(), 'lr': backbone_lr, 'weight_decay': args.weight_decay})
                prefix = '  ' if use_scaled_backbone_lr else '  (default) '
                print(f'{prefix}Unfroze backbone after {BACKBONE_FREEZE_EPOCHS} epochs (backbone_lr={backbone_lr:.1e})')
                backbone_frozen = False
        encoder.cpu()
        del encoder
        del optimizer
        if scaler is not None:
            del scaler
        del prototype_memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not eval_records:
        print(f'No evaluation records found for {dataset_name}; skipping')
        return

    eval_records.sort(key=lambda x: x['val_gap'], reverse=True)
    best_record = eval_records[0]

    best_lr = best_record['lr']
    best_epoch_overall = best_record['epoch']
    best_state_overall = best_record['state']
    best_proto_state_overall = best_record['proto_state']

    print('  Selection Strategy: Best unified ValGap(ARI)')
    print(
        f'  Overall Best -> LR: {best_lr:.1e}, Epoch: {best_epoch_overall}, '
        f'ValGapMean@3eps(ARI): {best_record["val_gap"]:.4f}, '
        f'valKnown ProtoNCE: {best_record["val_known_proto_nce"]:.4f}'
    )

    best_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_best.pth')
    torch.save(best_state_overall, best_model_path)

    encoder_best, encoder_best_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device=device, gem_p=args.gem_p)
    _ensure_lazy_projection(encoder_best, encoder_best_input_size, device)
    encoder_best.load_state_dict(best_state_overall)
    prototype_memory_best = PrototypeMemory.from_state_dict(best_proto_state_overall, device=device)

    best_eps = float(eval_cluster_eps)
    best_k = int(eval_qe_k)
    print(f'  Deferred eps tuning to final stage (init eps={best_eps:.3f}, k={best_k})')

    final_epochs = int(best_epoch_overall)
    full_train_ds = train_split.get_subset(train_split.df['dataset'] == dataset_name)
    K_final, P_final = args.k, max(1, args.batch_size // args.k)
    final_loader = make_train_loader(
        full_train_ds,
        train_transform,
        p=P_final,
        k=K_final,
        num_workers=args.num_workers,
        identity_encoder=identity_encoder,
    )
    final_encoder, final_encoder_input_size = create_encoder_for_name(dataset_name, embedding_dim=args.embedding_dim, device='cpu', gem_p=args.gem_p)
    final_encoder.to(device)
    _ensure_lazy_projection(final_encoder, final_encoder_input_size, device)

    final_backbone = _extract_backbone_module(final_encoder)
    final_backbone_frozen = False
    if final_backbone is not None:
        _set_requires_grad(final_backbone, False)
        final_backbone_frozen = True

    final_optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, final_encoder.parameters()),
        lr=best_lr if best_lr is not None else args.lr,
        weight_decay=args.weight_decay,
    )
    final_scaler = amp.GradScaler(enabled=('cuda' in device and torch.cuda.is_available()))
    full_train_labels_for_proto = identity_encoder.encode_series(full_train_ds.metadata['identity'].fillna('').astype(str).tolist())
    full_active_train_labels = sorted(set(int(x) for x in full_train_labels_for_proto.tolist() if int(x) >= 0))
    prototype_memory_final = PrototypeMemory(
        active_labels=full_active_train_labels,
        embedding_dim=args.embedding_dim,
        momentum=args.ema_momentum,
        device=device,
    )
    print(f'  Re-training on full train set for {final_epochs} epochs with lr={best_lr:.1e}')
    for epoch in range(1, final_epochs + 1):
        final_encoder.train()
        total_loss = 0.0
        total_proto_nce = 0.0
        n_batches = 0
        for imgs, labels in final_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            final_optimizer.zero_grad()
            if final_scaler is not None:
                with amp.autocast(device_type='cuda'):
                    emb = final_encoder(imgs)
                    prototype_memory_final.update(emb.detach(), labels)
                    loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory_final, temperature=args.temperature)
                    loss = loss_proto_nce
                final_scaler.scale(loss).backward()
                final_scaler.step(final_optimizer)
                final_scaler.update()
            else:
                emb = final_encoder(imgs)
                prototype_memory_final.update(emb.detach(), labels)
                loss_proto_nce = proto_nce_loss(emb, labels, prototype_memory_final, temperature=args.temperature)
                loss = loss_proto_nce
                loss.backward()
                final_optimizer.step()
            total_loss += loss.item()
            total_proto_nce += float(loss_proto_nce.item())
            n_batches += 1
        if epoch % args.log_every == 0 or epoch == final_epochs:
            avg_loss = total_loss / max(1, n_batches)
            avg_proto_nce = total_proto_nce / max(1, n_batches)
            print(f'  final lr={best_lr if best_lr is not None else args.lr:.1e} epoch {epoch}/{final_epochs} loss={avg_loss:.4f} ProtoNCE={avg_proto_nce:.4f}')
        if final_backbone_frozen and epoch == BACKBONE_FREEZE_EPOCHS:
            final_backbone_lr = 0.0
            if final_backbone is not None:
                _set_requires_grad(final_backbone, True)
                f_lr = best_lr if best_lr is not None else args.lr
                final_backbone_lr = 0.2 * f_lr if use_scaled_backbone_lr else f_lr
                final_optimizer.add_param_group({'params': final_backbone.parameters(), 'lr': final_backbone_lr, 'weight_decay': args.weight_decay})
            prefix = '  ' if use_scaled_backbone_lr else '  (default) '
            print(f'{prefix}Unfroze final backbone after {BACKBONE_FREEZE_EPOCHS} epochs (backbone_lr={final_backbone_lr:.1e})')
            final_backbone_frozen = False
    final_state_full = {k: v.cpu().clone() for k, v in final_encoder.state_dict().items()}
    final_proto_state = prototype_memory_final.state_dict()
    final_model_path = os.path.join(dataset_dir, f'encoder_{dataset_name}_fulltrain.pth')
    torch.save(final_state_full, final_model_path)
    final_proto_path = os.path.join(dataset_dir, f'prototype_memory_{dataset_name}_fulltrain.pth')
    torch.save(final_proto_state, final_proto_path)
    print(f'  Saved full-train encoder -> {final_model_path}')
    print(f'  Saved full-train prototype memory -> {final_proto_path}')
    final_encoder.eval()

    test_split = dataset_full.get_subset(dataset_full.df['split'] == 'test')
    test_ds = test_split.get_subset(test_split.df['dataset'] == dataset_name)
    test_like_size = min(len(test_ds), len(full_train_ds))
    if test_like_size > 0 and len(full_train_ds) > 0:
        rng = random.Random(42)
        sampled_indices = rng.sample(range(len(full_train_ds)), test_like_size)
        mask = np.zeros(len(full_train_ds), dtype=bool)
        mask[sampled_indices] = True
        sample_ds = full_train_ds.get_subset(mask)
        sample_ds.set_transform(None)
        sample_torch = WildlifeTorchDataset(sample_ds, transform=eval_transform, identity_encoder=identity_encoder)
        sample_loader = DataLoader(sample_torch, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers)
        best_eps_sample, best_score_sample, best_k_sample = tune_eps_from_validation(
            final_encoder,
            sample_loader,
            prototype_memory_final,
            eps_values,
            qe_k_candidates,
            device,
            alpha=args.qe_alpha,
            mask_ratio=0.2,
        )
        if best_eps_sample is not None:
            best_eps = best_eps_sample
            if best_k_sample is not None:
                best_k = best_k_sample
            print(f'  Test-like tuning ({test_like_size} samples) -> eps={best_eps:.3f}, k={best_k} (ARI={best_score_sample:.4f})')
        else:
            print(f'  Test-like tuning ({test_like_size} samples) failed; keeping eps={best_eps:.3f}, k={best_k}')
        del sample_loader
        del sample_torch
    else:
        print('  Skipping test-like tuning (no samples available or empty test split).')

    print(f'  Final submission eps={best_eps:.3f}, k={best_k if best_k is not None else 5}')
    generate_test_clusters(
        final_encoder,
        dataset_full,
        dataset_name,
        eval_transform,
        args,
        best_eps,
        k=best_k if best_k is not None else 5,
        alpha=args.qe_alpha,
        prototype_memory=prototype_memory_final,
    )
    encoder_best.cpu()
    del encoder_best
    del prototype_memory_best
    final_encoder.cpu()
    del final_encoder
    del prototype_memory_final
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_with_config(args, dataset_name: str, input_size: int, lr_defaults, eps_defaults):
    """Run full V2 training for a dataset, using provided config values."""
    return run_dataset_training(
        args,
        dataset_name=dataset_name,
        input_size=input_size,
        lr_defaults=lr_defaults,
        eps_defaults=eps_defaults,
    )


__all__ = ['run_dataset_training', 'generate_test_clusters', 'train_with_config']
