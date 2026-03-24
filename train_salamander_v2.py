"""Train the SalamanderID2025 encoder with prototype-EMA v2 pipeline."""
# nohup python -u train_salamander_v2.py > /data2/CL/AnimalCLEF/experiment0322/train_salamander_usingmiew.log 2>&1 &
import argparse

from train_common_v2 import add_common_args, run_dataset_training


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SalamanderID2025 encoder (v2)')
    add_common_args(parser)
    default_lr_grid = [5e-5, 1e-4, 5e-4]
    default_eps = [0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3,0.325, 0.35,0.375, 0.4, 0.45, 0.5]
    parser.set_defaults(
        batch_size=16,
        epochs=80,
        lr=1e-3,
        lr_grid=','.join(str(v) for v in default_lr_grid),
        eps_candidates=','.join(str(v) for v in default_eps),
        weight_decay=1e-4,
        gem_p=1.0,
        temperature=0.1,
        ema_momentum=0.95,
        embedding_dim=512,
        eval_batch_size=64,
        device='cuda:0',
        backbone_freeze_epochs=5,
        qe_k_candidates='0',
        qe_alpha=0.5,
    )
    args = parser.parse_args()
    run_dataset_training(args, dataset_name='SalamanderID2025', input_size=384, lr_defaults=default_lr_grid, eps_defaults=default_eps)


if __name__ == '__main__':
    main()
