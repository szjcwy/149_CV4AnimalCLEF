"""Train the LynxID2025 encoder with flexible hyperparameter grids."""
# nohup python -u train_lynx.py > /data2/CL/AnimalCLEF/experiment0304/train_lynx.log 2>&1 &
import argparse

from train_common import add_common_args, run_dataset_training


def main() -> None:
    parser = argparse.ArgumentParser(description='Train LynxID2025 encoder')
    add_common_args(parser)
    default_lr_grid = [1e-4, 5e-4, 1e-3]
    default_eps = [0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.4]
    default_lookup_grid = [0.8,0.85,0.9,0.95]
    parser.set_defaults(
        batch_size=16,
        epochs=80,
        lr=1e-4,
        lr_grid=','.join(str(v) for v in default_lr_grid),
        eps_candidates=','.join(str(v) for v in default_eps),
        lookup_grid=','.join(str(v) for v in default_lookup_grid),
        temperature=0.1,
        weight_decay=1e-4,
        embedding_dim=512,
        lookup_threshold=0.9,
        gem_p=1.0,
        eval_batch_size=64,
        official_eps=0.24,
        pool_size = 2048,
        pool_sample_size = 32,
        k=2,
        device='cuda:3',
        backbone_freeze_epochs=10,
        qe_k_candidates='0,2,3',
        qe_alpha=0.5,
    )
    args = parser.parse_args()
    run_dataset_training(args, dataset_name='LynxID2025', input_size=512, lr_defaults=default_lr_grid, eps_defaults=default_eps)


if __name__ == '__main__':
    main()
