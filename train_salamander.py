"""Train the SalamanderID2025 encoder with dataset-specific defaults."""
# nohup python -u train_salamander.py > /data2/CL/AnimalCLEF/experiment0305/train_salamander.log 2>&1 &
import argparse

from train_common import add_common_args, run_dataset_training

def main() -> None:
    parser = argparse.ArgumentParser(description='Train SalamanderID2025 encoder')
    add_common_args(parser)
    default_lr_grid = [5e-5, 1e-4,5e-4]
    default_eps = [0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.35, 0.4]
    default_lookup_grid = [0.85, 0.9, 0.95]
    parser.set_defaults(
        batch_size=16,
        epochs=60,
        lr=1e-3,
        lr_grid=','.join(str(v) for v in default_lr_grid),
        eps_candidates=','.join(str(v) for v in default_eps),
        lookup_grid=','.join(str(v) for v in default_lookup_grid),
        weight_decay=5e-4,
        gem_p=1.0,
        lookup_threshold=0.95,
        temperature=0.1,
        embedding_dim=256,
        eval_batch_size=64,
        official_eps=0.2,
        device='cuda:2',
        pool_size=2048,
        pool_sample_size=32,
        backbone_freeze_epochs=10,
        qe_k_candidates='0,2,3',
    )
    args = parser.parse_args()
    run_dataset_training(args, dataset_name='SalamanderID2025', input_size=384, lr_defaults=default_lr_grid, eps_defaults=default_eps)


if __name__ == '__main__':
    main()
