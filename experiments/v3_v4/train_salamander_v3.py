"""Train the SalamanderID2025 encoder with prototype-EMA v3 pipeline (preprocessing variants)."""
# nohup python -u train_salamander_v3.py > /data2/CL/AnimalCLEF/experiment0308/train_salamander_v3.log 2>&1 &
import argparse

from train_common_v3 import add_common_args, run_dataset_training


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SalamanderID2025 encoder (v3)')
    add_common_args(parser)
    default_lr_grid = [1e-5, 5e-5, 1e-4]
    default_eps = [0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.275, 0.3, 0.35, 0.4]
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
        embedding_dim=256,
        eval_batch_size=64,
        device='cuda:0',
        backbone_freeze_epochs=10,
        qe_k_candidates='0,2,3,5',
        qe_alpha=0.5,
        auto_brightness=True,
        auto_brightness_target=120.0,
        auto_brightness_max_gain=1.7,
        auto_brightness_tol=3.0,
        out_dir="./runs/salamander_v3"
    )
    args = parser.parse_args()
    run_dataset_training(args, dataset_name='SalamanderID2025', input_size=384, lr_defaults=default_lr_grid, eps_defaults=default_eps)


if __name__ == '__main__':
    main()
