"""Standalone V2 trainer for SeaTurtleID2022 (independent from legacy entry scripts)."""
import argparse

from .pipeline import add_common_args, run_dataset_training


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SeaTurtleID2022 encoder (v2 standalone)')
    add_common_args(parser)
    default_lr_grid = [1e-5, 5e-5]
    default_eps = [0.05, 0.1, 0.15, 0.2, 0.225, 0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.45, 0.5, 0.55, 0.6]
    parser.set_defaults(
        batch_size=16,
        epochs=50,
        lr=1e-4,
        lr_grid=','.join(str(v) for v in default_lr_grid),
        eps_candidates=','.join(str(v) for v in default_eps),
        weight_decay=5e-5,
        embedding_dim=256,
        eval_batch_size=64,
        gem_p=1.0,
        temperature=0.1,
        ema_momentum=0.95,
        backbone_freeze_epochs=10,
        qe_k_candidates='0',
        qe_alpha=0.5,
    )
    args = parser.parse_args()
    run_dataset_training(args, dataset_name='SeaTurtleID2022', input_size=384, lr_defaults=default_lr_grid, eps_defaults=default_eps)


if __name__ == '__main__':
    main()
