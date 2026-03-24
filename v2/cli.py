import argparse

from .pipeline import add_common_args, run_dataset_training

DATASET_CONFIGS = {
    'SeaTurtleID2022': {
        'input_size': 384,
        'batch_size': 16,
        'epochs': 50,
        'lr': 5e-4,
        'lr_grid': '1e-5,5e-5,1e-4',
        'eps_candidates': '0.05,0.1,0.15,0.2,0.225,0.25,0.275,0.3,0.325,0.35,0.375,0.4,0.45,0.5,0.55,0.6',
        'weight_decay': 5e-5,
        'embedding_dim': 256,
        'eval_batch_size': 64,
        'gem_p': 1.0,
        'temperature': 0.1,
        'ema_momentum': 0.95,
        'device': 'cuda:2',
        'backbone_freeze_epochs': 10,
        'qe_k_candidates': '0',
        'qe_alpha': 0.5,
    },
    'SalamanderID2025': {
        'input_size': 384,
        'batch_size': 16,
        'epochs': 80,
        'lr': 1e-3,
        'lr_grid': '5e-5,1e-4,5e-4',
        'eps_candidates': '0.1,0.125,0.15,0.175,0.2,0.225,0.25,0.275,0.3,0.325,0.35,0.375,0.4,0.45,0.5',
        'weight_decay': 1e-4,
        'embedding_dim': 512,
        'eval_batch_size': 64,
        'gem_p': 1.0,
        'temperature': 0.1,
        'ema_momentum': 0.95,
        'device': 'cuda:0',
        'backbone_freeze_epochs': 5,
        'qe_k_candidates': '0',
        'qe_alpha': 0.5,
    },
    'LynxID2025': {
        'input_size': 512,
        'batch_size': 16,
        'epochs': 80,
        'lr': 1e-4,
        'lr_grid': '5e-4,1e-3',
        'eps_candidates': '0.05,0.1,0.125,0.15,0.175,0.2,0.225,0.25,0.275,0.3,0.325,0.35,0.4',
        'weight_decay': 1e-4,
        'embedding_dim': 128,
        'gem_p': 1.0,
        'eval_batch_size': 64,
        'k': 2,
        'device': 'cuda:3',
        'backbone_freeze_epochs': 10,
        'qe_k_candidates': '0,2,3',
        'qe_alpha': 0.5,
    },
}


def main():
    parser = argparse.ArgumentParser(description='AnimalCLEF V2 training CLI')
    add_common_args(parser)
    parser.add_argument('--dataset', type=str, required=True, choices=list(DATASET_CONFIGS.keys()))
    args = parser.parse_args()

    cfg = DATASET_CONFIGS[args.dataset]
    for k, v in cfg.items():
        setattr(args, k, v)

    run_dataset_training(
        args,
        dataset_name=args.dataset,
        input_size=cfg['input_size'],
        lr_defaults=[float(x) for x in cfg['lr_grid'].split(',')],
        eps_defaults=[float(x) for x in cfg['eps_candidates'].split(',')],
    )


if __name__ == '__main__':
    main()
