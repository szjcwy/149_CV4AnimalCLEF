import argparse

# Only apply backbone lr scaling on the MegaDescriptor (Salamander/SeaTurtle) datasets.
MEGADESCRIPTOR_DATASETS = {'SalamanderID2025', 'SeaTurtleID2022'}


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--root', type=str, default='/data2/CL/AnimalCLEF/animal-clef-2026')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lr-grid', type=str, default='')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--embedding-dim', type=int, default=256)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--k', type=int, default=2, help='k for PKSampler')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--eps-candidates', type=str, default='')
    parser.add_argument('--save-submission', action='store_true')
    parser.add_argument('--backbone-freeze-epochs', type=int, default=5)
    # default to saving submission without requiring an explicit flag
    parser.set_defaults(save_submission=True)
    parser.add_argument('--out-dir', type=str, default='/data2/CL/AnimalCLEF/experiment0322')
    parser.add_argument('--log-every', type=int, default=5)
    parser.add_argument('--use-amp', action='store_true')
    parser.add_argument('--val-frac', type=float, default=0.15)
    parser.add_argument('--ema-momentum', type=float, default=0.95, help='EMA momentum for prototype updates')
    parser.add_argument('--proto-lambda', type=float, default=0.0, help='Reserved weight for prototype separation loss (disabled by default)')
    parser.add_argument('--proto-margin', type=float, default=0.25, help='Reserved margin for prototype separation loss')
    # QE params
    parser.add_argument('--qe-k-candidates', type=str, default='3,5,10', help='QE neighbors tuning grid')
    parser.add_argument('--qe-alpha', type=float, default=0.5, help='QE fusion coefficient')
    parser.add_argument('--gem-p', type=float, default=1.0, help='GeM pooling power (1.0 = AvgPool, >1 = Focal Attention)')


__all__ = ['MEGADESCRIPTOR_DATASETS', 'add_common_args']
