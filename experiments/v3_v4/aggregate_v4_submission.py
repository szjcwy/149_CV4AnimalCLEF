"""Merge per-species v4 submissions into one final submission file."""

import argparse
import os
from typing import List, Tuple

import pandas as pd


SPECIES_FILES: List[Tuple[str, str]] = [
    ('LynxID2025', 'submission_LynxID2025_pure_discovery.csv'),
    ('SalamanderID2025', 'submission_SalamanderID2025_pure_discovery.csv'),
    ('SeaTurtleID2022', 'submission_SeaTurtleID2022_pure_discovery.csv'),
    ('TexasHornedLizards', 'submission_TexasHornedLizards_pure_discovery.csv'),
]


def main() -> None:
    parser = argparse.ArgumentParser(description='Aggregate per-species v4 submissions')
    parser.add_argument('--out-dir', type=str, default='./runs/v4')
    parser.add_argument('--output', type=str, default='')
    parser.add_argument('--strict', dest='strict', action='store_true')
    parser.add_argument('--no-strict', dest='strict', action='store_false')
    parser.set_defaults(strict=True)
    args = parser.parse_args()

    out_dir = str(args.out_dir)
    output_path = str(args.output).strip() or os.path.join(out_dir, 'submission_v4_all_species.csv')

    frames = []
    total_rows = 0
    for dataset_name, file_name in SPECIES_FILES:
        path = os.path.join(out_dir, file_name)
        if not os.path.exists(path):
            msg = f'missing submission file: {path}'
            if bool(args.strict):
                raise FileNotFoundError(msg)
            print(f'[warn] {msg}')
            continue
        df = pd.read_csv(path)
        missing_cols = {'image_id', 'cluster'} - set(df.columns)
        if missing_cols:
            raise RuntimeError(f'{path} is missing columns: {sorted(missing_cols)}')
        df = df[['image_id', 'cluster']].copy()
        if df['image_id'].duplicated().any():
            dup_count = int(df['image_id'].duplicated().sum())
            raise RuntimeError(f'{path} contains duplicate image_id rows: {dup_count}')
        df['image_id'] = df['image_id'].astype(str)
        df['cluster'] = df['cluster'].astype(str)
        frames.append(df)
        total_rows += int(len(df))
        print(f'[ok] {dataset_name}: rows={len(df)} file={path}')

    if not frames:
        raise RuntimeError('No species submission files were loaded')

    merged = pd.concat(frames, axis=0, ignore_index=True)
    if merged['image_id'].duplicated().any():
        dup_ids = merged.loc[merged['image_id'].duplicated(), 'image_id'].astype(str).tolist()
        raise RuntimeError(f'Merged submission has duplicate image_id values, examples: {dup_ids[:10]}')

    merged = merged.sort_values('image_id').reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f'[done] merged_rows={len(merged)} expected_rows={total_rows} output={output_path}')


if __name__ == '__main__':
    main()
