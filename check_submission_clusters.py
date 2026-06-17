from collections import Counter
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description="Check submission cluster statistics.")
parser.add_argument(
    "--file",
    type=str,
    default="submission.csv",
    help="Submission CSV filename (relative to script dir) or absolute path.",
)
args = parser.parse_args()

p = Path(args.file)
if not p.is_absolute():
    p = Path(__file__).parent / p
if not p.exists():
    raise SystemExit(f"File not found: {p}")

with p.open(newline='') as f:
    # safe read even if header spacing
    header = f.readline().strip().split(',')
    f.seek(0)
    from csv import DictReader
    reader = DictReader(f)
    rows = [row for row in reader if 'cluster' in row]
    clusters = [row.get('cluster') for row in rows]
    image_ids = [row.get('image_id') for row in rows]

total = len(clusters)
counter = Counter(clusters)
unique = len(counter)
dup_clusters = {k: v for k, v in counter.items() if v > 1}
entries_in_dup_clusters = sum(v for v in dup_clusters.values())

print(f"total_rows: {total}")
print(f"unique_clusters: {unique}")
print(f"clusters_with_duplicates: {len(dup_clusters)}")
print(f"entries_in_duplicate_clusters: {entries_in_dup_clusters}")

if dup_clusters:
    print("\nTop duplicate clusters (up to 20):")
    for k, v in sorted(dup_clusters.items(), key=lambda x: -x[1])[:20]:
        print(f"{k}: {v}")

# 额外：按大类(dataset)统计 cluster 数和图片数
def parse_dataset_from_cluster(cluster_name):
    # 期望格式: cluster_{dataset}_{clusterid}
    if not cluster_name or not cluster_name.startswith('cluster_'):
        return 'unknown'
    rest = cluster_name[len('cluster_'):]
    parts = rest.split('_', 1)
    return parts[0] if parts else 'unknown'

per_dataset_clusters = {}
per_dataset_images = {}
for row in rows:
    cl = row.get('cluster')
    img = row.get('image_id')
    ds = parse_dataset_from_cluster(cl)
    per_dataset_clusters.setdefault(ds, set()).add(cl)
    per_dataset_images.setdefault(ds, []).append(img)

print('\nPer-dataset summary:')
for ds, cls_set in per_dataset_clusters.items():
    imgs = per_dataset_images.get(ds, [])
    # count clusters that have duplicates within this dataset
    c_counter = Counter([c for c in clusters if parse_dataset_from_cluster(c) == ds])
    dup = sum(1 for v in c_counter.values() if v > 1)
    print(f"- {ds}: images={len(imgs)}, unique_clusters={len(cls_set)}, clusters_with_multiple_images={dup}")

# 如果需要，输出每 dataset 的 top duplicate clusters
for ds in sorted(per_dataset_clusters.keys()):
    c_counter = Counter([c for c in clusters if parse_dataset_from_cluster(c) == ds])
    dup_items = {k: v for k, v in c_counter.items() if v > 1}
    if dup_items:
        print(f"\nTop duplicates for {ds}:")
        for k, v in sorted(dup_items.items(), key=lambda x: -x[1])[:10]:
            print(f"  {k}: {v}")
