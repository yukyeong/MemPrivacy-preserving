#!/usr/bin/env python
"""
Count samples in CC3M WebDataset
This script counts the total number of samples in CC3M dataset
"""
import os
import sys
import glob
import webdataset as wds
from tqdm import tqdm

def count_samples(dataset_path):
    """Count total samples in WebDataset."""
    shards = sorted(glob.glob(os.path.join(dataset_path, "*.tar")))
    print(f"Found {len(shards)} shard files")
    
    total_count = 0
    for shard_path in tqdm(shards, desc="Counting samples"):
        try:
            dataset = wds.WebDataset(shard_path)
            for sample in dataset:
                total_count += 1
        except Exception as e:
            print(f"Error reading {shard_path}: {e}")
            continue
    
    return total_count

if __name__ == "__main__":
    dataset_path = "[path/to/MemPrivacy-preserving/]datasets/CC3M"
    
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    
    print(f"Counting samples in: {dataset_path}")
    print("=" * 60)
    
    total = count_samples(dataset_path)
    
    print("=" * 60)
    print(f"Total samples: {total:,}")
    print(f"Recommended --train-num-samples: {total}")
    print("=" * 60)

