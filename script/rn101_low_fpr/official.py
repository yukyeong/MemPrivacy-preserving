"""Audit official split descriptions against the two local TSVs, including IDs for user CSV."""

import csv, json, hashlib, requests, os
from pathlib import Path
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from archive import ROOT

P = ROOT / "experiments/rn101_low_fpr"
C = P / "cc3m_cache"


def take(name):
    dest = C / ("meta-" + name)
    if not dest.exists():
        with requests.get(
            "https://huggingface.co/datasets/google-research-datasets/conceptual_captions/resolve/main/unlabeled/"
            + name,
            stream=True,
            timeout=65,
        ) as res:
            res.raise_for_status()
            with dest.with_suffix(".partial").open("wb") as o:
                for chunk in res.iter_content(2**20):
                    o.write(chunk)
        dest.with_suffix(".partial").replace(dest)
    return dest


def main():
    C.mkdir(parents=True, exist_ok=True)
    audit = {}
    for label, split, files in [
        ("validation", "train", ["validation-00000-of-00001.parquet"]),
        ("train", "val", ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]),
    ]:
        with ThreadPoolExecutor(2) as pool:
            names = list(pool.map(take, files))
        paths = ROOT / "datasets" / ("cc3m_" + split + ".tsv")
        with paths.open("rb") as h:
            content = hashlib.file_digest(h, "sha256").hexdigest()
        with paths.open() as h:
            same = total = same_url = 0
            for f in names:
                z = pq.ParquetFile(f)
                print(f.name, z.schema.names, z.metadata.num_rows, flush=True)
                for table in z.iter_batches(10240):
                    r = table.to_pydict()
                    for title, url in zip(r["caption"], r["image_url"]):
                        local = h.readline().rstrip("\r\n").split("\t")
                        same_url += int(local[-1] == url)
                        same += int(local == [title, url])
                        total += 1
            assert not h.readline()
        if same != total or same_url != total:
            raise ValueError(f"Official CC3M records disagree with {paths}")
        audit[split] = dict(
            filename=paths.name,
            sha256=content,
            official_split=label,
            total=total,
            same_URL=same_url,
            exact_pair=same,
        )
        print(audit[split], flush=True)
        (P / "official_audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
