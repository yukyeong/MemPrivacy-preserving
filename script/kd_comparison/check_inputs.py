from pathlib import Path
from config import FEATURES_DIR, KD_OUTPUT_DIR, PROJECT_ROOT, TASKS, dump, read, sha
import os
from concurrent.futures import ThreadPoolExecutor
from collections import Counter


def process(task):
    rows = read(FEATURES_DIR / task / "order.csv")

    def h(row):
        if task == "ImageNet":
            p = (
                Path(
                    os.environ.get("IMAGENET_VAL_DIR")
                    or PROJECT_ROOT / "datasets/Imagenet-1k/val_organized"
                ).expanduser()
                / row["file"].split("_")[-1].split(".")[0]
                / row["file"]
            )
        else:
            p = PROJECT_ROOT / "datasets/Flickr30k/flickr30k-images" / row["file"]
        return sha(p)

    with ThreadPoolExecutor(8) as t:
        data = list(t.map(h, rows))
    print(task, len(rows), len(set(data)), Counter(data).most_common(3))
    dump(
        KD_OUTPUT_DIR / "manifests" / (task + ".csv"),
        (dict(Index=i, **r, sha256=data[i]) for i, r in enumerate(rows)),
    )


if __name__ == "__main__":
    for task in TASKS:
        process(task)
