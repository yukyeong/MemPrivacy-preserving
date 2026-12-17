"""Build a reproducible index of distinct raw JPEG SHA-256 digests, scoped to ImageNet-1k train."""

from pathlib import Path
import hashlib
import json
import multiprocessing as mp
import os
import time

from archive import ROOT, input_path

SOURCE = str(input_path("IMAGENET_TRAIN_DIR", ROOT / "datasets/Imagenet-1k/train"))
OUTPUT = ROOT / "experiments/rn101_low_fpr/audit"
INDEX = OUTPUT / "imagenet_train_sha256.txt"
META = OUTPUT / "imagenet_train_sha256.json"
EXPECTED = 1_281_167


def digest_batch(names):
    digests = []
    total = 0
    for name in names:
        fd = os.open(os.path.join(SOURCE, name), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            data = stream.read()
        if not data:
            raise ValueError("Empty input: " + name)
        digests.append(hashlib.sha256(data).digest())
        total += len(data)
    return digests, total


def main():
    start = time.monotonic()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if INDEX.is_file() and META.is_file():
        meta = json.loads(META.read_text())
        if (
            meta["source"] == SOURCE
            and meta["image_count"] == EXPECTED
            and meta["index_sha256"] == hashlib.sha256(INDEX.read_bytes()).hexdigest()
        ):
            print("Reusing verified index", INDEX)
            return
        raise ValueError("Inconsistent existing index")
    with os.scandir(SOURCE) as it:
        names = [
            e.name
            for e in it
            if e.name.lower().endswith((".jpg", ".jpeg")) and e.is_file(follow_symlinks=False)
        ]
    if len(names) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED:,} JPEG files, found {len(names):,}")
    names.sort()
    workers = min(
        16,
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
    )
    print(f"Found {len(names):,} regular JPEG files, using {workers} readers", flush=True)
    parts = (names[k : k + 256] for k in range(0, len(names), 256))
    unique = set()
    count = total = 0
    with mp.get_context().Pool(processes=workers) as pool:
        for batch, size in pool.imap_unordered(digest_batch, parts):
            unique.update(batch)
            count += len(batch)
            total += size
            if count % 65_536 == 0 or count == EXPECTED:
                elapsed = time.monotonic() - start
                print(
                    f"{count:,} / {EXPECTED:,} in {elapsed:.1f}s, ETA {(EXPECTED - count) * elapsed / count:.1f}s",
                    flush=True,
                )
    if count != EXPECTED:
        raise ValueError("Missing training files")
    output = INDEX.with_suffix(".txt.partial")
    with output.open("wb") as out:
        for key in sorted(unique):
            out.write(key.hex().encode("ascii") + b"\n")
    assert output.stat().st_size == len(unique) * 65
    with output.open("rb") as stream:
        index_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        source=SOURCE,
        image_count=count,
        unique_sha256=len(unique),
        duplicate_occurrences=count - len(unique),
        index_sha256=index_sha,
        input_bytes=total,
        algorithm="sha256 of raw JPEG file bytes",
        elapsed_seconds=round(time.monotonic() - start, 3),
        workers=workers,
    )
    tmp = META.with_suffix(".json.partial")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(META)
    output.replace(INDEX)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
