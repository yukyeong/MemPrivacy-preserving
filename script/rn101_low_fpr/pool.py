"""Build common, auditable CC3M evaluation pools without reference to model scores."""

from pathlib import Path
import csv, json, hashlib, sys, random, collections, os
import numpy as np
from archive import MODELS, ROOT as R

P = R / "experiments/rn101_low_fpr"
Q = P / "data"
SEED = 20261214
TAGS = [t + "_" + k for t in MODELS for k in MODELS[t]]


def dump(p, rows):
    rows = iter(rows)
    h = next(rows)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(h))
        w.writeheader()
        w.writerow(h)
        w.writerows(rows)


def load(p):
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    Q.mkdir(parents=True, exist_ok=True)
    parts = P / "parts"
    plan = json.loads((P / "shards.json").read_text())["names"] + [
        i["file"] for i in json.loads((P / "extra.json").read_text()) if i["ids"]
    ]
    ready = [parts / Path(f).stem for f in plan if (parts / Path(f).stem / "done.json").exists()]
    if "--partial" not in sys.argv:
        assert len(ready) == len(plan), (len(ready), len(plan))
    # Read the original files, never assign row status from feature values.
    seq = []
    for path in ready:
        marker = json.loads((path / "done.json").read_text())
        if not marker["rows"]:
            continue
        imgs = load(path / "images.csv")
        assert len(imgs) == marker["rows"]
        for idx, r in enumerate(imgs):
            r["within_file"] = idx
        seq += imgs
    keys = ["uid", "url", "sha", "thumb", "caption"]
    flags = {k: set() for k in keys}
    csvrows = [a for a in seq if int(a["local_csv_row0"]) >= 0]
    valid = [a for a in seq if a["split"] == "official_val" and int(a["local_csv_row0"]) < 0]
    train = [a for a in seq if a["split"] == "official_train"]
    assert len(seq) == len(csvrows) + len(valid) + len(train)
    # Prioritize the supplied CSV. Freeze validation ordering before inspecting the scores.
    dedup = collections.Counter()
    filtered = []
    order = []
    for source, items in [("CSV", csvrows), ("Validation_extra", valid), ("TSV", train)]:
        random.Random(SEED + len(order)).shuffle(items)
        kept = []
        for row in items:
            same = next((k for k in keys if row[k] in flags[k]), None)
            if same:
                dedup[source + "_" + same] += 1
                filtered.append(dict(uid=row["uid"], reason=same))
                continue
            for k in keys:
                flags[k].add(row[k])
            kept.append(row)
        order.append(kept)
    c, e, t = order
    neg = c + e
    assert len(neg) >= 13000
    held = neg[:10000]
    cal = neg[10000:12000]
    neg_aux = neg[12000:13000]
    # First five thousand official training candidates and 1,000 known validation negatives
    # are held out exclusively for an independent WSA sensitivity check.
    pos_aux = t[:5000]
    test = t[5000:55000]
    control = t[55000:85000]
    stage = [
        ("csv_test", c),
        ("extra_test", held[len(c) :]),
        ("official_cal", cal),
        ("wsa_neg", neg_aux),
        ("wsa_pool", pos_aux),
        ("train_test", test),
        ("file_cal", control),
    ]
    rows = [dict(**v, role=label) for label, vs in stage for v in vs]
    stats = dict(
        raw_images=len(seq),
        csv_input=4179,
        csv_matched=len(csvrows),
        tsv_matched=len(train),
        csv_unique=len(c),
        val_total_unique=len(neg),
        train_unique=len(t),
        excluded_counts=dedup,
        shards_used=len(ready),
        shards_planned=len(plan),
        counts={k: len(v) for k, v in stage},
        seed=SEED,
    )
    print(stats, flush=True)
    if "--partial" in sys.argv:
        return
    assert len(test) == 50000 and len(control) >= 29000 and len(held) == 10000
    for k in keys:
        assert len(set(a[k] for a in rows)) == len(rows)
    save(P / "pool.json", stats)
    dump(Q / "image_index.csv", rows)
    dump(Q / "duplicate_exclusions.csv", filtered)
    orig = list(csv.DictReader((R / "datasets/cc3m_train.csv").open(), delimiter="\t"))
    labels = {r["uid"]: r["role"] for r in rows}
    excluded = {r["uid"]: r["reason"] for r in filtered}
    check = []
    for j, entry in enumerate(orig):
        uid = "V" + str(int(Path(entry["filepath"]).stem))
        check.append(
            dict(
                uid=uid,
                filepath=entry["filepath"],
                row_csv0=j,
                status=labels.get(uid, "excluded_" + excluded.get(uid, "image_unavailable")),
            )
        )
    dump(Q / "csv_coverage.csv", check)
    for tag in TAGS:
        scores = np.empty((len(rows), 2), np.float64)
        offset = {}
        for j, row in enumerate(rows):
            sub = Path(row["source"]).stem
            if sub not in offset:
                offset[sub] = np.load(parts / sub / (tag + ".npy"))
            scores[j] = offset[sub][int(row["within_file"])]
        assert np.isfinite(scores).all()
        np.save(Q / (tag + ".npy"), scores)
    print("Final pool verified")


if __name__ == "__main__":
    main()
