"""Recover only missing CSV IDs from the second public CC3M validation archive."""

from recover import C, P, R
import requests, tarfile, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, hashlib, time


def main():
    repo = "Owen1u/cc3m_val"
    d = requests.get(
        "https://huggingface.co/api/datasets/" + repo + "/tree/main", timeout=30
    ).json()
    ids = {
        int(Path(r["filepath"]).stem)
        for r in csv.DictReader((R / "datasets/cc3m_train.csv").open(), delimiter="\t")
    }
    seen = set()
    for f in C.glob("cc3m-validation-*.tar"):
        with tarfile.open(f) as tar:
            seen.update(int(Path(m.name).stem) for m in tar if m.name.endswith(".jpg"))
    assert len(seen) == 13443
    missing = ids - seen

    def get(item):
        if Path(item["path"]).name != item["path"]:
            raise ValueError("Unexpected extra shard name")
        f = C / ("extra-" + item["path"])
        if not f.exists():
            with requests.get(
                "https://huggingface.co/datasets/" + repo + "/resolve/main/" + item["path"],
                timeout=85,
                stream=True,
            ) as res:
                res.raise_for_status()
                with f.with_suffix(".partial").open("wb") as o:
                    for x in res.iter_content(2**20):
                        o.write(x)
                f.with_suffix(".partial").replace(f)
        with f.open("rb") as h:
            assert hashlib.file_digest(h, "sha256").hexdigest() == item["lfs"]["oid"]
        with tarfile.open(f) as tar:
            candidates = [
                int(Path(m.name).stem)
                for m in tar
                if m.name.endswith(".jpg") and int(Path(m.name).stem) in missing
            ]
        return dict(file=f.name, repository=repo, sha256=item["lfs"]["oid"], ids=candidates)

    with ThreadPoolExecutor(2) as e:
        res = list(e.map(get, [v for v in d if v["path"].endswith(".tar")]))
    # Keep any previously fetched original-URL shard on repeated recovery.
    if (P / "extra.json").is_file():
        res.extend(
            r for r in json.loads((P / "extra.json").read_text()) if r["file"] == "extra-url.tar"
        )
    print(res)
    (P / "extra.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
