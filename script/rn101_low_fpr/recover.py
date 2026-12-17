"""Download only public CC3M archives, verify LFS hashes, never execute archived content."""

from concurrent.futures import ThreadPoolExecutor
import requests, random, time, tarfile, json, os, sys, hashlib
from pathlib import Path
from archive import ROOT as R

P = R / "experiments/rn101_low_fpr"
C = P / "cc3m_cache"
repo = "pixparse/cc3m-wds"
rev = "46f3d69f840e59d77d52e8decfe5baec97e94c7f"


def grab(name):
    i, d = name
    if Path(i).name != i or not i.endswith(".tar"):
        raise ValueError("Unexpected shard name")
    dest = C / i
    expected = d["lfs"]["sha256"]
    if dest.exists() and dest.stat().st_size == d["size"]:
        with dest.open("rb") as h:
            if hashlib.file_digest(h, "sha256").hexdigest() == expected:
                return
    st = time.time()
    for n in range(4):
        try:
            url = (
                "https://huggingface.co/datasets/"
                + repo
                + "/resolve/"
                + ("main" if n % 2 == 0 else rev)
                + "/"
                + i
            )
            with requests.get(url, stream=True, timeout=(15, 65)) as response:
                if response.status_code != 200:
                    raise ValueError("HTTP " + str(response.status_code))
                hasher = hashlib.sha256()
                part = dest.with_suffix(".partial")
                with part.open("wb") as f:
                    for chunk in response.iter_content(2**20):
                        hasher.update(chunk)
                        f.write(chunk)
                if hasher.hexdigest() != expected:
                    raise ValueError("SHA mismatch. Received " + str(part.stat().st_size))
                part.replace(dest)
            print("OK", i, d["size"], round(time.time() - st, 1), flush=True)
            return
        except Exception as e:
            print("retry", i, n, type(e).__name__, str(e)[:55], flush=True)
            time.sleep(2 + n)
    raise RuntimeError(f"All download attempts failed for {i}")


def main():
    C.mkdir(parents=True, exist_ok=True)
    target = P / "archive_inventory.json"
    if target.exists():
        d = json.loads(target.read_text())
    else:
        response = requests.get(
            "https://huggingface.co/api/datasets/" + repo + "/tree/" + rev, timeout=22
        )
        if not response.ok:
            response = requests.get(
                "https://huggingface.co/api/datasets/" + repo + "/tree/main", timeout=22
            )
        meta = response.json()
        print(response.status_code, len(meta), meta[3].keys(), meta[3].get("lfs"))
        d = {
            x["path"]: dict(size=x["size"], lfs={"sha256": x["lfs"]["oid"]})
            for x in meta
            if x["path"].endswith(".tar")
        }
        assert len(d) > 570
        target.write_text(json.dumps(d, indent=1))
    v = sorted(k for k in d if "validation" in k)
    train = sorted(k for k in d if "train" in k)
    random.Random(20261214).shuffle(train)
    names = v + train[: int(sys.argv[1] if len(sys.argv) > 1 else 18)]
    (P / "shards.json").write_text(json.dumps(dict(repo=repo, version=rev, names=names), indent=1))
    with ThreadPoolExecutor(4) as e:
        list(e.map(grab, [(n, d[n]) for n in names]))
    print(len([f for f in names if (C / f).exists()]), "shards checked")


if __name__ == "__main__":
    main()
