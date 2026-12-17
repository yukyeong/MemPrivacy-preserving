"""Try the original public URLs for only the remaining official validation records. Reject redirects to unrelated hosts."""

from recover import R, C, P
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, tarfile, json, hashlib, ipaddress, socket
import csv, io, sys
from PIL import Image
from urllib.parse import urlparse


def recover(i):
    title, u = ts[i].split("\t")
    parsed = urlparse(u)
    if (
        parsed.scheme not in ("https", "http")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        return None
    try:
        endpoints = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        if not endpoints or any(not ipaddress.ip_address(e[4][0]).is_global for e in endpoints):
            return None
    except (OSError, ValueError):
        return None
    for path in dict.fromkeys([u.replace("http://", "https://"), u]):
        try:
            with requests.get(path, timeout=(8, 12), allow_redirects=False, stream=True) as res:
                if res.status_code != 200 or not res.headers.get(
                    "Content-Type", ""
                ).lower().startswith("image/"):
                    continue
                b = bytearray()
                for x in res.iter_content(65536):
                    b.extend(x)
                    if len(b) > 10_000_000:
                        break
                if len(b) > 10_000_000:
                    continue
                with Image.open(io.BytesIO(b)) as im:
                    if im.format not in ["JPEG", "WEBP", "PNG"] or min(im.size) < 80:
                        continue
                    im.load()
                return (i, title, u, bytes(b))
        except Exception:
            pass


if __name__ == "__main__":
    tsv = R / "datasets/cc3m_train.tsv"
    audit = json.loads((P / "official_audit.json").read_text())["train"]
    raw = tsv.read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit["sha256"] or audit["exact_pair"] != audit["total"]:
        raise ValueError("The URL list does not match the verified CC3M validation metadata.")
    ts = raw.decode("utf-8").splitlines()
    ids = {
        int(Path(v["filepath"]).stem)
        for v in csv.DictReader((R / "datasets/cc3m_train.csv").open(), delimiter="\t")
    }
    inventory = json.loads((P / "extra.json").read_text())
    if any(r["file"] == "extra-url.tar" for r in inventory):
        print("Original-URL recovery is already recorded. Reusing existing manifest.")
        sys.exit(0)
    available = {
        int(r["local_tsv_row0"])
        for part in (P / "parts").glob("*/images.csv")
        for r in csv.DictReader(part.open())
        if r["split"] == "official_val" and not r["source"].startswith("extra-url")
    }
    missed = sorted(ids - available)
    assert len(missed) <= 52
    with ThreadPoolExecutor(3) as pool:
        v = [z for z in pool.map(recover, missed) if z]
    print("missing initial", missed, "recovered", [z[0] for z in v])
    if v:
        file = C / "extra-url.tar"
        with tarfile.open(file, "w") as tar:
            for i, t, u, b in v:
                for ext, value in [
                    ("jpg", b),
                    ("txt", t.encode()),
                    ("json", json.dumps({"url": u}).encode()),
                ]:
                    meta = tarfile.TarInfo(str(i) + "." + ext)
                    meta.size = len(value)
                    tar.addfile(meta, io.BytesIO(value))
        row = dict(
            file=file.name,
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            repository="CC3M metadata original URL",
            ids=[i for i, _, _, _ in v],
        )
        inventory = [x for x in inventory if x["file"] != file.name] + [row]
        tmp = P / "extra.tmp"
        tmp.write_text(json.dumps(inventory, indent=1))
        tmp.replace(P / "extra.json")
